/**
 * @file Test__ROCmFlashAttentionParity.cpp
 * @brief Parity tests for ROCm Flash Attention kernel vs CPU reference
 *
 * **Purpose**: Validate that ROCm Flash Attention kernels produce numerically
 * equivalent results to CPU attention kernels with high cosine similarity.
 *
 * **Tests**:
 * - Flash Attention 2 (prefill) vs CPU attention
 * - Flash Decoding (decode) vs CPU attention
 * - Various head dimensions (64, 128, 256)
 * - Independent probability references, ring replay and native LDS residency
 * - Register-owned query scores preserve canonical FP32 bytes through poisoned
 *   long/short captures, larger buckets, GQA mappings and extreme native-half V
 * - Native gfx1100 QK WMMA retains explicit Dot2 bytes through captured native
 *   cache formats, context partitions, ring wrap and replacement query data
 * - GQA configurations (n_heads != n_kv_heads)
 * - Deterministic captured decode retains KV parallelism and grouped/serial bytes
 * - Grouped WMMA consumes real append/RoPE publication across retained replay
 *
 * **Pass Criteria**:
 * - Cross-backend CPU-vs-ROCm attention parity keeps numerical gates because
 *   independent CPU and HIP reductions are not expected to produce identical
 *   FP32 bytes.
 * - MTP verifier grouped-row proofs are stricter: grouped rows must be
 *   byte-for-byte identical to running each row through the same ROCm serial
 *   M=1 decode route. Cosine, relative-L2, and max-absolute error are printed
 *   only to make the first drift easy to diagnose.
 *
 * Real source graphs install one production rank-plan memory authority before
 * materialization. Native economy uses actual occupancy and zero scratch,
 * independent of architecture-specific register allocation.
 *
 * Target Hardware: native ROCm targets with their compiled wave64 programs
 *
 * @author Llaminar Team
 * @date January 2026
 */

#include "../ReplicatedGQADirectGuardProof.h"
#include "ROCmFlashAttentionFixtureAdmission.h"
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "planning/ClusterInventoryGatherer.h"
#include "planning/PlanningModelMetadata.h"
#include "loaders/WeightManager.h"
#include "backends/BackendManager.h"
#include "backends/GPUDeviceContextPool.h"
#include <gtest/gtest.h>

#include "tensors/Tensors.h"
#include "tensors/GpuTensorView.h"
#include "execution/config/RuntimeConfig.h"
#include "execution/compute_stages/stages/AttentionComputeStage.h"
#include "execution/compute_stages/stages/KVCacheAppendStage.h"
#include "execution/factory/InferenceRunnerFactory.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/coherence/GpuCoherence.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "kernels/KernelFactory.h"
#include "kernels/cpu/turboquant/TurboQuantContext.h"
#include "loaders/ModelContext.h"
#include "transfer/TransferEngine.h"
#include "utils/MPIContext.h"
#include "utils/Logger.h"
#include "utils/DebugEnv.h"
#include "utils/PerfStatsCollector.h"
#include "../../../utils/ScopedGPUStream.h"
#include "../../../utils/DecodeAttentionGraphAssertions.h"

#ifdef HAVE_ROCM
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include "backends/rocm/HIPGraphCapture.h"
#include "kernels/attention/AttentionDeviceParams.h"
#include "kernels/rocm/attention/ROCmFlashAttentionKernelT.h"
#include "kernels/rocm/attention/ROCmFlashAttentionLaunchPolicy.h"
#include "kernels/rocm/attention/ROCmFlashAttentionQK.h"
#include "kernels/rocm/attention/ROCmVerifierAttentionWmma.h"
#include "kernels/cpu/attention/CPUFlashAttentionKernelT.h"
#include "kernels/cpu/CPURingKVCache.h"
#endif

#include <algorithm>
#include <array>
#include <vector>
#include <cmath>
#include <random>
#include <iostream>
#include <iomanip>
#include <limits>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <span>
#include <utility>
#include <fstream>

using namespace llaminar2;

#ifdef HAVE_ROCM
extern "C"
{
    /** @brief Launch the direct MI50 FA2 schedule over FP32 K/V. */
    int hipFlashAttn_prefill_fa2(
        const float *Q, const float *K, const float *V, float *O,
        int batch_size, int seq_len, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        bool causal, int window_size, int position_offset,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const float *mask, void *stream, int head_start, int gqa_n_rep);

    /** @brief Launch the direct MI50 FA2 schedule over FP16 K/V. */
    int hipFlashAttn_prefill_fa2_fp16(
        const float *Q, const void *K, const void *V, float *O,
        int batch_size, int seq_len, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        bool causal, int window_size, int position_offset,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const float *mask, void *stream, int head_start, int gqa_n_rep);

    /** @brief Launch the direct MI50 FA2 schedule over BF16 K/V. */
    int hipFlashAttn_prefill_fa2_bf16(
        const float *Q, const void *K, const void *V, float *O,
        int batch_size, int seq_len, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        bool causal, int window_size, int position_offset,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const float *mask, void *stream, int head_start, int gqa_n_rep);

    /** @brief Launch the direct MI50 FA2 schedule over Q8_1 K/V. */
    int hipFlashAttn_prefill_fa2_q8_1(
        const float *Q, const void *K, const void *V, float *O,
        int batch_size, int seq_len, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        bool causal, int window_size, int position_offset,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const float *mask, void *stream, int head_start, int gqa_n_rep);

#define DECLARE_ROCM_FA2_CONTEXT_WRAPPER(name)                              \
    int name(                                                              \
        const float *Q, const void *K, const void *V, float *O,             \
        float *O_partial, float *m_partial, float *l_partial,               \
        int batch_size, int seq_len, int kv_capacity,                       \
        int n_heads, int n_kv_heads, int head_dim,                          \
        bool causal, int window_size, int position_offset,                  \
        const llaminar2::attention::AttentionDeviceParams *device_params,   \
        const float *mask, int context_partition_size,                      \
        int max_context_partitions, int context_partition_slots,            \
        int context_phase_block_slots,                                      \
        int device_direct_partition_limit,                                  \
        int reducer_dimension_wavefronts, int reducer_block_slots,          \
        void *stream,                                                       \
        int head_start, int gqa_n_rep)

    /** @brief Launch the two-node context transaction over FP32 K/V. */
    DECLARE_ROCM_FA2_CONTEXT_WRAPPER(
        hipFlashAttn_prefill_fa2_context_parallel);
    /** @brief Launch the two-node context transaction over FP16 K/V. */
    DECLARE_ROCM_FA2_CONTEXT_WRAPPER(
        hipFlashAttn_prefill_fa2_fp16_context_parallel);
    /** @brief Launch the two-node context transaction over BF16 K/V. */
    DECLARE_ROCM_FA2_CONTEXT_WRAPPER(
        hipFlashAttn_prefill_fa2_bf16_context_parallel);
    /** @brief Launch the two-node context transaction over Q8_1 K/V. */
    DECLARE_ROCM_FA2_CONTEXT_WRAPPER(
        hipFlashAttn_prefill_fa2_q8_1_context_parallel);

#undef DECLARE_ROCM_FA2_CONTEXT_WRAPPER

    int hipFlashAttn_decode_fp32(
        const float *Q, const float *K_cache, const float *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int kv_len, int n_heads, int n_kv_heads, int head_dim,
        int num_splits, const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream, int head_start, int gqa_n_rep);
    int hipFlashAttn_decode_fp16(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int kv_len, int n_heads, int n_kv_heads, int head_dim,
        int num_splits, const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream, int head_start, int gqa_n_rep);
    int hipFlashAttn_decode_bf16(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int kv_len, int n_heads, int n_kv_heads, int head_dim,
        int num_splits, const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream, int head_start, int gqa_n_rep);
    int hipFlashAttn_decode_fp32_fused(
        const float *Q, const float *K_cache, const float *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int kv_len, int n_heads, int n_kv_heads, int head_dim,
        int num_splits, const llaminar2::attention::AttentionDeviceParams *device_params,
        const int *direct_post_append_cached_tokens, const int *direct_ring_head,
        int direct_ring_capacity, int direct_kv_stride, unsigned *fused_split_done_counters,
        void *stream, int head_start, int gqa_n_rep);
    int hipFlashAttn_decode_fp16_fused(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int kv_len, int n_heads, int n_kv_heads, int head_dim,
        int num_splits, const llaminar2::attention::AttentionDeviceParams *device_params,
        const int *direct_post_append_cached_tokens, const int *direct_ring_head,
        int direct_ring_capacity, int direct_kv_stride, unsigned *fused_split_done_counters,
        void *stream, int head_start, int gqa_n_rep);
    int hipFlashAttn_decode_bf16_fused(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int kv_len, int n_heads, int n_kv_heads, int head_dim,
        int num_splits, const llaminar2::attention::AttentionDeviceParams *device_params,
        const int *direct_post_append_cached_tokens, const int *direct_ring_head,
        int direct_ring_capacity, int direct_kv_stride, unsigned *fused_split_done_counters,
        void *stream, int head_start, int gqa_n_rep);
    int hipFlashAttn_decode_fp16_grouped_verifier_rows(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int verifier_rows, int max_kv_len, int n_heads, int n_kv_heads, int head_dim,
        int max_num_splits, const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream, int head_start, int gqa_n_rep);
    int hipFlashAttn_decode_bf16_grouped_verifier_rows(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int verifier_rows, int max_kv_len, int n_heads, int n_kv_heads, int head_dim,
        int max_num_splits, const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream, int head_start, int gqa_n_rep);
}
#endif

namespace
{
    /** @brief Restore one temporary process environment value at scope exit. */
    class ScopedEnvironmentVariable final
    {
    public:
        ScopedEnvironmentVariable(const char *name, const char *value)
            : name_(name ? name : ""),
              had_original_(!name_.empty() && std::getenv(name_.c_str())),
              original_(had_original_ ? std::getenv(name_.c_str()) : "")
        {
            if (!name_.empty())
                ::setenv(name_.c_str(), value ? value : "", 1);
        }

        ~ScopedEnvironmentVariable()
        {
            if (name_.empty())
                return;
            if (had_original_)
                ::setenv(name_.c_str(), original_.c_str(), 1);
            else
                ::unsetenv(name_.c_str());
        }

        ScopedEnvironmentVariable(const ScopedEnvironmentVariable &) = delete;
        ScopedEnvironmentVariable &operator=(
            const ScopedEnvironmentVariable &) = delete;

    private:
        std::string name_;
        bool had_original_ = false;
        std::string original_;
    };

    /** @brief Scope only the existing collector policy; restore original optional environment values. */
    class QKSubmissionObservation final {
        std::optional<std::string> json_, filter_;
        /**
         * @param name One of the two collector environment keys owned by this scope.
         * @return Exact prior value, distinguishing an empty value from absence.
         */
        static std::optional<std::string> prior(const char *name) {
            const char *value = std::getenv(name);
            return value ? std::optional<std::string>{value} : std::nullopt;
        }
        /**
         * @brief Restore exactly the saved value or original absence; failed restoration is fatal.
         * @param name Collector environment key being retired.
         * @param value Original value, or absence to restore with unsetenv.
         */
        static void restore(const char *name, const std::optional<std::string> &value) {
            const int result = value ? setenv(name,value->c_str(),1) : unsetenv(name);
            if (result != 0) std::terminate();
        }
    public:
        /** @brief Select accepted host submissions without enabling timers or another domain. */
        QKSubmissionObservation()
            : json_(prior("LLAMINAR_PERF_STATS_JSON")),
              filter_(prior("LLAMINAR_PERF_STATS_FILTER")) {
            if (setenv("LLAMINAR_PERF_STATS_JSON","1",1) != 0 ||
                setenv("LLAMINAR_PERF_STATS_FILTER","gpu_graph_inventory.rocm_fa2_qk_kernel_submissions",1) != 0) {
                restore("LLAMINAR_PERF_STATS_FILTER",filter_);
                restore("LLAMINAR_PERF_STATS_JSON",json_);
                throw std::runtime_error("Cannot select Q/K submission observation environment");
            }
            PerfStatsCollector::reloadConfigurationFromEnvironment();
            PerfStatsCollector::reset();
        }
        /** @brief Retire fixture evidence, restore exact environment absence/values and reload it. */
        ~QKSubmissionObservation() {
            PerfStatsCollector::reset();
            restore("LLAMINAR_PERF_STATS_FILTER",filter_);
            restore("LLAMINAR_PERF_STATS_JSON",json_);
            PerfStatsCollector::reloadConfigurationFromEnvironment();
        }
        QKSubmissionObservation(const QKSubmissionObservation&) = delete;
        QKSubmissionObservation& operator=(const QKSubmissionObservation&) = delete;
    };

    const std::string TEST_MODEL_PATH = "models/qwen2.5-0.5b-instruct-q4_0.gguf";

    // ============================================================================
    // ROCm Availability Check
    // ============================================================================

    bool hasROCm()
    {
#ifdef HAVE_ROCM
        int count = 0;
        hipError_t err = hipGetDeviceCount(&count);
        return (err == hipSuccess && count > 0);
#else
        return false;
#endif
    }

    /**
     * @brief Check if Flash Attention 2 will fit in LDS for the given head_dim
     *
     * The FA2 kernel uses:
     * - Q_tile:    [64, head_dim + 8] in FP16
     * - K/V double buffer: 2 * 2 * [64, head_dim + 8] in FP16
     * - Scores:    [64, 68] in FP32
     *
     * MI50 has 65KB LDS per workgroup.
     *
     * @param head_dim The head dimension to check
     * @return true if the kernel will fit, false otherwise
     */
    bool flashAttn2FitsInLDS(int head_dim)
    {
#ifdef HAVE_ROCM
        constexpr int tile_q = 64;
        constexpr int tile_kv = 64;
        constexpr int lds_pad_fp16 = 8;
        constexpr int lds_pad_fp32 = 4;
        constexpr int num_stages = 2;
        constexpr int max_lds = 65536; // MI50 LDS size

        int q_stride = head_dim + lds_pad_fp16;
        int kv_stride = head_dim + lds_pad_fp16;
        int scores_stride = tile_kv + lds_pad_fp32;

        int q_tile_size = tile_q * q_stride * sizeof(uint16_t);    // FP16
        int kv_tile_size = tile_kv * kv_stride * sizeof(uint16_t); // FP16
        int scores_size = tile_q * scores_stride * sizeof(float);

        // Total: Q + 2*(K+V) for double buffer + scores
        int total_lds = q_tile_size + num_stages * 2 * kv_tile_size + scores_size;

        return total_lds <= max_lds;
#else
        return false;
#endif
    }

    // ============================================================================
    // Similarity Utilities
    // ============================================================================

    double cosineSimilarity(const float *a, const float *b, size_t count)
    {
        double dot = 0.0, norm_a = 0.0, norm_b = 0.0;
        for (size_t i = 0; i < count; ++i)
        {
            dot += static_cast<double>(a[i]) * b[i];
            norm_a += static_cast<double>(a[i]) * a[i];
            norm_b += static_cast<double>(b[i]) * b[i];
        }
        double denom = std::sqrt(norm_a) * std::sqrt(norm_b);
        if (denom < 1e-12)
            return 0.0;
        return dot / denom;
    }

    double relativeL2Error(const float *actual, const float *expected, size_t count)
    {
        double diff_norm = 0.0, expected_norm = 0.0;
        for (size_t i = 0; i < count; ++i)
        {
            double diff = actual[i] - expected[i];
            diff_norm += diff * diff;
            expected_norm += static_cast<double>(expected[i]) * expected[i];
        }
        if (expected_norm < 1e-12)
            return diff_norm > 1e-12 ? 1e9 : 0.0;
        return std::sqrt(diff_norm / expected_norm);
    }

    double maxAbsError(const float *actual, const float *expected, size_t count)
    {
        double max_err = 0.0;
        for (size_t i = 0; i < count; ++i)
        {
            double err = std::abs(static_cast<double>(actual[i]) - expected[i]);
            if (err > max_err)
                max_err = err;
        }
        return max_err;
    }

    /**
     * @brief Assert that two same-backend FP32 rows have identical bytes.
     *
     * MTP verifier rows are publishable state, so the ROCm grouped verifier
     * path is not allowed to be "close" to serial decode.  This helper keeps
     * the pass/fail rule at raw byte equality while reporting ordinary numeric
     * breadcrumbs for the first differing element.  The diagnostics are useful
     * when a future kernel change alters accumulation order, KV row selection,
     * GQA head mapping, or graph-captured attention params.
     *
     * @param actual Grouped verifier row produced by the production path.
     * @param expected Serial M=1 decode row produced by the same backend.
     * @param count Number of FP32 elements to compare.
     * @param label Human-readable test context included in failures.
     * @return AssertionSuccess when every byte matches, otherwise AssertionFailure.
     */
    ::testing::AssertionResult expectBitwiseEqualFP32Rows(
        const float *actual,
        const float *expected,
        size_t count,
        const std::string &label)
    {
        if (!actual || !expected)
        {
            return ::testing::AssertionFailure()
                   << label << " received a null FP32 row pointer";
        }
        if (std::memcmp(actual, expected, count * sizeof(float)) == 0)
        {
            return ::testing::AssertionSuccess();
        }

        size_t first = 0;
        double max_abs = 0.0;
        size_t max_index = 0;
        for (; first < count; ++first)
        {
            if (std::memcmp(actual + first, expected + first, sizeof(float)) != 0)
                break;
        }
        for (size_t i = 0; i < count; ++i)
        {
            const double diff =
                std::abs(static_cast<double>(actual[i]) - static_cast<double>(expected[i]));
            if (diff > max_abs)
            {
                max_abs = diff;
                max_index = i;
            }
        }

        uint32_t actual_bits = 0;
        uint32_t expected_bits = 0;
        std::memcpy(&actual_bits, actual + first, sizeof(uint32_t));
        std::memcpy(&expected_bits, expected + first, sizeof(uint32_t));

        return ::testing::AssertionFailure()
               << label << " is not byte-identical to same-backend serial decode"
               << " first_diff_index=" << first
               << " actual=" << actual[first]
               << " expected=" << expected[first]
               << " actual_bits=0x" << std::hex << actual_bits
               << " expected_bits=0x" << expected_bits << std::dec
               << " max_abs_diff=" << max_abs
               << " max_abs_index=" << max_index
               << " cosine=" << cosineSimilarity(actual, expected, count)
               << " rel_l2=" << relativeL2Error(actual, expected, count);
    }

    bool hasNaNOrInf(const float *data, size_t count)
    {
        for (size_t i = 0; i < count; ++i)
        {
            if (std::isnan(data[i]) || std::isinf(data[i]))
            {
                return true;
            }
        }
        return false;
    }

    inline uint16_t floatToFP16(float f)
    {
        uint32_t bits;
        memcpy(&bits, &f, sizeof(float));
        uint32_t sign = (bits >> 16) & 0x8000;
        int32_t exp = ((bits >> 23) & 0xFF) - 127 + 15;
        uint32_t mant = (bits >> 13) & 0x3FF;

        if (exp <= 0)
            return static_cast<uint16_t>(sign);
        if (exp >= 31)
            return static_cast<uint16_t>(sign | 0x7C00);
        return static_cast<uint16_t>(sign | (exp << 10) | mant);
    }

    inline float fp16ToFloat(uint16_t fp16)
    {
        uint32_t sign = (fp16 & 0x8000) << 16;
        int32_t exp = (fp16 >> 10) & 0x1F;
        uint32_t mant = fp16 & 0x3FF;

        if (exp == 0)
        {
            if (mant == 0)
            {
                uint32_t bits = sign;
                float result;
                memcpy(&result, &bits, sizeof(float));
                return result;
            }
            exp = 1;
            while (!(mant & 0x400))
            {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FF;
        }
        else if (exp == 31)
        {
            uint32_t bits = sign | 0x7F800000 | (mant << 13);
            float result;
            memcpy(&result, &bits, sizeof(float));
            return result;
        }

        uint32_t bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        float result;
        memcpy(&result, &bits, sizeof(float));
        return result;
    }

#ifdef HAVE_ROCM
    /** Native K/V representations accepted by the production ROCm FA2 path. */
    enum class ROCmFA2KVFormat : uint8_t
    {
        FP32,
        FP16,
        BF16,
        Q8_1,
    };

    /** @return Stable format spelling for scoped assertion diagnostics. */
    const char *rocmFA2KVFormatName(ROCmFA2KVFormat format)
    {
        switch (format)
        {
        case ROCmFA2KVFormat::FP32:
            return "FP32";
        case ROCmFA2KVFormat::FP16:
            return "FP16";
        case ROCmFA2KVFormat::BF16:
            return "BF16";
        case ROCmFA2KVFormat::Q8_1:
            return "Q8_1";
        }
        return "invalid";
    }

    /**
     * @brief Encode dense FP32 K/V rows in one native cache format.
     *
     * Q8_1 scale metadata is rounded to its actual FP16 representation before
     * quantization so every generated block is finite and internally valid.
     * The test compares schedules over identical bytes; it does not rely on a
     * malformed random byte stream accidentally decoding to useful values.
     */
    std::vector<uint8_t> encodeROCmFA2KV(
        const std::vector<float> &source,
        ROCmFA2KVFormat format,
        int head_dim)
    {
        if (format == ROCmFA2KVFormat::FP32)
        {
            std::vector<uint8_t> bytes(source.size() * sizeof(float));
            std::memcpy(bytes.data(), source.data(), bytes.size());
            return bytes;
        }

        if (format == ROCmFA2KVFormat::FP16 ||
            format == ROCmFA2KVFormat::BF16)
        {
            std::vector<uint16_t> encoded(source.size());
            for (size_t element = 0; element < source.size(); ++element)
            {
                if (format == ROCmFA2KVFormat::FP16)
                {
                    encoded[element] = floatToFP16(source[element]);
                }
                else
                {
                    uint32_t bits = 0;
                    std::memcpy(&bits, &source[element], sizeof(bits));
                    encoded[element] = static_cast<uint16_t>(bits >> 16);
                }
            }
            std::vector<uint8_t> bytes(encoded.size() * sizeof(uint16_t));
            std::memcpy(bytes.data(), encoded.data(), bytes.size());
            return bytes;
        }

        if (head_dim <= 0 || head_dim % static_cast<int>(Q8_1Block::BLOCK_SIZE) != 0 ||
            source.size() % static_cast<size_t>(head_dim) != 0)
        {
            return {};
        }

        const size_t block_count =
            source.size() / Q8_1Block::BLOCK_SIZE;
        std::vector<Q8_1Block> blocks(block_count);
        for (size_t block_index = 0; block_index < block_count; ++block_index)
        {
            const float *values =
                source.data() + block_index * Q8_1Block::BLOCK_SIZE;
            float maximum = 0.0f;
            for (size_t element = 0;
                 element < Q8_1Block::BLOCK_SIZE;
                 ++element)
            {
                maximum = std::max(maximum, std::abs(values[element]));
            }
            const float requested_scale =
                maximum > 0.0f ? maximum / 127.0f : 1.0f / 127.0f;
            Q8_1Block &block = blocks[block_index];
            block.d = floatToFP16(requested_scale);
            const float scale = fp16ToFloat(block.d);
            int sum = 0;
            for (size_t element = 0;
                 element < Q8_1Block::BLOCK_SIZE;
                 ++element)
            {
                const int quantized = std::clamp(
                    static_cast<int>(std::nearbyint(values[element] / scale)),
                    -127,
                    127);
                block.qs[element] = static_cast<int8_t>(quantized);
                sum += quantized;
            }
            block.sum_qs = static_cast<int16_t>(sum);
        }

        std::vector<uint8_t> bytes(blocks.size() * sizeof(Q8_1Block));
        std::memcpy(bytes.data(), blocks.data(), bytes.size());
        return bytes;
    }

    /** @brief RAII owner for setup-time HIP allocations in integration tests. */
    class ScopedHIPAllocation
    {
    public:
        ScopedHIPAllocation() = default;
        ~ScopedHIPAllocation()
        {
            if (pointer_)
                (void)hipFree(pointer_);
        }

        ScopedHIPAllocation(const ScopedHIPAllocation &) = delete;
        ScopedHIPAllocation &operator=(const ScopedHIPAllocation &) = delete;

        /** Allocate one non-empty device buffer. */
        bool allocate(size_t bytes)
        {
            return bytes > 0 && hipMalloc(&pointer_, bytes) == hipSuccess;
        }

        /** @return Untyped device address owned by this scope. */
        void *get() const noexcept { return pointer_; }

        /** @return Device address interpreted as `T`. */
        template <typename T>
        T *as() const noexcept
        {
            return static_cast<T *>(pointer_);
        }

    private:
        void *pointer_ = nullptr;
    };
#endif

    void quantizeToFP16(const float *src, uint16_t *dst, size_t count)
    {
        for (size_t i = 0; i < count; ++i)
        {
            dst[i] = floatToFP16(src[i]);
        }
    }

    void dequantizeFP16(const uint16_t *src, float *dst, size_t count)
    {
        for (size_t i = 0; i < count; ++i)
        {
            dst[i] = fp16ToFloat(src[i]);
        }
    }

} // namespace

// ============================================================================
// Test Fixture
// ============================================================================

class Test__ROCmFlashAttentionParity : public ::testing::Test
{
protected:
    std::mt19937 rng_{42};
    std::uniform_real_distribution<float> dist_{-0.5f, 0.5f};
    MPIContext mpi_ctx_{0, 1, MPI_COMM_WORLD};

    // Workspace manager for FlashDecode tests (owned by fixture)
    std::unique_ptr<DeviceWorkspaceManager> workspace_;
#ifdef HAVE_ROCM
    hipStream_t test_stream_ = nullptr;
#endif

    /** @brief Admit immutable launch facts before direct HIP setup or capture. */
    void SetUp() override
    {
#ifdef HAVE_ROCM
        llaminar2::initializeROCmHardwareMetadata();
        ASSERT_EQ(hipSetDevice(0), hipSuccess) << "Failed to set active ROCm device to 0";
        ASSERT_EQ(
            hipStreamCreateWithFlags(&test_stream_, hipStreamNonBlocking),
            hipSuccess)
            << "Failed to create the explicit ROCm fixture stream";
#endif
    }

    void TearDown() override
    {
#ifdef HAVE_ROCM
        workspace_.reset();
        if (test_stream_)
        {
            EXPECT_EQ(hipStreamSynchronize(test_stream_), hipSuccess);
            EXPECT_EQ(hipStreamDestroy(test_stream_), hipSuccess);
            test_stream_ = nullptr;
        }
#endif
    }

    std::vector<float> randomFP32(size_t count)
    {
        std::vector<float> data(count);
        for (auto &val : data)
        {
            val = dist_(rng_);
        }
        return data;
    }

    std::vector<float> randomFP32Scaled(size_t count, float scale)
    {
        auto data = randomFP32(count);
        for (auto &val : data)
        {
            val *= scale;
        }
        return data;
    }

    void printComparisonStats(
        const char *test_name,
        double cosine, double l2_error, double max_error,
        size_t count)
    {
        std::cout << "  " << test_name << ": "
                  << "cosine=" << std::fixed << std::setprecision(6) << cosine
                  << ", L2_error=" << std::scientific << std::setprecision(3) << l2_error
                  << ", max_error=" << max_error
                  << ", count=" << count
                  << std::endl;
    }

#ifdef HAVE_ROCM
    /**
     * @brief Bind an attention kernel to the exact stream that owns its inputs.
     *
     * Raw-pointer parity tests do not have an executor or compute stage to
     * perform the production stream binding.  The fixture therefore owns one
     * durable nonblocking stream and makes this helper the explicit binding
     * boundary before any direct kernel launch.  Tests with a richer
     * producer/consumer chain may supply that chain's stream instead.
     *
     * @param kernel Attention kernel that will consume the published inputs.
     * @param producer_stream Exact producer stream, or the fixture stream when
     *                        omitted.
     */
    void bindAttentionStream(
        llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> &kernel,
        hipStream_t producer_stream = nullptr)
    {
        hipStream_t exact_stream = producer_stream ? producer_stream : test_stream_;
        ASSERT_NE(exact_stream, nullptr)
            << "ROCm attention tests require an explicit non-null producer stream";
        kernel.setGPUStream(exact_stream);
    }

    /**
     * @brief Set up workspace for FlashDecode kernel
     *
     * FlashDecode requires workspace buffers for multi-block reduction:
     * - PARTIAL_OUTPUT: [batch × n_heads × num_splits × head_dim]
     * - PARTIAL_M: [batch × n_heads × num_splits]
     * - PARTIAL_L: [batch × n_heads × num_splits]
     */
    bool setupWorkspace(
        llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> &kernel,
        int batch_size, int n_heads, int head_dim,
        hipStream_t stream = nullptr)
    {
        bindAttentionStream(kernel, stream);
        auto reqs = kernel.getWorkspaceRequirements(batch_size, n_heads, head_dim);

        // Compute actual budget from requirements (with alignment padding) + 1MB margin
        const size_t required_bytes = reqs.total_bytes_with_alignment();
        const size_t budget = std::max(required_bytes + 1024 * 1024, static_cast<size_t>(16 * 1024 * 1024));
        workspace_ = std::make_unique<DeviceWorkspaceManager>(DeviceId::rocm(0), budget);
        if (!workspace_->allocate(reqs))
        {
            LOG_ERROR("Failed to allocate workspace for FlashDecode (required="
                      << (required_bytes / (1024 * 1024)) << "MB, budget="
                      << (budget / (1024 * 1024)) << "MB)");
            return false;
        }
        kernel.bindWorkspace(workspace_.get());
        return true;
    }

    /**
     * @brief Bind cache-owned conversion and grouped-gather workspace.
     *
     * Production graph planning binds this storage before capture. Reference
     * caches in integration tests must honor the same allocation contract so
     * the oracle cannot rely on a dynamic scratch path that production forbids.
     */
    std::unique_ptr<DeviceWorkspaceManager> bindKVCacheWorkspace(
        IKVCache &cache,
        int max_tokens,
        int batch_size,
        int head_dim)
    {
        auto *consumer = dynamic_cast<IWorkspaceConsumer *>(&cache);
        if (!consumer)
        {
            ADD_FAILURE() << "ROCm KV cache does not implement IWorkspaceConsumer";
            return nullptr;
        }

        const WorkspaceRequirements requirements =
            consumer->getWorkspaceRequirements(max_tokens, batch_size, head_dim);
        auto workspace = std::make_unique<DeviceWorkspaceManager>(
            DeviceId::rocm(0),
            requirements.total_bytes_with_alignment() + 4096);
        if (!workspace->allocate(requirements))
        {
            ADD_FAILURE() << "Failed to allocate ROCm KV-cache workspace";
            return nullptr;
        }
        consumer->bindWorkspace(workspace.get());
        return workspace;
    }

    void cleanupWorkspace(
        llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> &kernel)
    {
        if (workspace_)
        {
            kernel.unbindWorkspace();
            workspace_.reset();
        }
    }

    void runAttentionStageFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        MPIContext &mpi_ctx,
        int seq_len);

    /** @brief Prove independent request histories and repeated captured cache growth. */
    void runCapturedRequestBatchCacheParity(
        const std::array<int, 2> &prefix_lengths, int query_rows, int replays);

    /** @brief Capture production cache publication/attention and compare serial rows. */
    void runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        MPIContext &mpi_ctx,
        int seq_len,
        int history_len = -1,
        int n_heads = 16,
        int n_kv_heads = 2,
        int head_dim = 256,
        const char *label = nullptr,
        ActivationPrecision cache_precision = ActivationPrecision::FP16,
        int head_start = 0,
        int gqa_n_rep = 0,
        rocm::VerifierAttentionEngine engine = rocm::VerifierAttentionEngine::Automatic);
#endif
};

#ifdef HAVE_ROCM

/**
 * @brief Prove HIP device-count publication covers every attention regime.
 *
 * One `AttentionDeviceParams` record is shared by ordinary prefill and M=1
 * decode, while grouped verification owns one record per serial-equivalent row.
 * The distinction is part of the device-resident graph contract: the shared
 * record carries the full post-append KV horizon, whereas grouped records expose
 * successively longer row-local prefixes. Padded prefill additionally derives
 * its absolute start from the device-owned active-row count.
 */
TEST_F(
    Test__ROCmFlashAttentionParity,
    DeviceCountParamsCoverPrefillDecodeAndGroupedRows)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    using Params = llaminar2::attention::AttentionDeviceParams;
    struct ParamCase
    {
        const char *label;
        int cached_tokens;
        int seq_len;
        int query_rows;
        int kv_stride;
        int active_query_rows;
        std::vector<Params> expected;
    };

    const std::vector<ParamCase> cases{
        {"initial prefill", 9, 9, 1, 18, 0, {{9, 18, 0, 9}}},
        {"continuation prefill", 18, 9, 1, 18, 0, {{18, 18, 9, 18}}},
        {"padded prefill", 135, 256, 1, 512, 7, {{135, 512, 128, 135}}},
        {"M=1 decode", 599, 1, 1, 640, 0, {{599, 640, 598, 599}}},
        {"M=4 grouped verifier",
         599,
         4,
         4,
         640,
         0,
         {{596, 640, 595, 599},
          {597, 640, 596, 599},
          {598, 640, 597, 599},
          {599, 640, 598, 599}}},
    };

    const DeviceId device = DeviceId::rocm(0);
    hipStream_t stream = nullptr;
    ASSERT_EQ(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), hipSuccess);
    int *device_cached_tokens = nullptr;
    int *device_active_rows = nullptr;
    ASSERT_EQ(hipMalloc(&device_cached_tokens, sizeof(int)), hipSuccess);
    ASSERT_EQ(hipMalloc(&device_active_rows, sizeof(int)), hipSuccess);

    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> kernel(0);
    kernel.setGPUStream(stream);
    const WorkspaceRequirements requirements =
        kernel.getWorkspaceRequirements(/*m=*/4, /*n=*/4, /*k=*/64);
    DeviceWorkspaceManager workspace(
        device, requirements.total_bytes_with_alignment() + 4096);
    ASSERT_TRUE(workspace.allocate(requirements));
    kernel.bindWorkspace(&workspace);
    auto *device_params = static_cast<Params *>(
        workspace.getBuffer(
            llaminar2::rocm::AttentionWorkspaceBuffers::DEVICE_PARAMS));
    ASSERT_NE(device_params, nullptr);

    for (const ParamCase &test_case : cases)
    {
        SCOPED_TRACE(test_case.label);
        ASSERT_EQ(
            hipMemcpyAsync(
                device_cached_tokens,
                &test_case.cached_tokens,
                sizeof(int),
                hipMemcpyHostToDevice,
                stream),
            hipSuccess);
        const int *active_rows = nullptr;
        if (test_case.active_query_rows > 0)
        {
            ASSERT_EQ(
                hipMemcpyAsync(
                    device_active_rows,
                    &test_case.active_query_rows,
                    sizeof(int),
                    hipMemcpyHostToDevice,
                    stream),
                hipSuccess);
            active_rows = device_active_rows;
        }

        ASSERT_TRUE(kernel.prepareDynamicAttnParamsFromDeviceSequenceState(
            device_cached_tokens,
            test_case.seq_len,
            test_case.query_rows,
            stream,
            test_case.kv_stride,
            active_rows));
        std::vector<Params> actual(test_case.expected.size());
        ASSERT_EQ(
            hipMemcpyAsync(
                actual.data(),
                device_params,
                actual.size() * sizeof(Params),
                hipMemcpyDeviceToHost,
                stream),
            hipSuccess);
        ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

        for (size_t row = 0; row < actual.size(); ++row)
        {
            SCOPED_TRACE("row=" + std::to_string(row));
            EXPECT_EQ(actual[row].kv_len, test_case.expected[row].kv_len);
            EXPECT_EQ(actual[row].kv_stride, test_case.expected[row].kv_stride);
            EXPECT_EQ(
                actual[row].position_offset,
                test_case.expected[row].position_offset);
            EXPECT_EQ(actual[row].mask_stride, test_case.expected[row].mask_stride);
        }
    }

    EXPECT_EQ(hipFree(device_active_rows), hipSuccess);
    EXPECT_EQ(hipFree(device_cached_tokens), hipSuccess);
    EXPECT_EQ(hipStreamDestroy(stream), hipSuccess);
}

// ============================================================================
// Flash Attention 2 (Prefill) Parity Tests
// ============================================================================

TEST_F(Test__ROCmFlashAttentionParity, FlashAttn2_FP32_Small)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    // Small test case for basic correctness
    constexpr int seq_len = 8;
    constexpr int n_heads = 4;
    constexpr int n_kv_heads = 4; // MHA (not GQA)
    constexpr int head_dim = 32;
    const size_t q_size = seq_len * n_heads * head_dim;
    const size_t kv_size = seq_len * n_kv_heads * head_dim;
    const size_t out_size = seq_len * n_heads * head_dim;

    // Create test data
    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);
    std::vector<float> cpu_output(out_size, 0.0f);
    std::vector<float> rocm_output(out_size, 0.0f);

    // CPU reference
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    bool cpu_success = cpu_kernel.compute(
        Q_data.data(), K_data.data(), V_data.data(), cpu_output.data(),
        seq_len, n_heads, n_kv_heads, head_dim,
        true,    // causal
        -1,      // window_size
        nullptr, // workspace_scores
        nullptr, // workspace_buffer
        nullptr, // workspace_context
        nullptr, // workspace_mask
        false,   // use_bf16
        &mpi_ctx_,
        -1 // device_idx (CPU)
    );
    ASSERT_TRUE(cpu_success) << "CPU attention failed";

    // ROCm kernel
    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);
    bindAttentionStream(rocm_kernel);

    // Allocate device memory
    float *d_Q, *d_K, *d_V, *d_output;
    (void)hipMalloc(&d_Q, q_size * sizeof(float));
    (void)hipMalloc(&d_K, kv_size * sizeof(float));
    (void)hipMalloc(&d_V, kv_size * sizeof(float));
    (void)hipMalloc(&d_output, out_size * sizeof(float));

    // Copy inputs to device
    (void)hipMemcpy(d_Q, Q_data.data(), q_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_K, K_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_V, V_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemset(d_output, 0, out_size * sizeof(float));

    // Execute ROCm kernel
    bool rocm_success = rocm_kernel.compute(
        d_Q, d_K, d_V, d_output,
        seq_len, n_heads, n_kv_heads, head_dim,
        true,    // causal
        -1,      // window_size
        nullptr, // workspace_scores
        nullptr, // workspace_buffer
        nullptr, // workspace_context
        nullptr, // workspace_mask
        false,   // use_bf16
        &mpi_ctx_,
        0 // device_idx
    );
    (void)hipDeviceSynchronize();

    ASSERT_TRUE(rocm_success) << "ROCm attention failed";

    // Copy output back
    (void)hipMemcpy(rocm_output.data(), d_output, out_size * sizeof(float), hipMemcpyDeviceToHost);

    // Cleanup
    (void)hipFree(d_Q);
    (void)hipFree(d_K);
    (void)hipFree(d_V);
    (void)hipFree(d_output);

    // Validate
    ASSERT_FALSE(hasNaNOrInf(rocm_output.data(), out_size)) << "ROCm output contains NaN/Inf";
    ASSERT_FALSE(hasNaNOrInf(cpu_output.data(), out_size)) << "CPU output contains NaN/Inf";

    double cosine = cosineSimilarity(rocm_output.data(), cpu_output.data(), out_size);
    double l2_error = relativeL2Error(rocm_output.data(), cpu_output.data(), out_size);
    double max_error = maxAbsError(rocm_output.data(), cpu_output.data(), out_size);

    printComparisonStats("FlashAttn2 FP32 Small", cosine, l2_error, max_error, out_size);

    // Attention has some numerical sensitivity, so we use looser thresholds
    EXPECT_GE(cosine, 0.99) << "Cosine similarity too low";
    EXPECT_LE(l2_error, 0.05) << "L2 error too high";

    LOG_INFO("[FlashAttn2_FP32_Small] PASSED");
}

TEST_F(Test__ROCmFlashAttentionParity, FlashAttn2_FP32_Medium_GQA)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    // Medium test case with GQA (typical Qwen2 configuration)
    constexpr int seq_len = 64;
    constexpr int n_heads = 14;   // Qwen2-0.5B
    constexpr int n_kv_heads = 2; // GQA with ratio 7
    constexpr int head_dim = 64;
    const size_t q_size = seq_len * n_heads * head_dim;
    const size_t kv_size = seq_len * n_kv_heads * head_dim;
    const size_t out_size = seq_len * n_heads * head_dim;

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);
    std::vector<float> cpu_output(out_size, 0.0f);
    std::vector<float> rocm_output(out_size, 0.0f);

    // CPU reference
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    bool cpu_success = cpu_kernel.compute(
        Q_data.data(), K_data.data(), V_data.data(), cpu_output.data(),
        seq_len, n_heads, n_kv_heads, head_dim,
        true, -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, -1);
    ASSERT_TRUE(cpu_success);

    // ROCm kernel
    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);
    bindAttentionStream(rocm_kernel);

    float *d_Q, *d_K, *d_V, *d_output;
    (void)hipMalloc(&d_Q, q_size * sizeof(float));
    (void)hipMalloc(&d_K, kv_size * sizeof(float));
    (void)hipMalloc(&d_V, kv_size * sizeof(float));
    (void)hipMalloc(&d_output, out_size * sizeof(float));

    (void)hipMemcpy(d_Q, Q_data.data(), q_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_K, K_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_V, V_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemset(d_output, 0, out_size * sizeof(float));

    bool rocm_success = rocm_kernel.compute(
        d_Q, d_K, d_V, d_output,
        seq_len, n_heads, n_kv_heads, head_dim,
        true, -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, 0);
    (void)hipDeviceSynchronize();

    ASSERT_TRUE(rocm_success);

    (void)hipMemcpy(rocm_output.data(), d_output, out_size * sizeof(float), hipMemcpyDeviceToHost);

    (void)hipFree(d_Q);
    (void)hipFree(d_K);
    (void)hipFree(d_V);
    (void)hipFree(d_output);

    ASSERT_FALSE(hasNaNOrInf(rocm_output.data(), out_size));
    ASSERT_FALSE(hasNaNOrInf(cpu_output.data(), out_size));

    double cosine = cosineSimilarity(rocm_output.data(), cpu_output.data(), out_size);
    double l2_error = relativeL2Error(rocm_output.data(), cpu_output.data(), out_size);
    double max_error = maxAbsError(rocm_output.data(), cpu_output.data(), out_size);

    printComparisonStats("FlashAttn2 FP32 Medium GQA", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.99) << "Cosine similarity too low";
    EXPECT_LE(l2_error, 0.05) << "L2 error too high";

    LOG_INFO("[FlashAttn2_FP32_Medium_GQA] PASSED");
}

TEST_F(Test__ROCmFlashAttentionParity, FlashAttn2_FP32_LargeHeadDim)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    // Test with larger head_dim (Llama-3 style)
    // Kernel now automatically selects smaller tiles (32x32) to fit in LDS
    constexpr int seq_len = 32;
    constexpr int n_heads = 8;
    constexpr int n_kv_heads = 8; // MHA
    constexpr int head_dim = 128;

    const size_t q_size = seq_len * n_heads * head_dim;
    const size_t kv_size = seq_len * n_kv_heads * head_dim;
    const size_t out_size = seq_len * n_heads * head_dim;

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);
    std::vector<float> cpu_output(out_size, 0.0f);
    std::vector<float> rocm_output(out_size, 0.0f);

    // CPU reference
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    bool cpu_success = cpu_kernel.compute(
        Q_data.data(), K_data.data(), V_data.data(), cpu_output.data(),
        seq_len, n_heads, n_kv_heads, head_dim,
        true, -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, -1);
    ASSERT_TRUE(cpu_success);

    // ROCm kernel
    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);
    bindAttentionStream(rocm_kernel);

    float *d_Q, *d_K, *d_V, *d_output;
    (void)hipMalloc(&d_Q, q_size * sizeof(float));
    (void)hipMalloc(&d_K, kv_size * sizeof(float));
    (void)hipMalloc(&d_V, kv_size * sizeof(float));
    (void)hipMalloc(&d_output, out_size * sizeof(float));

    (void)hipMemcpy(d_Q, Q_data.data(), q_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_K, K_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_V, V_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemset(d_output, 0, out_size * sizeof(float));

    bool rocm_success = rocm_kernel.compute(
        d_Q, d_K, d_V, d_output,
        seq_len, n_heads, n_kv_heads, head_dim,
        true, -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, 0);
    (void)hipDeviceSynchronize();

    ASSERT_TRUE(rocm_success);

    (void)hipMemcpy(rocm_output.data(), d_output, out_size * sizeof(float), hipMemcpyDeviceToHost);

    (void)hipFree(d_Q);
    (void)hipFree(d_K);
    (void)hipFree(d_V);
    (void)hipFree(d_output);

    ASSERT_FALSE(hasNaNOrInf(rocm_output.data(), out_size));
    ASSERT_FALSE(hasNaNOrInf(cpu_output.data(), out_size));

    double cosine = cosineSimilarity(rocm_output.data(), cpu_output.data(), out_size);
    double l2_error = relativeL2Error(rocm_output.data(), cpu_output.data(), out_size);
    double max_error = maxAbsError(rocm_output.data(), cpu_output.data(), out_size);

    printComparisonStats("FlashAttn2 FP32 Large HeadDim", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.99) << "Cosine similarity too low";
    EXPECT_LE(l2_error, 0.05) << "L2 error too high";

    LOG_INFO("[FlashAttn2_FP32_LargeHeadDim] PASSED");
}

TEST_F(Test__ROCmFlashAttentionParity, FlashAttn2_FP32_LargeHeadDim_LargerSeq)
{
    // Tests adaptive tile sizing with larger sequence lengths
    // This ensures the 32x32 tile path works correctly across more Q tiles
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    constexpr int seq_len = 128; // More Q tiles with 32x32 tiling
    constexpr int n_heads = 8;
    constexpr int n_kv_heads = 8;
    constexpr int head_dim = 128; // Triggers adaptive tiling

    const size_t q_size = seq_len * n_heads * head_dim;
    const size_t kv_size = seq_len * n_kv_heads * head_dim;
    const size_t out_size = seq_len * n_heads * head_dim;

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);
    std::vector<float> cpu_output(out_size, 0.0f);
    std::vector<float> rocm_output(out_size, 0.0f);

    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    bool cpu_success = cpu_kernel.compute(
        Q_data.data(), K_data.data(), V_data.data(), cpu_output.data(),
        seq_len, n_heads, n_kv_heads, head_dim,
        true, -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, -1);
    ASSERT_TRUE(cpu_success);

    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);
    bindAttentionStream(rocm_kernel);

    float *d_Q, *d_K, *d_V, *d_output;
    (void)hipMalloc(&d_Q, q_size * sizeof(float));
    (void)hipMalloc(&d_K, kv_size * sizeof(float));
    (void)hipMalloc(&d_V, kv_size * sizeof(float));
    (void)hipMalloc(&d_output, out_size * sizeof(float));

    (void)hipMemcpy(d_Q, Q_data.data(), q_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_K, K_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_V, V_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemset(d_output, 0, out_size * sizeof(float));

    bool rocm_success = rocm_kernel.compute(
        d_Q, d_K, d_V, d_output,
        seq_len, n_heads, n_kv_heads, head_dim,
        true, -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, 0);
    (void)hipDeviceSynchronize();

    ASSERT_TRUE(rocm_success);

    (void)hipMemcpy(rocm_output.data(), d_output, out_size * sizeof(float), hipMemcpyDeviceToHost);

    (void)hipFree(d_Q);
    (void)hipFree(d_K);
    (void)hipFree(d_V);
    (void)hipFree(d_output);

    ASSERT_FALSE(hasNaNOrInf(rocm_output.data(), out_size));
    ASSERT_FALSE(hasNaNOrInf(cpu_output.data(), out_size));

    double cosine = cosineSimilarity(rocm_output.data(), cpu_output.data(), out_size);
    double l2_error = relativeL2Error(rocm_output.data(), cpu_output.data(), out_size);
    double max_error = maxAbsError(rocm_output.data(), cpu_output.data(), out_size);

    printComparisonStats("FlashAttn2 FP32 LargeHeadDim LargerSeq", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.99) << "Cosine similarity too low";
    EXPECT_LE(l2_error, 0.05) << "L2 error too high";

    LOG_INFO("[FlashAttn2_FP32_LargeHeadDim_LargerSeq] PASSED");
}

TEST_F(Test__ROCmFlashAttentionParity, FlashAttn2_FP32_LargeHeadDim_GQA)
{
    // Tests adaptive tile sizing with GQA (grouped query attention)
    // Llama-3 uses head_dim=128 with GQA
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    constexpr int seq_len = 64;
    constexpr int n_heads = 32;   // 32 query heads
    constexpr int n_kv_heads = 8; // 8 KV heads (GQA ratio = 4)
    constexpr int head_dim = 128; // Triggers adaptive tiling

    const size_t q_size = seq_len * n_heads * head_dim;
    const size_t kv_size = seq_len * n_kv_heads * head_dim;
    const size_t out_size = seq_len * n_heads * head_dim;

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);
    std::vector<float> cpu_output(out_size, 0.0f);
    std::vector<float> rocm_output(out_size, 0.0f);

    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    bool cpu_success = cpu_kernel.compute(
        Q_data.data(), K_data.data(), V_data.data(), cpu_output.data(),
        seq_len, n_heads, n_kv_heads, head_dim,
        true, -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, -1);
    ASSERT_TRUE(cpu_success);

    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);
    bindAttentionStream(rocm_kernel);

    float *d_Q, *d_K, *d_V, *d_output;
    (void)hipMalloc(&d_Q, q_size * sizeof(float));
    (void)hipMalloc(&d_K, kv_size * sizeof(float));
    (void)hipMalloc(&d_V, kv_size * sizeof(float));
    (void)hipMalloc(&d_output, out_size * sizeof(float));

    (void)hipMemcpy(d_Q, Q_data.data(), q_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_K, K_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_V, V_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemset(d_output, 0, out_size * sizeof(float));

    bool rocm_success = rocm_kernel.compute(
        d_Q, d_K, d_V, d_output,
        seq_len, n_heads, n_kv_heads, head_dim,
        true, -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, 0);
    (void)hipDeviceSynchronize();

    ASSERT_TRUE(rocm_success);

    (void)hipMemcpy(rocm_output.data(), d_output, out_size * sizeof(float), hipMemcpyDeviceToHost);

    (void)hipFree(d_Q);
    (void)hipFree(d_K);
    (void)hipFree(d_V);
    (void)hipFree(d_output);

    ASSERT_FALSE(hasNaNOrInf(rocm_output.data(), out_size));
    ASSERT_FALSE(hasNaNOrInf(cpu_output.data(), out_size));

    double cosine = cosineSimilarity(rocm_output.data(), cpu_output.data(), out_size);
    double l2_error = relativeL2Error(rocm_output.data(), cpu_output.data(), out_size);
    double max_error = maxAbsError(rocm_output.data(), cpu_output.data(), out_size);

    printComparisonStats("FlashAttn2 FP32 LargeHeadDim GQA", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.99) << "Cosine similarity too low";
    EXPECT_LE(l2_error, 0.05) << "L2 error too high";

    LOG_INFO("[FlashAttn2_FP32_LargeHeadDim_GQA] PASSED");
}

/**
 * @brief Prove the captured ROCm context schedule preserves direct FA2 bytes.
 *
 * The direct and context schedules share one canonical 256-key arithmetic
 * partition. The context schedule changes only physical ownership: persistent
 * workgroups publish unnormalized summaries and one deterministic reducer
 * consumes them in ascending partition order. This matrix crosses every native
 * K/V format, every compiled head dimension, sharded and replicated GQA,
 * partial dimension stripes, poisoned summary capacity, output sentinels,
 * causal tails, a sliding window, an additive mask, and live lengths on both
 * sides of both the one-partition and medium-context device-only mode shifts.
 *
 * One context transaction must capture as exactly three kernel nodes. HIP has
 * no conditional graph node here: an exact direct kernel, context phase, and
 * reducer apply complementary predicates to the same device-live partition
 * count. Replaying one graph on both sides of a span proves that host dispatch
 * and recapture are absent from the runtime contract.
 */
TEST_F(
    Test__ROCmFlashAttentionParity,
    FA2ContextParallelCapturedTransactionAllNativeFormatsIsDirectByteExact)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    struct ContextCase
    {
        const char *label;
        int seq_len;
        int kv_capacity;
        int n_heads;
        int n_kv_heads;
        int head_dim;
        int head_start;
        int replicated_gqa_n_rep;
        int window_size;
        bool use_additive_mask;
        bool sweep_physical_candidates = true;
    };

    constexpr std::array<ContextCase, 17> cases{{
        {"generic HD32 partition tail", 7, 513, 8, 1, 32,
         0, 0, -1, false},
        {"generic HD96 mask and query tail", 31, 769, 12, 2, 96,
         0, 0, -1, true},
        {"generic HD192 multiple query tiles", 65, 513, 8, 1, 192,
         0, 0, -1, false},
        {"generic HD160 partial third reducer stripe", 17, 769, 8, 1, 160,
         0, 0, -1, true},
        {"generic HD224 partial fourth reducer stripe", 17, 769, 8, 1, 224,
         0, 0, -1, true},
        {"M1 grouped verifier", 1, 513, 2, 2, 256,
         0, 8, -1, false},
        {"M2 grouped verifier", 2, 513, 2, 2, 256,
         0, 8, -1, false},
        {"M4 grouped verifier", 4, 513, 2, 2, 256,
         0, 8, -1, false},
        {"M8 grouped verifier", 8, 513, 2, 2, 256,
         0, 8, -1, false},
        {"M16 grouped verifier", 16, 513, 2, 2, 256,
         0, 8, -1, false},
        {"HD64 sharded partition tails", 17, 769, 14, 2, 64,
         0, 0, -1, false},
        {"HD128 replicated TP4 window", 33, 769, 3, 2, 128,
         9, 6, 191, false},
        {"HD256 sharded additive mask", 17, 1025, 16, 2, 256,
         0, 0, -1, true},
        // The 19-key window crosses full 16-key tiles, partial tiles and empty
        // tiles as device-live positions advance, then shrink on the same
        // retained graph. The additive holes also exclude individual keys.
        {"HD256 full and partial window tile transitions", 33, 1025, 4, 1, 256,
         0, 0, 19, true},
        {"HD256 replicated TP8 rank7", 17, 1025, 2, 2, 256,
         14, 8, -1, false},
        {"packed single-wave device-direct boundary", 1, 8449, 56, 1, 128,
         0, 0, -1, false, false},
        {"HD64 256K capacity totality", 1, 262144, 1, 1, 64,
         0, 0, -1, false, false},
    }};
    constexpr std::array<ROCmFA2KVFormat, 4> formats{{
        ROCmFA2KVFormat::FP32,
        ROCmFA2KVFormat::FP16,
        ROCmFA2KVFormat::BF16,
        ROCmFA2KVFormat::Q8_1,
    }};

    const auto physical =
        llaminar2::rocm::queryROCmFlashAttentionDeviceProperties(0);

    for (const ContextCase &test_case : cases)
    {
        for (ROCmFA2KVFormat format : formats)
        {
            SCOPED_TRACE(
                std::string(test_case.label) + " format=" +
                rocmFA2KVFormatName(format));

            const auto plan =
                llaminar2::rocm::fa2_policy::
                    selectROCmFA2PrefillParallelPlan(
                        {
                            .batch_size = 1,
                            .query_rows = test_case.seq_len,
                            .local_query_heads = test_case.n_heads,
                            .head_dim = test_case.head_dim,
                            .kv_capacity = test_case.kv_capacity,
                            .compute_unit_count =
                                physical.compute_unit_count,
                            .lds_capacity_bytes =
                                physical.lds_capacity_bytes,
                            .requested_axis =
                                attention::AttentionPrefillParallelAxis::
                                    KeyValueContext,
                        });
            ASSERT_TRUE(plan.valid);
            ASSERT_TRUE(plan.usesContextParallelism());
            ASSERT_EQ(
                plan.max_context_partitions,
                (test_case.kv_capacity +
                 llaminar2::rocm::fa2_policy::
                     kROCmFA2CanonicalContextPartitionKeys -
                 1) /
                    llaminar2::rocm::fa2_policy::
                        kROCmFA2CanonicalContextPartitionKeys);

            const size_t output_elements =
                static_cast<size_t>(test_case.seq_len) *
                test_case.n_heads * test_case.head_dim;
            const size_t kv_elements =
                static_cast<size_t>(test_case.kv_capacity) *
                test_case.n_kv_heads * test_case.head_dim;
            const std::vector<float> q_host =
                randomFP32Scaled(output_elements, 0.25f);
            const std::vector<float> k_source =
                randomFP32Scaled(kv_elements, 0.25f);
            const std::vector<float> v_source =
                randomFP32Scaled(kv_elements, 0.25f);
            const std::vector<uint8_t> k_native =
                encodeROCmFA2KV(k_source, format, test_case.head_dim);
            const std::vector<uint8_t> v_native =
                encodeROCmFA2KV(v_source, format, test_case.head_dim);
            ASSERT_FALSE(k_native.empty());
            ASSERT_EQ(k_native.size(), v_native.size());

            std::vector<float> mask_host;
            if (test_case.use_additive_mask)
            {
                mask_host.assign(
                    static_cast<size_t>(test_case.seq_len) *
                        test_case.kv_capacity,
                    0.0f);
                for (int query = 0; query < test_case.seq_len; ++query)
                {
                    for (int key = 240; key < 256; ++key)
                    {
                        mask_host[
                            static_cast<size_t>(query) *
                                test_case.kv_capacity +
                            key] = -1.0e30f;
                    }
                    for (int key = 7;
                         key < test_case.kv_capacity;
                         key += 97)
                    {
                        mask_host[
                            static_cast<size_t>(query) *
                                test_case.kv_capacity +
                            key] = -0.125f;
                    }
                }
            }

            ScopedHIPAllocation d_q;
            ScopedHIPAllocation d_k;
            ScopedHIPAllocation d_v;
            ScopedHIPAllocation d_direct_output;
            ScopedHIPAllocation d_context_output;
            ScopedHIPAllocation d_partial_output;
            ScopedHIPAllocation d_partial_m;
            ScopedHIPAllocation d_partial_l;
            ScopedHIPAllocation d_params;
            ScopedHIPAllocation d_mask;
            ASSERT_TRUE(d_q.allocate(output_elements * sizeof(float)));
            ASSERT_TRUE(d_k.allocate(k_native.size()));
            ASSERT_TRUE(d_v.allocate(v_native.size()));
            ASSERT_TRUE(
                d_direct_output.allocate(output_elements * sizeof(float)));
            constexpr size_t output_guard_words = 16;
            ASSERT_TRUE(d_context_output.allocate(
                (output_elements + output_guard_words) * sizeof(float)));
            ASSERT_TRUE(d_partial_output.allocate(plan.partial_output_bytes));
            ASSERT_TRUE(d_partial_m.allocate(plan.partial_m_bytes));
            ASSERT_TRUE(d_partial_l.allocate(plan.partial_l_bytes));
            ASSERT_TRUE(d_params.allocate(
                sizeof(attention::AttentionDeviceParams)));
            if (test_case.use_additive_mask)
            {
                ASSERT_TRUE(
                    d_mask.allocate(mask_host.size() * sizeof(float)));
            }

            ASSERT_EQ(
                hipMemcpyAsync(
                    d_q.get(), q_host.data(),
                    output_elements * sizeof(float),
                    hipMemcpyHostToDevice, test_stream_),
                hipSuccess);
            ASSERT_EQ(
                hipMemcpyAsync(
                    d_k.get(), k_native.data(), k_native.size(),
                    hipMemcpyHostToDevice, test_stream_),
                hipSuccess);
            ASSERT_EQ(
                hipMemcpyAsync(
                    d_v.get(), v_native.data(), v_native.size(),
                    hipMemcpyHostToDevice, test_stream_),
                hipSuccess);
            if (test_case.use_additive_mask)
            {
                ASSERT_EQ(
                    hipMemcpyAsync(
                        d_mask.get(), mask_host.data(),
                        mask_host.size() * sizeof(float),
                        hipMemcpyHostToDevice, test_stream_),
                    hipSuccess);
            }

            const auto *device_params =
                d_params.as<attention::AttentionDeviceParams>();
            const float *device_mask =
                test_case.use_additive_mask
                    ? d_mask.as<float>()
                    : nullptr;

            const auto launch_direct = [&]() -> int
            {
                switch (format)
                {
                case ROCmFA2KVFormat::FP32:
                    return hipFlashAttn_prefill_fa2(
                        d_q.as<float>(), d_k.as<float>(), d_v.as<float>(),
                        d_direct_output.as<float>(),
                        1, test_case.seq_len, test_case.kv_capacity,
                        test_case.n_heads, test_case.n_kv_heads,
                        test_case.head_dim, true, test_case.window_size,
                        0, device_params, device_mask,
                        static_cast<void *>(test_stream_),
                        test_case.head_start,
                        test_case.replicated_gqa_n_rep);
                case ROCmFA2KVFormat::FP16:
                    return hipFlashAttn_prefill_fa2_fp16(
                        d_q.as<float>(), d_k.get(), d_v.get(),
                        d_direct_output.as<float>(),
                        1, test_case.seq_len, test_case.kv_capacity,
                        test_case.n_heads, test_case.n_kv_heads,
                        test_case.head_dim, true, test_case.window_size,
                        0, device_params, device_mask,
                        static_cast<void *>(test_stream_),
                        test_case.head_start,
                        test_case.replicated_gqa_n_rep);
                case ROCmFA2KVFormat::BF16:
                    return hipFlashAttn_prefill_fa2_bf16(
                        d_q.as<float>(), d_k.get(), d_v.get(),
                        d_direct_output.as<float>(),
                        1, test_case.seq_len, test_case.kv_capacity,
                        test_case.n_heads, test_case.n_kv_heads,
                        test_case.head_dim, true, test_case.window_size,
                        0, device_params, device_mask,
                        static_cast<void *>(test_stream_),
                        test_case.head_start,
                        test_case.replicated_gqa_n_rep);
                case ROCmFA2KVFormat::Q8_1:
                    return hipFlashAttn_prefill_fa2_q8_1(
                        d_q.as<float>(), d_k.get(), d_v.get(),
                        d_direct_output.as<float>(),
                        1, test_case.seq_len, test_case.kv_capacity,
                        test_case.n_heads, test_case.n_kv_heads,
                        test_case.head_dim, true, test_case.window_size,
                        0, device_params, device_mask,
                        static_cast<void *>(test_stream_),
                        test_case.head_start,
                        test_case.replicated_gqa_n_rep);
                }
                return -1;
            };

            const auto launch_context =
                [&](int partition_slots,
                    int reducer_wavefronts,
                    int reducer_block_slots,
                    int phase_block_slots) -> int
            {
                const auto invoke = [&](auto launcher) -> int
                {
                    return launcher(
                        d_q.as<float>(), d_k.get(), d_v.get(),
                        d_context_output.as<float>(),
                        d_partial_output.as<float>(),
                        d_partial_m.as<float>(),
                        d_partial_l.as<float>(),
                        1, test_case.seq_len, test_case.kv_capacity,
                        test_case.n_heads, test_case.n_kv_heads,
                        test_case.head_dim, true, test_case.window_size,
                        0, device_params, device_mask,
                        llaminar2::rocm::fa2_policy::
                            kROCmFA2CanonicalContextPartitionKeys,
                        plan.max_context_partitions,
                        partition_slots,
                        phase_block_slots,
                        plan.device_direct_partition_limit,
                        reducer_wavefronts,
                        reducer_block_slots,
                        static_cast<void *>(test_stream_),
                        test_case.head_start,
                        test_case.replicated_gqa_n_rep);
                };

                switch (format)
                {
                case ROCmFA2KVFormat::FP32:
                    return invoke(
                        hipFlashAttn_prefill_fa2_context_parallel);
                case ROCmFA2KVFormat::FP16:
                    return invoke(
                        hipFlashAttn_prefill_fa2_fp16_context_parallel);
                case ROCmFA2KVFormat::BF16:
                    return invoke(
                        hipFlashAttn_prefill_fa2_bf16_context_parallel);
                case ROCmFA2KVFormat::Q8_1:
                    return invoke(
                        hipFlashAttn_prefill_fa2_q8_1_context_parallel);
                }
                return -1;
            };

            attention::AttentionDeviceParams initial_params{
                .kv_len = test_case.seq_len,
                .kv_stride = test_case.kv_capacity,
                .position_offset = 0,
                .mask_stride = test_case.kv_capacity,
            };
            ASSERT_EQ(
                hipMemcpyAsync(
                    d_params.get(), &initial_params,
                    sizeof(initial_params), hipMemcpyHostToDevice,
                    test_stream_),
                hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(test_stream_), hipSuccess);

            hipGraph_t graph = nullptr;
            hipGraphExec_t graph_exec = nullptr;
            bool context_launch_recorded = false;
            hipError_t end_capture_status = hipSuccess;
            {
                GraphCaptureGuard capture_guard;
                ASSERT_EQ(
                    hipStreamBeginCapture(
                        test_stream_, hipStreamCaptureModeGlobal),
                    hipSuccess);
                context_launch_recorded =
                    launch_context(
                        plan.context_partition_slots,
                        plan.reducer_dimension_wavefronts,
                        plan.reducer_block_slots,
                        plan.context_phase_block_slots) == 0;
                end_capture_status =
                    hipStreamEndCapture(test_stream_, &graph);
            }
            ASSERT_TRUE(context_launch_recorded);
            ASSERT_EQ(end_capture_status, hipSuccess);
            ASSERT_NE(graph, nullptr);
            size_t graph_node_count = 0;
            ASSERT_EQ(
                hipGraphGetNodes(graph, nullptr, &graph_node_count),
                hipSuccess);
            ASSERT_EQ(graph_node_count, 3u)
                << "ROCm context FA2 must remain one guarded direct kernel, "
                   "one guarded phase, and one guarded reducer";
            // Certify the actual compiled producer, including native formats
            // whose scalar-to-vector register moves can change occupancy.
            // A source-level LDS estimate alone cannot prove three resident CTAs.
            if (test_case.head_dim == 256)
            {
                std::vector<hipGraphNode_t> nodes(graph_node_count);
                ASSERT_EQ(hipGraphGetNodes(graph, nodes.data(), &graph_node_count), hipSuccess);
                int phase_nodes = 0;
                int query_nodes = 0;
                for (const auto node : nodes)
                {
                    hipKernelNodeParams native{};
                    ASSERT_EQ(hipGraphKernelNodeGetParams(node, &native), hipSuccess);
                    if (native.sharedMemBytes && native.gridDim.y == 1 &&
                        native.gridDim.x == static_cast<unsigned>(plan.context_phase_block_slots))
                    {
                        ++phase_nodes;
                        EXPECT_EQ(native.sharedMemBytes, plan.tile.lds_bytes);
                        EXPECT_EQ(native.blockDim.x * native.blockDim.y * native.blockDim.z, 256U);
                        int resident_blocks = 0;
                        ASSERT_EQ(hipOccupancyMaxActiveBlocksPerMultiprocessor(
                            &resident_blocks, native.func, 256, native.sharedMemBytes), hipSuccess);
                        EXPECT_GE(resident_blocks, 3);
                        hipFuncAttributes attributes{};
                        ASSERT_EQ(hipFuncGetAttributes(&attributes, native.func), hipSuccess);
                        EXPECT_EQ(attributes.localSizeBytes, 0U);
                        std::cout << "native_fa2_residency format=" << rocmFA2KVFormatName(format)
                                  << " query_rows=" << test_case.seq_len
                                  << " groups_per_cu=" << resident_blocks
                                  << " dynamic_lds_bytes=" << native.sharedMemBytes
                                  << " private_bytes=" << attributes.localSizeBytes
                                  << " registers=" << attributes.numRegs
                                  << " grid_x=" << native.gridDim.x
                                  << " kernel=" << hipKernelNameRefByPtr(native.func, test_stream_)
                                  << std::endl;
                    }
                    else if (native.sharedMemBytes)
                    {
                        ++query_nodes;
                        // The guarded query scan has less parallel work and
                        // retains concurrent K/V loads without the overwrite barrier.
                        EXPECT_EQ(native.sharedMemBytes, 26432U);
                    }
                }
                ASSERT_EQ(phase_nodes, 1);
                ASSERT_EQ(query_nodes, 1);
            }

            ASSERT_EQ(
                hipGraphInstantiate(
                    &graph_exec, graph, nullptr, nullptr, 0),
                hipSuccess);

            const std::array<int, 10> live_lengths{{
                test_case.seq_len,
                255,
                256,
                257,
                513,
                8192,
                8193,
                test_case.kv_capacity,
                257,
                test_case.seq_len,
            }};
            std::vector<float> direct_output(output_elements);
            std::vector<float> context_output(output_elements);
            std::array<uint32_t, output_guard_words> output_guard{};
            const auto verify_output_guard = [&]()
            {
                ASSERT_EQ(hipMemcpyAsync(
                    output_guard.data(), d_context_output.as<float>() + output_elements,
                    sizeof(output_guard), hipMemcpyDeviceToHost, test_stream_), hipSuccess);
                ASSERT_EQ(hipStreamSynchronize(test_stream_), hipSuccess);
                for (const uint32_t word : output_guard)
                    EXPECT_EQ(word, 0xa5a5a5a5U);
            };
            for (int live_kv_len : live_lengths)
            {
                if (live_kv_len > test_case.kv_capacity ||
                    live_kv_len < test_case.seq_len)
                {
                    continue;
                }
                SCOPED_TRACE(
                    "live_kv_len=" + std::to_string(live_kv_len));
                const attention::AttentionDeviceParams params{
                    .kv_len = live_kv_len,
                    .kv_stride = test_case.kv_capacity,
                    .position_offset = live_kv_len - test_case.seq_len,
                    .mask_stride = test_case.kv_capacity,
                };
                ASSERT_EQ(
                    hipMemcpyAsync(
                        d_params.get(), &params, sizeof(params),
                        hipMemcpyHostToDevice, test_stream_),
                    hipSuccess);
                // Each retained replay starts with dirty summary capacity.
                // Shortening after the maximum must never consume stale tuples;
                // output stripes must stop before the allocation-end sentinel.
                ASSERT_EQ(hipMemsetAsync(d_partial_output.get(), 0xff,
                    plan.partial_output_bytes, test_stream_), hipSuccess);
                ASSERT_EQ(hipMemsetAsync(d_partial_m.get(), 0xff,
                    plan.partial_m_bytes, test_stream_), hipSuccess);
                ASSERT_EQ(hipMemsetAsync(d_partial_l.get(), 0xff,
                    plan.partial_l_bytes, test_stream_), hipSuccess);
                ASSERT_EQ(hipMemsetAsync(d_context_output.get(), 0xa5,
                    (output_elements + output_guard_words) * sizeof(float), test_stream_), hipSuccess);
                ASSERT_EQ(launch_direct(), 0);
                ASSERT_EQ(
                    hipGraphLaunch(graph_exec, test_stream_),
                    hipSuccess);
                ASSERT_EQ(
                    hipMemcpyAsync(
                        direct_output.data(), d_direct_output.get(),
                        output_elements * sizeof(float),
                        hipMemcpyDeviceToHost, test_stream_),
                    hipSuccess);
                ASSERT_EQ(
                    hipMemcpyAsync(
                        context_output.data(), d_context_output.get(),
                        output_elements * sizeof(float),
                        hipMemcpyDeviceToHost, test_stream_),
                    hipSuccess);
                ASSERT_EQ(hipStreamSynchronize(test_stream_), hipSuccess);
                ASSERT_FALSE(
                    hasNaNOrInf(direct_output.data(), output_elements));
                ASSERT_FALSE(
                    hasNaNOrInf(context_output.data(), output_elements));
                EXPECT_TRUE(expectBitwiseEqualFP32Rows(
                    context_output.data(), direct_output.data(),
                    output_elements,
                    std::string(test_case.label) + " " +
                        rocmFA2KVFormatName(format) +
                        " captured context/direct"));
                verify_output_guard();
            }

            /*
             * The long boundary case exists solely to cross the device-live
             * direct/context predicate in one captured graph. Physical slot,
             * reducer, and phase-grid totality are already crossed by every
             * native format in the compact cases below; repeating their full
             * Cartesian sweep at 8K would add no distinct correctness claim.
             */
            if (!test_case.sweep_physical_candidates)
            {
                ASSERT_EQ(hipGraphExecDestroy(graph_exec), hipSuccess);
                ASSERT_EQ(hipGraphDestroy(graph), hipSuccess);
                continue;
            }

            /*
             * Physical slots and output-dimension stripes are economy knobs,
             * never arithmetic knobs. Cross their complete useful range at
             * maximum live length so the forthcoming tournament cannot install
             * a faster candidate that changes a single output byte.
             */
            const attention::AttentionDeviceParams maximum_params{
                .kv_len = test_case.kv_capacity,
                .kv_stride = test_case.kv_capacity,
                .position_offset =
                    test_case.kv_capacity - test_case.seq_len,
                .mask_stride = test_case.kv_capacity,
            };
            ASSERT_EQ(
                hipMemcpyAsync(
                    d_params.get(), &maximum_params,
                    sizeof(maximum_params), hipMemcpyHostToDevice,
                    test_stream_),
                hipSuccess);
            ASSERT_EQ(launch_direct(), 0);
            ASSERT_EQ(
                hipMemcpyAsync(
                    direct_output.data(), d_direct_output.get(),
                    output_elements * sizeof(float),
                    hipMemcpyDeviceToHost, test_stream_),
                hipSuccess);

            const int maximum_reducer_wavefronts =
                llaminar2::rocm::fa2_policy::
                    maximumROCmFA2ReducerWavefronts(
                        test_case.head_dim);
            for (int slots = 1;
                 slots <= plan.max_context_partitions;
                 ++slots)
            {
                for (int wavefronts = 1;
                     wavefronts <= maximum_reducer_wavefronts;
                     wavefronts *= 2)
                {
                    const int logical_blocks = static_cast<int>(
                        llaminar2::rocm::fa2_policy::
                            rocmFA2ReducerLogicalBlocks(
                                {
                                    .batch_size = 1,
                                    .query_rows = test_case.seq_len,
                                    .local_query_heads = test_case.n_heads,
                                    .head_dim = test_case.head_dim,
                                    .kv_capacity = test_case.kv_capacity,
                                    .compute_unit_count =
                                        physical.compute_unit_count,
                                },
                                wavefronts));
                    ASSERT_GT(logical_blocks, 0);

                    std::vector<int> reducer_block_candidates;
                    const auto add_reducer_blocks =
                        [&](int candidate)
                    {
                        if (candidate > 0 &&
                            candidate <= logical_blocks &&
                            std::find(
                                reducer_block_candidates.begin(),
                                reducer_block_candidates.end(),
                                candidate) ==
                                reducer_block_candidates.end())
                        {
                            reducer_block_candidates.push_back(candidate);
                        }
                    };
                    for (int candidate = 1;
                         candidate > 0 && candidate <= logical_blocks;
                         candidate *= 2)
                    {
                        add_reducer_blocks(candidate);
                        if (candidate > logical_blocks / 2)
                            break;
                    }
                    add_reducer_blocks(
                        (physical.compute_unit_count + 1) / 2);
                    add_reducer_blocks(physical.compute_unit_count);
                    add_reducer_blocks(2 * physical.compute_unit_count);
                    add_reducer_blocks(logical_blocks);

                    for (const int reducer_blocks :
                         reducer_block_candidates)
                    {
                        SCOPED_TRACE(
                            "slots=" + std::to_string(slots) +
                            " reducer_wavefronts=" +
                            std::to_string(wavefronts) +
                            " reducer_blocks=" +
                            std::to_string(reducer_blocks));
                        ASSERT_EQ(
                            launch_context(
                                slots,
                                wavefronts,
                                reducer_blocks,
                                llaminar2::rocm::fa2_policy::
                                    selectROCmFA2ContextPhaseBlockSlots(
                                        {
                                            .batch_size = 1,
                                            .query_rows = test_case.seq_len,
                                            .local_query_heads =
                                                test_case.n_heads,
                                            .head_dim = test_case.head_dim,
                                            .kv_capacity =
                                                test_case.kv_capacity,
                                            .compute_unit_count =
                                                physical.compute_unit_count,
                                            .lds_capacity_bytes =
                                                physical.lds_capacity_bytes,
                                        },
                                        plan.tile,
                                        slots)),
                            0);
                        ASSERT_EQ(
                            hipMemcpyAsync(
                                context_output.data(),
                                d_context_output.get(),
                                output_elements * sizeof(float),
                                hipMemcpyDeviceToHost, test_stream_),
                            hipSuccess);
                        ASSERT_EQ(
                            hipStreamSynchronize(test_stream_),
                            hipSuccess);
                        EXPECT_TRUE(expectBitwiseEqualFP32Rows(
                            context_output.data(), direct_output.data(),
                            output_elements,
                            std::string(test_case.label) + " " +
                                rocmFA2KVFormatName(format) +
                                " candidate geometry"));
                    }
                }
            }

            /*
             * Physical phase residency is independent of partition ownership
             * and reducer geometry. Sweep it separately to avoid an expensive
             * Cartesian product while still proving that persistent task
             * striding cannot alter any summary or final output byte.
             */
            const int logical_phase_blocks = static_cast<int>(
                llaminar2::rocm::fa2_policy::
                    rocmFA2ContextPhaseLogicalBlocks(
                        {
                            .batch_size = 1,
                            .query_rows = test_case.seq_len,
                            .local_query_heads = test_case.n_heads,
                            .head_dim = test_case.head_dim,
                            .kv_capacity = test_case.kv_capacity,
                            .compute_unit_count =
                                physical.compute_unit_count,
                            .lds_capacity_bytes =
                                physical.lds_capacity_bytes,
                        },
                        plan.tile,
                        plan.context_partition_slots));
            ASSERT_GT(logical_phase_blocks, 0);
            std::vector<int> phase_block_candidates;
            const auto add_phase_blocks = [&](int candidate)
            {
                if (candidate > 0 &&
                    candidate <= logical_phase_blocks &&
                    std::find(
                        phase_block_candidates.begin(),
                        phase_block_candidates.end(),
                        candidate) == phase_block_candidates.end())
                {
                    phase_block_candidates.push_back(candidate);
                }
            };
            for (const int candidate : {1, 2, 4, 8, 16})
                add_phase_blocks(candidate);
            add_phase_blocks((physical.compute_unit_count + 1) / 2);
            add_phase_blocks(physical.compute_unit_count);
            add_phase_blocks(2 * physical.compute_unit_count);
            add_phase_blocks(plan.context_phase_block_slots);

            for (const int phase_blocks : phase_block_candidates)
            {
                SCOPED_TRACE(
                    "persistent_phase_blocks=" +
                    std::to_string(phase_blocks));
                ASSERT_EQ(
                    launch_context(
                        plan.context_partition_slots,
                        plan.reducer_dimension_wavefronts,
                        plan.reducer_block_slots,
                        phase_blocks),
                    0);
                ASSERT_EQ(
                    hipMemcpyAsync(
                        context_output.data(),
                        d_context_output.get(),
                        output_elements * sizeof(float),
                        hipMemcpyDeviceToHost, test_stream_),
                    hipSuccess);
                ASSERT_EQ(
                    hipStreamSynchronize(test_stream_),
                    hipSuccess);
                EXPECT_TRUE(expectBitwiseEqualFP32Rows(
                    context_output.data(), direct_output.data(),
                    output_elements,
                    std::string(test_case.label) + " " +
                        rocmFA2KVFormatName(format) +
                        " persistent phase grid"));
            }

            verify_output_guard();
            ASSERT_EQ(hipGraphExecDestroy(graph_exec), hipSuccess);
            ASSERT_EQ(hipGraphDestroy(graph), hipSuccess);
        }
    }
}

/**
 * @brief Certify production ROCm FA2 policy dispatch and graph replay.
 *
 * This test enters through `ROCmFlashAttentionKernelT::compute_tensor()` rather
 * than a raw wrapper. Geometry-selected policy must resolve to the native
 * context transaction, consume an arena sized from that plan, and capture one
 * device K/V-length producer followed by the guarded direct, phase, and reducer
 * nodes.
 * The same graph then crosses one through five live context partitions and
 * returns to a shorter prefix without host-side physical dispatch or recapture.
 *
 * Every native cache format is compared byte-for-byte with the production
 * query-sequence policy. PerfStats must independently report both selected
 * axes, preventing a future implementation from making the numerical check
 * green by silently substituting the direct route.
 */
TEST_F(
    Test__ROCmFlashAttentionParity,
    ComputeTensorGeometrySelectedContextGraphAllNativeFormatsIsQueryByteExact)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }
    ASSERT_FALSE(debugEnv().rocm.fa_disable_native_kv)
        << "Production native-K/V dispatch must remain enabled for this gate";

    ScopedEnvironmentVariable perf_stats(
        "LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();

    constexpr int batch_size = 1;
    constexpr int seq_len = 17;
    constexpr int kv_capacity = 1025;
    constexpr int n_heads = 16;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 256;
    constexpr int q_width = n_heads * head_dim;
    constexpr int kv_width = n_kv_heads * head_dim;
    constexpr std::array<int, 6> live_lengths{{
        seq_len, 256, 257, 513, kv_capacity, 256,
    }};
    constexpr std::array<ROCmFA2KVFormat, 4> formats{{
        ROCmFA2KVFormat::FP32,
        ROCmFA2KVFormat::FP16,
        ROCmFA2KVFormat::BF16,
        ROCmFA2KVFormat::Q8_1,
    }};

    const size_t q_elements =
        static_cast<size_t>(seq_len) * q_width;
    const size_t kv_elements =
        static_cast<size_t>(kv_capacity) * kv_width;
    const std::vector<float> q_host =
        randomFP32Scaled(q_elements, 0.25f);
    const std::vector<float> k_host =
        randomFP32Scaled(kv_elements, 0.25f);
    const std::vector<float> v_host =
        randomFP32Scaled(kv_elements, 0.25f);
    const DeviceId device = DeviceId::rocm(0);

    const attention::AttentionExecutionPolicy query_policy{
        .prefill_parallel_axis =
            attention::AttentionPrefillParallelAxis::QuerySequence,
    };
    const attention::AttentionExecutionPolicy geometry_policy{
        .prefill_parallel_axis =
            attention::AttentionPrefillParallelAxis::GeometrySelected,
    };
    const attention::AttentionPrefillCaptureGeometry capture_geometry{
        .batch_size = batch_size,
        .query_rows = seq_len,
        .local_query_heads = n_heads,
        .head_dim = head_dim,
        .kv_capacity = kv_capacity,
        .execution_policy = geometry_policy,
    };
    const auto physical =
        llaminar2::rocm::queryROCmFlashAttentionDeviceProperties(0);
    const auto geometry_plan =
        llaminar2::rocm::fa2_policy::selectROCmFA2PrefillParallelPlan({
            .batch_size = batch_size,
            .query_rows = seq_len,
            .local_query_heads = n_heads,
            .head_dim = head_dim,
            .kv_capacity = kv_capacity,
            .compute_unit_count = physical.compute_unit_count,
            .lds_capacity_bytes = physical.lds_capacity_bytes,
            .requested_axis = geometry_policy.prefill_parallel_axis,
        });
    ASSERT_TRUE(geometry_plan.valid);
    ASSERT_TRUE(geometry_plan.usesContextParallelism());
    ASSERT_EQ(geometry_plan.device_direct_partition_limit, 1);
    ASSERT_EQ(geometry_plan.max_context_partitions, 5);

    const auto make_native_kv = [](
                                    const std::vector<float> &values,
                                    ROCmFA2KVFormat format)
        -> std::shared_ptr<TensorBase>
    {
        const std::vector<size_t> shape{
            static_cast<size_t>(kv_capacity),
            static_cast<size_t>(kv_width),
        };
        switch (format)
        {
        case ROCmFA2KVFormat::FP32:
        {
            auto tensor = std::make_shared<FP32Tensor>(shape);
            std::copy(
                values.begin(), values.end(), tensor->mutable_data());
            return tensor;
        }
        case ROCmFA2KVFormat::FP16:
        {
            std::vector<uint16_t> native(values.size());
            quantizeToFP16(values.data(), native.data(), native.size());
            return std::make_shared<FP16Tensor>(shape, std::move(native));
        }
        case ROCmFA2KVFormat::BF16:
        {
            auto tensor = std::make_shared<BF16Tensor>(shape);
            tensor->from_fp32(values.data(), values.size());
            return tensor;
        }
        case ROCmFA2KVFormat::Q8_1:
            return Q8_1Tensor::quantize_from_fp32(values.data(), shape);
        }
        return nullptr;
    };

    const auto enlarge_context_workspace =
        [&geometry_plan](WorkspaceRequirements *requirements)
    {
        ASSERT_NE(requirements, nullptr);
        const auto require_capacity =
            [requirements](const char *name, size_t bytes)
        {
            for (auto &buffer : requirements->buffers)
            {
                if (buffer.name == name)
                {
                    buffer.size_bytes =
                        std::max(buffer.size_bytes, bytes);
                    return;
                }
            }
            requirements->buffers.push_back(
                {name, bytes, 256, true});
        };
        require_capacity(
            llaminar2::rocm::AttentionWorkspaceBuffers::PARTIAL_OUTPUT,
            geometry_plan.partial_output_bytes);
        require_capacity(
            llaminar2::rocm::AttentionWorkspaceBuffers::PARTIAL_M,
            geometry_plan.partial_m_bytes);
        require_capacity(
            llaminar2::rocm::AttentionWorkspaceBuffers::PARTIAL_L,
            geometry_plan.partial_l_bytes);
    };

    for (ROCmFA2KVFormat format : formats)
    {
        SCOPED_TRACE(rocmFA2KVFormatName(format));

        FP32Tensor q_tensor({
            static_cast<size_t>(seq_len),
            static_cast<size_t>(q_width),
        });
        FP32Tensor query_output({
            static_cast<size_t>(seq_len),
            static_cast<size_t>(q_width),
        });
        FP32Tensor context_output({
            static_cast<size_t>(seq_len),
            static_cast<size_t>(q_width),
        });
        std::copy(q_host.begin(), q_host.end(), q_tensor.mutable_data());
        std::shared_ptr<TensorBase> k_tensor =
            make_native_kv(k_host, format);
        std::shared_ptr<TensorBase> v_tensor =
            make_native_kv(v_host, format);
        ASSERT_NE(k_tensor, nullptr);
        ASSERT_NE(v_tensor, nullptr);

        hipStream_t stream = nullptr;
        ASSERT_EQ(
            hipStreamCreateWithFlags(&stream, hipStreamNonBlocking),
            hipSuccess);
        ScopedHIPAllocation device_live_length;
        ASSERT_TRUE(device_live_length.allocate(sizeof(int)));

        auto &transfer = TransferEngine::instance();
        ASSERT_TRUE(transfer.uploadFull(&q_tensor, device, stream).success);
        ASSERT_TRUE(transfer.uploadFull(k_tensor.get(), device, stream).success);
        ASSERT_TRUE(transfer.uploadFull(v_tensor.get(), device, stream).success);
        ASSERT_TRUE(transfer.uploadFull(&query_output, device, stream).success);
        ASSERT_TRUE(transfer.uploadFull(&context_output, device, stream).success);
        ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

        llaminar2::rocm::ROCmFlashAttentionKernelT<
            ActivationPrecision::FP32>
            query_kernel(0);
        llaminar2::rocm::ROCmFlashAttentionKernelT<
            ActivationPrecision::FP32>
            context_kernel(0);
        query_kernel.setGPUStream(stream);
        context_kernel.setGPUStream(stream);

        WorkspaceRequirements requirements =
            context_kernel.getWorkspaceRequirements(
                /*m=*/1, n_heads, head_dim);
        enlarge_context_workspace(&requirements);
        DeviceWorkspaceManager workspace(
            device,
            requirements.total_bytes_with_alignment() + 4096);
        ASSERT_TRUE(workspace.allocate(requirements));
        query_kernel.bindWorkspace(&workspace);
        context_kernel.bindWorkspace(&workspace);

        const auto compute_with_policy =
            [&](llaminar2::rocm::ROCmFlashAttentionKernelT<
                    ActivationPrecision::FP32> &kernel,
                FP32Tensor *output,
                int live_length,
                const attention::AttentionExecutionPolicy &policy)
        {
            return kernel.compute_tensor(
                &q_tensor, k_tensor.get(), v_tensor.get(), output,
                batch_size, seq_len, live_length,
                n_heads, n_kv_heads, head_dim,
                /*causal=*/true,
                /*window_size=*/-1,
                /*workspace_scores=*/nullptr,
                /*workspace_mask=*/nullptr,
                &mpi_ctx_,
                /*device_idx=*/0,
                /*head_start=*/0,
                n_heads,
                n_kv_heads,
                /*gqa_n_rep=*/0,
                policy);
        };

        const int capture_live_length = live_lengths.front();
        ASSERT_EQ(
            hipMemcpyAsync(
                device_live_length.get(), &capture_live_length,
                sizeof(capture_live_length), hipMemcpyHostToDevice,
                stream),
            hipSuccess);
        ASSERT_TRUE(context_kernel.prepareDynamicAttnParams(
            capture_live_length,
            capture_live_length - seq_len,
            /*query_rows=*/1,
            stream,
            kv_capacity));
        ASSERT_TRUE(compute_with_policy(
            context_kernel,
            &context_output,
            capture_live_length,
            geometry_policy));
        ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

        hipGraph_t graph = nullptr;
        hipGraphExec_t graph_exec = nullptr;
        {
            GraphCaptureGuard capture_guard;
            ASSERT_EQ(
                hipStreamBeginCapture(
                    stream, hipStreamCaptureModeGlobal),
                hipSuccess);
            ASSERT_TRUE(
                context_kernel.
                    prepareDynamicAttnParamsFromDeviceSequenceState(
                        device_live_length.as<int>(),
                        seq_len,
                        /*query_rows=*/1,
                        stream,
                        kv_capacity,
                        /*active_query_rows_device=*/nullptr,
                        capture_geometry));
            ASSERT_TRUE(compute_with_policy(
                context_kernel,
                &context_output,
                capture_live_length,
                geometry_policy));
            ASSERT_EQ(
                hipStreamEndCapture(stream, &graph),
                hipSuccess);
        }
        ASSERT_NE(graph, nullptr);
        ASSERT_EQ(
            hipGraphInstantiate(
                &graph_exec, graph, nullptr, nullptr, 0),
            hipSuccess);
        size_t graph_node_count = 0;
        ASSERT_EQ(
            hipGraphGetNodes(graph, nullptr, &graph_node_count),
            hipSuccess);
        ASSERT_EQ(graph_node_count, 4u)
            << "Production ROCm prefill must capture one device-state "
               "producer, one guarded direct kernel, one context phase, and "
               "one reducer";

        std::vector<float> query_host(q_elements);
        std::vector<float> context_host(q_elements);
        for (int live_length : live_lengths)
        {
            SCOPED_TRACE(
                "live_length=" + std::to_string(live_length));
            ASSERT_EQ(
                hipMemcpyAsync(
                    device_live_length.get(), &live_length,
                    sizeof(live_length), hipMemcpyHostToDevice,
                    stream),
                hipSuccess);
            ASSERT_EQ(hipGraphLaunch(graph_exec, stream), hipSuccess);
            ASSERT_TRUE(query_kernel.prepareDynamicAttnParams(
                live_length,
                live_length - seq_len,
                /*query_rows=*/1,
                stream,
                kv_capacity));
            ASSERT_TRUE(compute_with_policy(
                query_kernel,
                &query_output,
                live_length,
                query_policy));
            ASSERT_EQ(
                hipMemcpyAsync(
                    context_host.data(), context_output.gpu_data_ptr(),
                    q_elements * sizeof(float),
                    hipMemcpyDeviceToHost, stream),
                hipSuccess);
            ASSERT_EQ(
                hipMemcpyAsync(
                    query_host.data(), query_output.gpu_data_ptr(),
                    q_elements * sizeof(float),
                    hipMemcpyDeviceToHost, stream),
                hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
            EXPECT_TRUE(expectBitwiseEqualFP32Rows(
                context_host.data(), query_host.data(), q_elements,
                std::string(rocmFA2KVFormatName(format)) +
                    " production context/query"));
        }

        ASSERT_EQ(hipGraphExecDestroy(graph_exec), hipSuccess);
        ASSERT_EQ(hipGraphDestroy(graph), hipSuccess);
        ASSERT_EQ(hipStreamDestroy(stream), hipSuccess);
    }

    const std::vector<PerfStatRecord> records =
        PerfStatsCollector::snapshot({"gpu_graph_inventory"});
    const auto recorded =
        [&records](const char *selected_axis, const char *schedule)
    {
        return std::any_of(
            records.begin(), records.end(),
            [&](const PerfStatRecord &record)
            {
                const auto selected =
                    record.tags.find("selected_axis");
                const auto kv_storage =
                    record.tags.find("kv_storage");
                return record.name ==
                           "rocm_fa2_parallel_plan_selections" &&
                       selected != record.tags.end() &&
                       selected->second == selected_axis &&
                       kv_storage != record.tags.end() &&
                       kv_storage->second == schedule;
            });
    };
    for (const char *schedule : {"fp32", "FP16", "BF16", "Q8_1"})
    {
        EXPECT_TRUE(recorded("query_sequence", schedule));
        EXPECT_TRUE(recorded("key_value_context", schedule));
    }
    PerfStatsCollector::reset();
}

TEST_F(Test__ROCmFlashAttentionParity, DeviceResidentPrefillHonorsExternalMask)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    constexpr int seq_len = 2;
    constexpr int n_heads = 1;
    constexpr int n_kv_heads = 1;
    constexpr int head_dim = 64;
    const size_t q_size = seq_len * n_heads * head_dim;
    const size_t kv_size = seq_len * n_kv_heads * head_dim;
    const size_t out_size = q_size;

    std::vector<float> Q_data(q_size, 0.0f);
    std::vector<float> K_data(kv_size, 0.0f);
    std::vector<float> V_data(kv_size, 0.0f);
    for (int d = 0; d < head_dim; ++d)
    {
        V_data[d] = 1.0f;
        V_data[head_dim + d] = 100.0f;
    }
    std::vector<float> rocm_output(out_size, 0.0f);

    FP32Tensor mask_tensor({static_cast<size_t>(seq_len), static_cast<size_t>(seq_len)});
    float *mask = mask_tensor.mutable_data();
    mask[0] = 0.0f;
    mask[1] = -std::numeric_limits<float>::infinity();
    mask[2] = 0.0f;
    mask[3] = 0.0f;
    auto upload = TransferEngine::instance().uploadFull(&mask_tensor, DeviceId::rocm(0));
    ASSERT_TRUE(upload.success) << upload.error;
    ASSERT_NE(mask_tensor.gpu_data_ptr(), nullptr);

    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);
    bindAttentionStream(rocm_kernel);

    float *d_Q = nullptr;
    float *d_K = nullptr;
    float *d_V = nullptr;
    float *d_output = nullptr;
    ASSERT_EQ(hipMalloc(&d_Q, q_size * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipMalloc(&d_K, kv_size * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipMalloc(&d_V, kv_size * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipMalloc(&d_output, out_size * sizeof(float)), hipSuccess);

    ASSERT_EQ(hipMemcpy(d_Q, Q_data.data(), q_size * sizeof(float), hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipMemcpy(d_K, K_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipMemcpy(d_V, V_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipMemset(d_output, 0, out_size * sizeof(float)), hipSuccess);

    const bool rocm_success = rocm_kernel.compute(
        d_Q, d_K, d_V, d_output,
        seq_len, n_heads, n_kv_heads, head_dim,
        false,   // external mask owns causality for continuation chunks
        -1,
        nullptr,
        nullptr,
        nullptr,
        &mask_tensor,
        false,
        &mpi_ctx_,
        0);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_TRUE(rocm_success);

    ASSERT_EQ(hipMemcpy(rocm_output.data(), d_output, out_size * sizeof(float), hipMemcpyDeviceToHost), hipSuccess);

    (void)hipFree(d_Q);
    (void)hipFree(d_K);
    (void)hipFree(d_V);
    (void)hipFree(d_output);

    for (int d = 0; d < head_dim; ++d)
    {
        EXPECT_NEAR(rocm_output[d], 1.0f, 1e-4f) << "row 0 dim " << d;
        EXPECT_NEAR(rocm_output[head_dim + d], 50.5f, 1e-4f) << "row 1 dim " << d;
    }
}

// ============================================================================
// Flash Decoding (Decode) Parity Tests
// ============================================================================

TEST_F(Test__ROCmFlashAttentionParity, FlashDecode_FP32_SmallKVLen)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    // Decode: single query attending to small KV cache
    constexpr int kv_len = 16;
    constexpr int n_heads = 4;
    constexpr int n_kv_heads = 4;
    constexpr int head_dim = 64;
    constexpr int seq_len = 1; // Decode = single query
    const size_t q_size = seq_len * n_heads * head_dim;
    const size_t kv_size = kv_len * n_kv_heads * head_dim;
    const size_t out_size = seq_len * n_heads * head_dim;

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);
    std::vector<float> cpu_output(out_size, 0.0f);
    std::vector<float> rocm_output(out_size, 0.0f);

    // CPU reference - for decode with seq_len=1, use compute_decode
    // The CPU kernel expects Q[seq_len, n_heads, head_dim], K[kv_len, n_kv_heads, head_dim]
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    bool cpu_success = cpu_kernel.compute_decode(
        Q_data.data(), K_data.data(), V_data.data(), cpu_output.data(),
        seq_len, kv_len, n_heads, n_kv_heads, head_dim,
        false); // Non-causal for decode (attend to full KV cache)
    ASSERT_TRUE(cpu_success);

    // ROCm kernel (decode path)
    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);

    // Setup workspace for FlashDecode (required for multi-block reduction)
    ASSERT_TRUE(setupWorkspace(rocm_kernel, seq_len, n_heads, head_dim));

    float *d_Q, *d_K, *d_V, *d_output;
    (void)hipMalloc(&d_Q, q_size * sizeof(float));
    (void)hipMalloc(&d_K, kv_size * sizeof(float));
    (void)hipMalloc(&d_V, kv_size * sizeof(float));
    (void)hipMalloc(&d_output, out_size * sizeof(float));

    (void)hipMemcpy(d_Q, Q_data.data(), q_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_K, K_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_V, V_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemset(d_output, 0, out_size * sizeof(float));

    // Use compute_decode for single-query path
    bool rocm_success = rocm_kernel.compute_decode(
        d_Q, d_K, d_V, d_output,
        seq_len, kv_len, n_heads, n_kv_heads, head_dim,
        false, // Non-causal
        0);    // position_offset
    (void)hipDeviceSynchronize();

    ASSERT_TRUE(rocm_success) << "ROCm decode attention failed";

    (void)hipMemcpy(rocm_output.data(), d_output, out_size * sizeof(float), hipMemcpyDeviceToHost);

    // Cleanup workspace before freeing GPU memory
    cleanupWorkspace(rocm_kernel);

    (void)hipFree(d_Q);
    (void)hipFree(d_K);
    (void)hipFree(d_V);
    (void)hipFree(d_output);

    ASSERT_FALSE(hasNaNOrInf(rocm_output.data(), out_size));
    ASSERT_FALSE(hasNaNOrInf(cpu_output.data(), out_size));

    double cosine = cosineSimilarity(rocm_output.data(), cpu_output.data(), out_size);
    double l2_error = relativeL2Error(rocm_output.data(), cpu_output.data(), out_size);
    double max_error = maxAbsError(rocm_output.data(), cpu_output.data(), out_size);

    printComparisonStats("FlashDecode FP32 Small KVLen", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.99) << "Cosine similarity too low";
    EXPECT_LE(l2_error, 0.05) << "L2 error too high";

    LOG_INFO("[FlashDecode_FP32_SmallKVLen] PASSED");
}

TEST_F(Test__ROCmFlashAttentionParity, FlashDecode_FP32_LargeKVLen_GQA)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    // Decode with larger KV cache and GQA
    constexpr int kv_len = 512;
    constexpr int n_heads = 14;   // Qwen2
    constexpr int n_kv_heads = 2; // GQA
    constexpr int head_dim = 64;
    constexpr int seq_len = 1;
    const size_t q_size = seq_len * n_heads * head_dim;
    const size_t kv_size = kv_len * n_kv_heads * head_dim;
    const size_t out_size = seq_len * n_heads * head_dim;

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);
    std::vector<float> cpu_output(out_size, 0.0f);
    std::vector<float> rocm_output(out_size, 0.0f);

    // CPU reference
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    bool cpu_success = cpu_kernel.compute_decode(
        Q_data.data(), K_data.data(), V_data.data(), cpu_output.data(),
        seq_len, kv_len, n_heads, n_kv_heads, head_dim,
        false); // Non-causal
    ASSERT_TRUE(cpu_success);

    // ROCm kernel
    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);

    // Setup workspace for FlashDecode (required for multi-block reduction)
    ASSERT_TRUE(setupWorkspace(rocm_kernel, seq_len, n_heads, head_dim));

    float *d_Q, *d_K, *d_V, *d_output;
    (void)hipMalloc(&d_Q, q_size * sizeof(float));
    (void)hipMalloc(&d_K, kv_size * sizeof(float));
    (void)hipMalloc(&d_V, kv_size * sizeof(float));
    (void)hipMalloc(&d_output, out_size * sizeof(float));

    (void)hipMemcpy(d_Q, Q_data.data(), q_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_K, K_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_V, V_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemset(d_output, 0, out_size * sizeof(float));

    bool rocm_success = rocm_kernel.compute_decode(
        d_Q, d_K, d_V, d_output,
        seq_len, kv_len, n_heads, n_kv_heads, head_dim,
        false, // Non-causal
        0);    // position_offset
    (void)hipDeviceSynchronize();

    ASSERT_TRUE(rocm_success);

    (void)hipMemcpy(rocm_output.data(), d_output, out_size * sizeof(float), hipMemcpyDeviceToHost);

    // Cleanup workspace before freeing GPU memory
    cleanupWorkspace(rocm_kernel);

    (void)hipFree(d_Q);
    (void)hipFree(d_K);
    (void)hipFree(d_V);
    (void)hipFree(d_output);

    ASSERT_FALSE(hasNaNOrInf(rocm_output.data(), out_size));
    ASSERT_FALSE(hasNaNOrInf(cpu_output.data(), out_size));

    double cosine = cosineSimilarity(rocm_output.data(), cpu_output.data(), out_size);
    double l2_error = relativeL2Error(rocm_output.data(), cpu_output.data(), out_size);
    double max_error = maxAbsError(rocm_output.data(), cpu_output.data(), out_size);

    printComparisonStats("FlashDecode FP32 Large KVLen GQA", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.99) << "Cosine similarity too low";
    EXPECT_LE(l2_error, 0.05) << "L2 error too high";

    LOG_INFO("[FlashDecode_FP32_LargeKVLen_GQA] PASSED");
}

/**
 * @brief Prove a captured HIP decode consumes a later device KV-length update.
 *
 * The graph owns a cache-capacity-sized physical split envelope. Replays cross
 * the former split-count and wavefront-count boundaries while device metadata
 * selects the active prefix. A direct same-backend decode must agree byte for
 * byte at every length, proving that mode shifts do not require recapture or
 * alter reduction order.
 */
TEST_F(Test__ROCmFlashAttentionParity, FlashDecode_FP32_GraphReplayUsesUpdatedDeviceKVLenByteExact)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    constexpr int capture_kv_len = 1;
    constexpr int max_kv_len = 16384;
    constexpr std::array<int, 24> replay_kv_lengths{
        1, 2, 3,
        7, 8, 9,
        127, 128,
        255, 256, 257,
        511, 512,
        1023, 1024, 1025,
        2047, 2048,
        4095, 4096,
        8191, 8192, 8193,
        16383};
    constexpr int n_heads = 4;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 64;
    constexpr int seq_len = 1;

    const DeviceId device = DeviceId::rocm(0);
    const size_t q_size = static_cast<size_t>(seq_len) * n_heads * head_dim;
    const size_t kv_size = static_cast<size_t>(max_kv_len) * n_kv_heads * head_dim;
    const size_t out_size = q_size;

    auto Q_data = randomFP32Scaled(q_size, 0.25f);
    auto K_data = randomFP32Scaled(kv_size, 0.25f);
    auto V_data = randomFP32Scaled(kv_size, 0.25f);

    FP32Tensor q_tensor({static_cast<size_t>(seq_len), static_cast<size_t>(n_heads * head_dim)});
    FP32Tensor k_tensor({static_cast<size_t>(max_kv_len), static_cast<size_t>(n_kv_heads * head_dim)});
    FP32Tensor v_tensor({static_cast<size_t>(max_kv_len), static_cast<size_t>(n_kv_heads * head_dim)});
    FP32Tensor captured_output({static_cast<size_t>(seq_len), static_cast<size_t>(n_heads * head_dim)});
    FP32Tensor direct_output({static_cast<size_t>(seq_len), static_cast<size_t>(n_heads * head_dim)});
    std::copy(Q_data.begin(), Q_data.end(), q_tensor.mutable_data());
    std::copy(K_data.begin(), K_data.end(), k_tensor.mutable_data());
    std::copy(V_data.begin(), V_data.end(), v_tensor.mutable_data());

    hipStream_t stream = nullptr;
    ASSERT_EQ(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), hipSuccess);

    auto &transfer = TransferEngine::instance();
    ASSERT_TRUE(transfer.uploadFull(&q_tensor, device, stream).success);
    ASSERT_TRUE(transfer.uploadFull(&k_tensor, device, stream).success);
    ASSERT_TRUE(transfer.uploadFull(&v_tensor, device, stream).success);
    ASSERT_TRUE(transfer.uploadFull(&captured_output, device, stream).success);
    ASSERT_TRUE(transfer.uploadFull(&direct_output, device, stream).success);
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);
    rocm_kernel.setGPUStream(stream);
    ASSERT_TRUE(setupWorkspace(rocm_kernel, seq_len, n_heads, head_dim, stream));

    // Warmup establishes allocations. The explicit capacity-bearing update
    // after it defines the immutable graph envelope used during capture.
    ASSERT_TRUE(rocm_kernel.compute_tensor(
        &q_tensor, &k_tensor, &v_tensor, &captured_output,
        1, seq_len, capture_kv_len, n_heads, n_kv_heads, head_dim,
        false, -1, nullptr, nullptr, &mpi_ctx_, 0));
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
    ASSERT_TRUE(rocm_kernel.prepareDynamicAttnParams(
        capture_kv_len,
        capture_kv_len - 1,
        1,
        stream,
        max_kv_len));

    hipGraph_t graph = nullptr;
    hipGraphExec_t graph_exec = nullptr;
    {
        GraphCaptureGuard guard;
        ASSERT_EQ(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal), hipSuccess);
        ASSERT_TRUE(rocm_kernel.compute_tensor(
            &q_tensor, &k_tensor, &v_tensor, &captured_output,
            1, seq_len, capture_kv_len, n_heads, n_kv_heads, head_dim,
            false, -1, nullptr, nullptr, &mpi_ctx_, 0));
        ASSERT_EQ(hipStreamEndCapture(stream, &graph), hipSuccess);
    }
    ASSERT_NE(graph, nullptr);
    ASSERT_EQ(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), hipSuccess);

    for (const int replay_kv_len : replay_kv_lengths)
    {
        ASSERT_TRUE(rocm_kernel.prepareDynamicAttnParams(
            replay_kv_len,
            replay_kv_len - 1,
            1,
            stream,
            max_kv_len));
        ASSERT_EQ(hipGraphLaunch(graph_exec, stream), hipSuccess);
        ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

        std::vector<float> captured(out_size, 0.0f);
        ASSERT_EQ(hipMemcpyAsync(captured.data(), captured_output.gpu_data_ptr(),
                                 out_size * sizeof(float), hipMemcpyDeviceToHost, stream),
                  hipSuccess);
        ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

        ASSERT_TRUE(rocm_kernel.compute_tensor(
            &q_tensor, &k_tensor, &v_tensor, &direct_output,
            1, seq_len, replay_kv_len, n_heads, n_kv_heads, head_dim,
            false, -1, nullptr, nullptr, &mpi_ctx_, 0));
        ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

        std::vector<float> direct(out_size, 0.0f);
        ASSERT_EQ(hipMemcpyAsync(direct.data(), direct_output.gpu_data_ptr(),
                                 out_size * sizeof(float), hipMemcpyDeviceToHost, stream),
                  hipSuccess);
        ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

        ASSERT_FALSE(hasNaNOrInf(captured.data(), out_size));
        ASSERT_FALSE(hasNaNOrInf(direct.data(), out_size));

        EXPECT_TRUE(expectBitwiseEqualFP32Rows(
            captured.data(),
            direct.data(),
            out_size,
            "ROCm captured replay at KV length " +
                std::to_string(replay_kv_len)));
    }

    (void)hipGraphExecDestroy(graph_exec);
    (void)hipGraphDestroy(graph);
    cleanupWorkspace(rocm_kernel);
    (void)hipStreamDestroy(stream);
}

TEST_F(Test__ROCmFlashAttentionParity, FlashDecode_NativeFP16KV_Qwen35LongKVLen)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    constexpr int seq_len = 1;
    constexpr int kv_len = 1024;
    constexpr int n_heads = 16;
    constexpr int n_kv_heads = 4;
    constexpr int head_dim = 256;
    constexpr int gqa_ratio = n_heads / n_kv_heads;
    const size_t q_size = static_cast<size_t>(seq_len) * n_heads * head_dim;
    const size_t kv_size = static_cast<size_t>(kv_len) * n_kv_heads * head_dim;
    const size_t out_size = q_size;

    // Long-context generation reads an FP16 KV cache with a single FP32 query.
    // This is the decode path used immediately after a long Qwen3.5 prefill.
    auto Q_data = randomFP32Scaled(q_size, 0.35f);
    auto K_data_fp32 = randomFP32Scaled(kv_size, 0.35f);
    auto V_data_fp32 = randomFP32Scaled(kv_size, 0.35f);
    std::vector<uint16_t> K_data_fp16(kv_size);
    std::vector<uint16_t> V_data_fp16(kv_size);
    quantizeToFP16(K_data_fp32.data(), K_data_fp16.data(), kv_size);
    quantizeToFP16(V_data_fp32.data(), V_data_fp16.data(), kv_size);

    std::vector<float> K_ref_fp32(kv_size);
    std::vector<float> V_ref_fp32(kv_size);
    dequantizeFP16(K_data_fp16.data(), K_ref_fp32.data(), kv_size);
    dequantizeFP16(V_data_fp16.data(), V_ref_fp32.data(), kv_size);

    std::vector<float> cpu_output(out_size, 0.0f);
    for (int head = 0; head < n_heads; ++head)
    {
        const int kv_head = head / gqa_ratio;
        const float *q = Q_data.data() + static_cast<size_t>(head) * head_dim;
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        std::vector<float> scores(static_cast<size_t>(kv_len));
        float max_score = -std::numeric_limits<float>::infinity();

        for (int kv_pos = 0; kv_pos < kv_len; ++kv_pos)
        {
            const float *k = K_ref_fp32.data() +
                             (static_cast<size_t>(kv_pos) * n_kv_heads + kv_head) * head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d)
            {
                dot += q[d] * k[d];
            }
            const float score = dot * scale;
            scores[static_cast<size_t>(kv_pos)] = score;
            max_score = std::max(max_score, score);
        }

        double sum_exp = 0.0;
        float *out = cpu_output.data() + static_cast<size_t>(head) * head_dim;
        for (int kv_pos = 0; kv_pos < kv_len; ++kv_pos)
        {
            const float weight = std::exp(scores[static_cast<size_t>(kv_pos)] - max_score);
            const float *v = V_ref_fp32.data() +
                             (static_cast<size_t>(kv_pos) * n_kv_heads + kv_head) * head_dim;
            sum_exp += static_cast<double>(weight);
            for (int d = 0; d < head_dim; ++d)
            {
                out[d] += weight * v[d];
            }
        }

        const float inv_sum = static_cast<float>(1.0 / std::max(sum_exp, 1e-30));
        for (int d = 0; d < head_dim; ++d)
        {
            out[d] *= inv_sum;
        }
    }

    auto q_tensor = std::make_shared<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), static_cast<size_t>(n_heads * head_dim)});
    auto k_tensor = std::make_shared<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(kv_len), static_cast<size_t>(n_kv_heads * head_dim)},
        K_data_fp16);
    auto v_tensor = std::make_shared<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(kv_len), static_cast<size_t>(n_kv_heads * head_dim)},
        V_data_fp16);
    auto output_tensor = std::make_shared<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), static_cast<size_t>(n_heads * head_dim)});
    std::copy(Q_data.begin(), Q_data.end(), q_tensor->mutable_data());

    const DeviceId gpu_device = DeviceId::rocm(0);
    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);
    hipStream_t stream = nullptr;
    ASSERT_EQ(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), hipSuccess);
    rocm_kernel.setGPUStream(stream);
    ASSERT_TRUE(setupWorkspace(rocm_kernel, seq_len, n_heads, head_dim, stream));

    ASSERT_TRUE(with_gpu_coherence(
        gpu_device,
        {q_tensor.get(), k_tensor.get(), v_tensor.get()},
        {output_tensor.get()},
        static_cast<void *>(stream),
        [&]
        {
            return rocm_kernel.compute_tensor(
                q_tensor.get(), k_tensor.get(), v_tensor.get(), output_tensor.get(),
                1, seq_len, kv_len, n_heads, n_kv_heads, head_dim,
                false, -1, nullptr, nullptr, &mpi_ctx_, 0);
        }));
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

    const float *rocm_output = output_tensor->data();
    ASSERT_NE(rocm_output, nullptr);
    ASSERT_FALSE(hasNaNOrInf(rocm_output, out_size));

    const double cosine = cosineSimilarity(rocm_output, cpu_output.data(), out_size);
    const double l2_error = relativeL2Error(rocm_output, cpu_output.data(), out_size);
    const double max_error = maxAbsError(rocm_output, cpu_output.data(), out_size);

    printComparisonStats("FlashDecode native FP16 KV Qwen3.5 long KVLen", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.998);
    EXPECT_LE(l2_error, 0.02);
    EXPECT_LE(max_error, 0.03);

    cleanupWorkspace(rocm_kernel);
    ASSERT_EQ(hipStreamDestroy(stream), hipSuccess);
}

TEST_F(Test__ROCmFlashAttentionParity, FlashDecode_NativeFP16KV_Qwen35TwoKVHeads_512Decode)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    constexpr int seq_len = 1;
    constexpr int kv_len = 513; // 512-token prefill plus the current decode token
    constexpr int n_heads = 16;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 256;
    constexpr int gqa_ratio = n_heads / n_kv_heads;
    const size_t q_size = static_cast<size_t>(seq_len) * n_heads * head_dim;
    const size_t kv_size = static_cast<size_t>(kv_len) * n_kv_heads * head_dim;
    const size_t out_size = q_size;

    // Use a wider score distribution than the smoke test above.  The long-model
    // failure appears only once the head_dim=256 split-decode path sees the
    // exact Qwen3.5 GQA shape and non-trivial score dynamic range.
    auto Q_data = randomFP32Scaled(q_size, 1.0f);
    auto K_data_fp32 = randomFP32Scaled(kv_size, 1.0f);
    auto V_data_fp32 = randomFP32Scaled(kv_size, 0.5f);
    std::vector<uint16_t> K_data_fp16(kv_size);
    std::vector<uint16_t> V_data_fp16(kv_size);
    quantizeToFP16(K_data_fp32.data(), K_data_fp16.data(), kv_size);
    quantizeToFP16(V_data_fp32.data(), V_data_fp16.data(), kv_size);

    std::vector<float> K_ref_fp32(kv_size);
    std::vector<float> V_ref_fp32(kv_size);
    dequantizeFP16(K_data_fp16.data(), K_ref_fp32.data(), kv_size);
    dequantizeFP16(V_data_fp16.data(), V_ref_fp32.data(), kv_size);

    std::vector<float> cpu_output(out_size, 0.0f);
    for (int head = 0; head < n_heads; ++head)
    {
        const int kv_head = head / gqa_ratio;
        const float *q = Q_data.data() + static_cast<size_t>(head) * head_dim;
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        std::vector<float> scores(static_cast<size_t>(kv_len));
        float max_score = -std::numeric_limits<float>::infinity();

        for (int kv_pos = 0; kv_pos < kv_len; ++kv_pos)
        {
            const float *k = K_ref_fp32.data() +
                             (static_cast<size_t>(kv_pos) * n_kv_heads + kv_head) * head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d)
            {
                dot += q[d] * k[d];
            }
            const float score = dot * scale;
            scores[static_cast<size_t>(kv_pos)] = score;
            max_score = std::max(max_score, score);
        }

        double sum_exp = 0.0;
        float *out = cpu_output.data() + static_cast<size_t>(head) * head_dim;
        for (int kv_pos = 0; kv_pos < kv_len; ++kv_pos)
        {
            const float weight = std::exp(scores[static_cast<size_t>(kv_pos)] - max_score);
            const float *v = V_ref_fp32.data() +
                             (static_cast<size_t>(kv_pos) * n_kv_heads + kv_head) * head_dim;
            sum_exp += static_cast<double>(weight);
            for (int d = 0; d < head_dim; ++d)
            {
                out[d] += weight * v[d];
            }
        }

        const float inv_sum = static_cast<float>(1.0 / std::max(sum_exp, 1e-30));
        for (int d = 0; d < head_dim; ++d)
        {
            out[d] *= inv_sum;
        }
    }

    auto q_tensor = std::make_shared<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), static_cast<size_t>(n_heads * head_dim)});
    auto k_tensor = std::make_shared<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(kv_len), static_cast<size_t>(n_kv_heads * head_dim)},
        K_data_fp16);
    auto v_tensor = std::make_shared<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(kv_len), static_cast<size_t>(n_kv_heads * head_dim)},
        V_data_fp16);
    auto output_tensor = std::make_shared<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), static_cast<size_t>(n_heads * head_dim)});
    std::copy(Q_data.begin(), Q_data.end(), q_tensor->mutable_data());

    const DeviceId gpu_device = DeviceId::rocm(0);
    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);
    hipStream_t stream = nullptr;
    ASSERT_EQ(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), hipSuccess);
    rocm_kernel.setGPUStream(stream);
    ASSERT_TRUE(setupWorkspace(rocm_kernel, seq_len, n_heads, head_dim, stream));

    ASSERT_TRUE(with_gpu_coherence(
        gpu_device,
        {q_tensor.get(), k_tensor.get(), v_tensor.get()},
        {output_tensor.get()},
        static_cast<void *>(stream),
        [&]
        {
            return rocm_kernel.compute_tensor(
                q_tensor.get(), k_tensor.get(), v_tensor.get(), output_tensor.get(),
                1, seq_len, kv_len, n_heads, n_kv_heads, head_dim,
                false, -1, nullptr, nullptr, &mpi_ctx_, 0);
        }));
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

    const float *rocm_output = output_tensor->data();
    ASSERT_NE(rocm_output, nullptr);
    ASSERT_FALSE(hasNaNOrInf(rocm_output, out_size));

    const double cosine = cosineSimilarity(rocm_output, cpu_output.data(), out_size);
    const double l2_error = relativeL2Error(rocm_output, cpu_output.data(), out_size);
    const double max_error = maxAbsError(rocm_output, cpu_output.data(), out_size);

    printComparisonStats("FlashDecode native FP16 KV Qwen3.5 2KV 512-decode", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.998);
    EXPECT_LE(l2_error, 0.02);
    EXPECT_LE(max_error, 0.03);

    cleanupWorkspace(rocm_kernel);
    ASSERT_EQ(hipStreamDestroy(stream), hipSuccess);
}

TEST_F(Test__ROCmFlashAttentionParity, FlashDecode_NativeFP16KV_MultiRowContinuationMatchesSerialRows)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    /*
     * Regression for Qwen3.6 MTP fixed-depth-3 verification: the verifier runs
     * a short continuation (M=4) against an existing KV history.  Each row must
     * behave like a serial decode row at absolute position history + row; it
     * must not derive that position from a row-local truncated KV length.
     */
    constexpr int seq_len = 4;
    constexpr int history = 17;
    constexpr int kv_len = history + seq_len;
    constexpr int n_heads = 4;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 64;
    constexpr int gqa_ratio = n_heads / n_kv_heads;
    const size_t q_size = static_cast<size_t>(seq_len) * n_heads * head_dim;
    const size_t kv_size = static_cast<size_t>(kv_len) * n_kv_heads * head_dim;
    const size_t out_size = q_size;

    auto Q_data = randomFP32Scaled(q_size, 0.25f);
    auto K_data_fp32 = randomFP32Scaled(kv_size, 0.25f);
    auto V_data_fp32 = randomFP32Scaled(kv_size, 0.25f);
    std::vector<uint16_t> K_data_fp16(kv_size);
    std::vector<uint16_t> V_data_fp16(kv_size);
    quantizeToFP16(K_data_fp32.data(), K_data_fp16.data(), kv_size);
    quantizeToFP16(V_data_fp32.data(), V_data_fp16.data(), kv_size);

    std::vector<float> K_ref_fp32(kv_size);
    std::vector<float> V_ref_fp32(kv_size);
    dequantizeFP16(K_data_fp16.data(), K_ref_fp32.data(), kv_size);
    dequantizeFP16(V_data_fp16.data(), V_ref_fp32.data(), kv_size);

    std::vector<float> cpu_output(out_size, 0.0f);
    for (int row = 0; row < seq_len; ++row)
    {
        const int q_abs = history + row;
        for (int head = 0; head < n_heads; ++head)
        {
            const int kv_head = head / gqa_ratio;
            const float *q = Q_data.data() +
                             (static_cast<size_t>(row) * n_heads + head) * head_dim;
            std::vector<float> scores(static_cast<size_t>(q_abs + 1));
            float max_score = -std::numeric_limits<float>::infinity();
            const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

            for (int kv_pos = 0; kv_pos <= q_abs; ++kv_pos)
            {
                const float *k = K_ref_fp32.data() +
                                 (static_cast<size_t>(kv_pos) * n_kv_heads + kv_head) * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d)
                    dot += q[d] * k[d];
                const float score = dot * scale;
                scores[static_cast<size_t>(kv_pos)] = score;
                max_score = std::max(max_score, score);
            }

            double sum_exp = 0.0;
            float *out = cpu_output.data() +
                         (static_cast<size_t>(row) * n_heads + head) * head_dim;
            for (int kv_pos = 0; kv_pos <= q_abs; ++kv_pos)
            {
                const float weight =
                    std::exp(scores[static_cast<size_t>(kv_pos)] - max_score);
                const float *v = V_ref_fp32.data() +
                                 (static_cast<size_t>(kv_pos) * n_kv_heads + kv_head) * head_dim;
                sum_exp += static_cast<double>(weight);
                for (int d = 0; d < head_dim; ++d)
                    out[d] += weight * v[d];
            }

            const float inv_sum = static_cast<float>(1.0 / std::max(sum_exp, 1e-30));
            for (int d = 0; d < head_dim; ++d)
                out[d] *= inv_sum;
        }
    }

    auto q_tensor = std::make_shared<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), static_cast<size_t>(n_heads * head_dim)});
    auto k_tensor = std::make_shared<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(kv_len), static_cast<size_t>(n_kv_heads * head_dim)},
        K_data_fp16);
    auto v_tensor = std::make_shared<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(kv_len), static_cast<size_t>(n_kv_heads * head_dim)},
        V_data_fp16);
    auto output_tensor = std::make_shared<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), static_cast<size_t>(n_heads * head_dim)});
    std::copy(Q_data.begin(), Q_data.end(), q_tensor->mutable_data());

    const DeviceId gpu_device = DeviceId::rocm(0);
    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);
    hipStream_t stream = nullptr;
    ASSERT_EQ(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), hipSuccess);
    rocm_kernel.setGPUStream(stream);
    ASSERT_TRUE(setupWorkspace(rocm_kernel, seq_len, n_heads, head_dim, stream));

    ASSERT_TRUE(with_gpu_coherence(
        gpu_device,
        {q_tensor.get(), k_tensor.get(), v_tensor.get()},
        {output_tensor.get()},
        static_cast<void *>(stream),
        [&]
        {
            return rocm_kernel.compute_tensor(
                q_tensor.get(), k_tensor.get(), v_tensor.get(), output_tensor.get(),
                1, seq_len, kv_len, n_heads, n_kv_heads, head_dim,
                true, -1, nullptr, nullptr, &mpi_ctx_, 0);
        }));
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

    const float *rocm_output = output_tensor->data();
    ASSERT_NE(rocm_output, nullptr);
    ASSERT_FALSE(hasNaNOrInf(rocm_output, out_size));

    const double cosine = cosineSimilarity(rocm_output, cpu_output.data(), out_size);
    const double l2_error = relativeL2Error(rocm_output, cpu_output.data(), out_size);
    const double max_error = maxAbsError(rocm_output, cpu_output.data(), out_size);

    printComparisonStats("FlashDecode native FP16 KV multi-row continuation",
                         cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.999);
    EXPECT_LE(l2_error, 0.02);
    EXPECT_LE(max_error, 0.05);

    cleanupWorkspace(rocm_kernel);
    ASSERT_EQ(hipStreamDestroy(stream), hipSuccess);
}

void runQwen36DeviceDerivedRowsMatchSerialDecode(
    MPIContext &mpi_ctx,
    int seq_len)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    /*
     * Mirror the CUDA Qwen3.6 verifier regression for every production MTP
     * verifier depth.  The all-position verifier derives per-row attention
     * params from the device-side KV count after the append stage, then each
     * row must equal a serial one-token decode at its row-local KV length.
     */
    constexpr int kv_len = 599;
    constexpr int n_heads = 16;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 256;
    const size_t q_cols = static_cast<size_t>(n_heads) * head_dim;
    const size_t kv_cols = static_cast<size_t>(n_kv_heads) * head_dim;
    const size_t q_size = static_cast<size_t>(seq_len) * q_cols;
    const size_t kv_size = static_cast<size_t>(kv_len) * kv_cols;

    std::mt19937 rng(static_cast<unsigned>(42 + seq_len));
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    auto random_scaled = [&](size_t count) {
        std::vector<float> data(count);
        for (float &value : data)
            value = dist(rng) * 0.25f;
        return data;
    };

    auto Q_data = random_scaled(q_size);
    auto K_data_fp32 = random_scaled(kv_size);
    auto V_data_fp32 = random_scaled(kv_size);
    std::vector<uint16_t> K_data_fp16(kv_size);
    std::vector<uint16_t> V_data_fp16(kv_size);
    quantizeToFP16(K_data_fp32.data(), K_data_fp16.data(), kv_size);
    quantizeToFP16(V_data_fp32.data(), V_data_fp16.data(), kv_size);

    auto q_grouped_tensor = std::make_shared<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), q_cols});
    auto k_tensor = std::make_shared<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(kv_len), kv_cols},
        K_data_fp16);
    auto v_tensor = std::make_shared<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(kv_len), kv_cols},
        V_data_fp16);
    auto out_grouped_tensor = std::make_shared<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), q_cols});
    std::copy(Q_data.begin(), Q_data.end(), q_grouped_tensor->mutable_data());

    const DeviceId gpu_device = DeviceId::rocm(0);
    hipStream_t stream = nullptr;
    ASSERT_EQ(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), hipSuccess);

    auto &transfer = TransferEngine::instance();
    ASSERT_TRUE(transfer.uploadFull(q_grouped_tensor.get(), gpu_device, stream).success);
    ASSERT_TRUE(transfer.uploadFull(k_tensor.get(), gpu_device, stream).success);
    ASSERT_TRUE(transfer.uploadFull(v_tensor.get(), gpu_device, stream).success);
    ASSERT_TRUE(transfer.uploadFull(out_grouped_tensor.get(), gpu_device, stream).success);

    int *d_cached_tokens = nullptr;
    ASSERT_EQ(hipMalloc(&d_cached_tokens, sizeof(int)), hipSuccess);
    ASSERT_EQ(hipMemcpyAsync(d_cached_tokens, &kv_len, sizeof(int),
                             hipMemcpyHostToDevice, stream),
              hipSuccess);

    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);
    rocm_kernel.setGPUStream(stream);
    auto reqs = rocm_kernel.getWorkspaceRequirements(seq_len, n_heads, head_dim);
    DeviceWorkspaceManager workspace(
        gpu_device,
        std::max(reqs.total_bytes_with_alignment() + 1024 * 1024,
                 static_cast<size_t>(16 * 1024 * 1024)));
    ASSERT_TRUE(workspace.allocate(reqs));
    rocm_kernel.bindWorkspace(&workspace);
    ASSERT_TRUE(rocm_kernel.prepareDynamicAttnParamsFromDeviceSequenceState(
        d_cached_tokens, seq_len, seq_len, stream, kv_len));
    ASSERT_TRUE(rocm_kernel.compute_tensor(
        q_grouped_tensor.get(), k_tensor.get(), v_tensor.get(), out_grouped_tensor.get(),
        1, seq_len, kv_len, n_heads, n_kv_heads, head_dim,
        true, -1, nullptr, nullptr, &mpi_ctx, 0,
        0, n_heads, n_kv_heads, n_heads / n_kv_heads));
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

    std::vector<float> grouped_output(q_size, 0.0f);
    ASSERT_EQ(hipMemcpyAsync(grouped_output.data(), out_grouped_tensor->gpu_data_ptr(),
                             q_size * sizeof(float), hipMemcpyDeviceToHost, stream),
              hipSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

    for (int row = 0; row < seq_len; ++row)
    {
        auto q_m1_tensor = std::make_shared<FP32Tensor>(
            std::vector<size_t>{size_t{1}, q_cols});
        auto out_m1_tensor = std::make_shared<FP32Tensor>(
            std::vector<size_t>{size_t{1}, q_cols});
        std::memcpy(q_m1_tensor->mutable_data(),
                    Q_data.data() + static_cast<size_t>(row) * q_cols,
                    q_cols * sizeof(float));

        ASSERT_TRUE(transfer.uploadFull(q_m1_tensor.get(), gpu_device, stream).success);
        ASSERT_TRUE(transfer.uploadFull(out_m1_tensor.get(), gpu_device, stream).success);

        const int row_kv_len = std::max(1, kv_len - (seq_len - 1 - row));
        ASSERT_TRUE(rocm_kernel.prepareDynamicAttnParams(
            row_kv_len, row_kv_len - 1, 1, stream));
        ASSERT_TRUE(rocm_kernel.compute_tensor(
            q_m1_tensor.get(), k_tensor.get(), v_tensor.get(), out_m1_tensor.get(),
            1, 1, row_kv_len,
            n_heads, n_kv_heads, head_dim,
            true, -1, nullptr, nullptr, &mpi_ctx, 0,
            0, n_heads, n_kv_heads, n_heads / n_kv_heads))
            << "single-row ROCm decode attention failed for row " << row;
        ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

        std::vector<float> m1_output(q_cols, 0.0f);
        ASSERT_EQ(hipMemcpyAsync(m1_output.data(), out_m1_tensor->gpu_data_ptr(),
                                 q_cols * sizeof(float), hipMemcpyDeviceToHost, stream),
                  hipSuccess);
        ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

        const float *grouped_row = grouped_output.data() + static_cast<size_t>(row) * q_cols;
        const double cosine = cosineSimilarity(grouped_row, m1_output.data(), q_cols);
        const double l2_error = relativeL2Error(grouped_row, m1_output.data(), q_cols);
        const double max_error = maxAbsError(grouped_row, m1_output.data(), q_cols);
        const std::string label =
            "FlashDecode native FP16 KV Qwen3.6 M" + std::to_string(seq_len) +
            " device-derived vs M1";
        std::cout << "  " << label << ": "
                  << "cosine=" << std::fixed << std::setprecision(6) << cosine
                  << ", L2_error=" << std::scientific << std::setprecision(3) << l2_error
                  << ", max_error=" << max_error
                  << ", count=" << q_cols
                  << std::endl;
        EXPECT_TRUE(expectBitwiseEqualFP32Rows(grouped_row, m1_output.data(), q_cols,
                                               label + " row " + std::to_string(row)));
    }

    rocm_kernel.unbindWorkspace();
    (void)hipFree(d_cached_tokens);
    ASSERT_EQ(hipStreamDestroy(stream), hipSuccess);
}

TEST_F(Test__ROCmFlashAttentionParity, FlashDecode_NativeFP16KV_Qwen36M2DeviceDerivedRowsMatchSerialDecode)
{
    runQwen36DeviceDerivedRowsMatchSerialDecode(mpi_ctx_, 2);
}

TEST_F(Test__ROCmFlashAttentionParity, FlashDecode_NativeFP16KV_Qwen36M3DeviceDerivedRowsMatchSerialDecode)
{
    runQwen36DeviceDerivedRowsMatchSerialDecode(mpi_ctx_, 3);
}

TEST_F(Test__ROCmFlashAttentionParity, FlashDecode_NativeFP16KV_Qwen36M4DeviceDerivedRowsMatchSerialDecode)
{
    runQwen36DeviceDerivedRowsMatchSerialDecode(mpi_ctx_, 4);
}

void Test__ROCmFlashAttentionParity::runAttentionStageFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
    MPIContext &mpi_ctx,
    int seq_len)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    /*
     * Keep the production verifier boundary under test: the stage consumes
     * K/V from the ring cache, asks the cache for the RoPE-on-read FP16 shadow,
     * and derives one dynamic attention param row per verifier row from the
     * cache's device-side token count.  The result must equal serial one-row
     * decode at each row-local KV length.
     */
    constexpr int kv_len = 599;
    constexpr int n_heads = 16;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 256;
    constexpr float rope_theta = 10000000.0f;
    constexpr float partial_rotary_factor = 0.25f;
    const size_t q_cols = static_cast<size_t>(n_heads) * head_dim;
    const size_t kv_cols = static_cast<size_t>(n_kv_heads) * head_dim;
    const size_t q_size = static_cast<size_t>(seq_len) * q_cols;
    const size_t kv_size = static_cast<size_t>(kv_len) * kv_cols;

    auto Q_data = randomFP32Scaled(q_size, 0.25f);
    auto K_data_fp32 = randomFP32Scaled(kv_size, 0.25f);
    auto V_data_fp32 = randomFP32Scaled(kv_size, 0.25f);
    std::vector<uint16_t> K_data_fp16(kv_size);
    std::vector<uint16_t> V_data_fp16(kv_size);
    quantizeToFP16(K_data_fp32.data(), K_data_fp16.data(), kv_size);
    quantizeToFP16(V_data_fp32.data(), V_data_fp16.data(), kv_size);

    const DeviceId device = DeviceId::rocm(0);
    auto q_grouped_tensor = std::make_shared<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), q_cols});
    auto k_tensor = std::make_shared<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(kv_len), kv_cols},
        K_data_fp16);
    auto v_tensor = std::make_shared<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(kv_len), kv_cols},
        V_data_fp16);
    auto out_grouped_tensor = std::make_shared<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), q_cols});
    std::copy(Q_data.begin(), Q_data.end(), q_grouped_tensor->mutable_data());

    hipStream_t stream = nullptr;
    ASSERT_EQ(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), hipSuccess);

    auto &transfer = TransferEngine::instance();
    ASSERT_TRUE(transfer.uploadFull(q_grouped_tensor.get(), device, stream).success);
    ASSERT_TRUE(transfer.uploadFull(k_tensor.get(), device, stream).success);
    ASSERT_TRUE(transfer.uploadFull(v_tensor.get(), device, stream).success);
    ASSERT_TRUE(transfer.uploadFull(out_grouped_tensor.get(), device, stream).success);

    llaminar::v2::kernels::KVCacheConfig config;
    config.precision = ActivationPrecision::FP16;
    config.device = device;
    config.num_layers = 1;
    config.batch_size = 1;
    config.max_seq_len = kv_len + 8;
    config.n_kv_heads = n_kv_heads;
    config.head_dim = head_dim;
    auto kv_cache = llaminar::v2::kernels::KernelFactory::createKVCache(config);
    ASSERT_NE(kv_cache, nullptr);
    std::unique_ptr<DeviceWorkspaceManager> kv_workspace;
    if (auto *cache_workspace_consumer =
            dynamic_cast<IWorkspaceConsumer *>(kv_cache.get()))
    {
        /*
         * Production graph construction binds the cache workspace before any
         * forward or graph capture. The bind publishes immutable per-request
         * K/V pointer tables and reserves the fixed-stride FP16 conversion
         * output consumed by the device-owned grouped attention read. Keeping
         * this explicit prevents the regression from passing through a hidden
         * allocation or a legacy scalar cache shadow.
         */
        const WorkspaceRequirements kv_reqs =
            cache_workspace_consumer->getWorkspaceRequirements(
                kv_len,
                /*n=*/1,
                head_dim);
        kv_workspace = std::make_unique<DeviceWorkspaceManager>(
            device, kv_reqs.total_bytes_with_alignment() + 4096);
        ASSERT_TRUE(kv_workspace->allocate(kv_reqs));
        cache_workspace_consumer->bindWorkspace(kv_workspace.get());
    }
    ASSERT_TRUE(kv_cache->appendWithStream(0, 0, k_tensor.get(), v_tensor.get(), kv_len, stream));
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
    ASSERT_EQ(kv_cache->get_cached_tokens(0, 0), kv_len);
    ASSERT_NE(kv_cache->deviceCachedTokenCountPtr(0, 0), nullptr);

    AttentionComputeStage::Params params;
    params.device_id = device;
    params.Q = q_grouped_tensor.get();
    params.K = k_tensor.get();
    params.V = v_tensor.get();
    params.output = out_grouped_tensor.get();
    params.batch_size = 1;
    params.seq_len = seq_len;
    params.kv_len = kv_len;
    params.n_heads = n_heads;
    params.n_kv_heads = n_kv_heads;
    params.head_dim = head_dim;
    params.causal = true;
    params.auto_detect_mode = true;
    params.kv_cache = kv_cache.get();
    params.layer_idx = 0;
    params.execution_policy.key_cache = {
        .encoding = attention::AttentionKeyCacheEncoding::
            PreRotaryDeviceTransform,
        .rope_theta = rope_theta,
        .partial_rotary_factor = partial_rotary_factor,
    };
    params.mpi_ctx = &mpi_ctx;

    AttentionComputeStage stage(params);
    stage.setGPUStream(stream);
    const WorkspaceRequirements stage_reqs =
        stage.getWorkspaceRequirements(
            /*m=*/seq_len,
            /*n=*/n_heads,
            /*k=*/head_dim);
    DeviceWorkspaceManager stage_workspace(
        device, stage_reqs.total_bytes_with_alignment() + 4096);
    ASSERT_TRUE(stage_workspace.allocate(stage_reqs));
    stage.bindWorkspace(&stage_workspace);

    /*
     * The grouped verifier rows represent the final `seq_len` positions in the
     * already-populated cache. Publish the same pre/post append horizon that the
     * production KV-append stage supplies; the attention stage then derives
     * per-row lengths from canonical device cache state without reading a host
     * mirror.
     */
    stage.updateDynamicParams(
        /*pre_append_cached_tokens=*/kv_len - seq_len,
        /*logical_seq_len=*/seq_len);

    ASSERT_TRUE(stage.execute(nullptr));
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

    std::vector<float> grouped_output(q_size, 0.0f);
    ASSERT_EQ(hipMemcpyAsync(grouped_output.data(), out_grouped_tensor->gpu_data_ptr(),
                             q_size * sizeof(float), hipMemcpyDeviceToHost, stream),
              hipSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

    IKVCache::KVReadParams read_params;
    read_params.rope_theta = rope_theta;
    read_params.position_start = 0;
    read_params.n_kv_heads = n_kv_heads;
    read_params.head_dim = head_dim;
    read_params.rope_dim = static_cast<int>(partial_rotary_factor * head_dim);
    read_params.gpu_stream = stream;
    ITensor *cache_k = nullptr;
    ITensor *cache_v = nullptr;
    int cache_kv_len = 0;
    ASSERT_TRUE(kv_cache->get_kv_converted(
        0, 0, ActivationPrecision::FP16, &cache_k, &cache_v, &cache_kv_len, &read_params));
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
    ASSERT_EQ(cache_kv_len, kv_len);
    ASSERT_NE(cache_k, nullptr);
    ASSERT_NE(cache_v, nullptr);

    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> serial_kernel(0);
    serial_kernel.setGPUStream(stream);
    ASSERT_TRUE(setupWorkspace(serial_kernel, 1, n_heads, head_dim, stream));

    for (int row = 0; row < seq_len; ++row)
    {
        auto q_m1_tensor = std::make_shared<FP32Tensor>(
            std::vector<size_t>{size_t{1}, q_cols});
        auto out_m1_tensor = std::make_shared<FP32Tensor>(
            std::vector<size_t>{size_t{1}, q_cols});
        std::memcpy(q_m1_tensor->mutable_data(),
                    Q_data.data() + static_cast<size_t>(row) * q_cols,
                    q_cols * sizeof(float));

        ASSERT_TRUE(transfer.uploadFull(q_m1_tensor.get(), device, stream).success);
        ASSERT_TRUE(transfer.uploadFull(out_m1_tensor.get(), device, stream).success);

        const int row_kv_len = std::max(1, kv_len - (seq_len - 1 - row));
        ASSERT_TRUE(serial_kernel.prepareDynamicAttnParams(row_kv_len, row_kv_len - 1, 1, stream));
        ASSERT_TRUE(serial_kernel.compute_tensor(
            q_m1_tensor.get(), cache_k, cache_v, out_m1_tensor.get(),
            1, 1, row_kv_len,
            n_heads, n_kv_heads, head_dim,
            true, -1, nullptr, nullptr, &mpi_ctx, 0,
            0, n_heads, n_kv_heads, n_heads / n_kv_heads));
        ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

        std::vector<float> m1_output(q_cols, 0.0f);
        ASSERT_EQ(hipMemcpyAsync(m1_output.data(), out_m1_tensor->gpu_data_ptr(),
                                 q_cols * sizeof(float), hipMemcpyDeviceToHost, stream),
                  hipSuccess);
        ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

        const float *grouped_row = grouped_output.data() + static_cast<size_t>(row) * q_cols;
        const std::string label = "AttentionStage FP16 cache Qwen3.6 M" +
                                  std::to_string(seq_len) +
                                  " RoPE-on-read vs M1";
        EXPECT_TRUE(expectBitwiseEqualFP32Rows(grouped_row, m1_output.data(), q_cols,
                                               label + " row " + std::to_string(row)));
    }

    cleanupWorkspace(serial_kernel);
    ASSERT_EQ(hipStreamDestroy(stream), hipSuccess);
}

TEST_F(Test__ROCmFlashAttentionParity, AttentionStage_FP16Cache_Qwen36M2RoPEOnReadRowsMatchSerialDecode)
{
    runAttentionStageFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(mpi_ctx_, 2);
}

TEST_F(Test__ROCmFlashAttentionParity, AttentionStage_FP16Cache_Qwen36M3RoPEOnReadRowsMatchSerialDecode)
{
    runAttentionStageFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(mpi_ctx_, 3);
}

TEST_F(Test__ROCmFlashAttentionParity, AttentionStage_FP16Cache_Qwen36M4RoPEOnReadRowsMatchSerialDecode)
{
    runAttentionStageFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(mpi_ctx_, 4);
}

/**
 * @brief Compare captured grouped attention with the normal parallel scalar path.
 * @param mpi_ctx Participant context shared with the production attention stage.
 * @param seq_len Logical verifier rows, including the ordinary one-row boundary.
 * @param requested_history_len Prefix length; a non-positive value selects the legacy 599-row total.
 * @param n_heads Participant-local query-head count.
 * @param n_kv_heads Participant-local K/V-head count.
 * @param head_dim Scalar channels per head.
 * @param label Optional diagnostic prefix for the first unequal row.
 * @param cache_precision Native cache encoding; projection inputs follow its publisher contract.
 * @param head_start Global query-head offset for this LocalTP participant.
 * @param gqa_n_rep Global GQA replication ratio, or zero for the local ratio.
 * @param engine Producer embedded in a fresh worker-owned graph recording.
 *
 * Captured and serial caches derive their quantization anchor from the same
 * history and append the same real rows. The scoped capture proves exact event
 * publication, and native graph inventory proves KV-split parallelism without
 * relying on performance counters or a timing gate.
 */
void Test__ROCmFlashAttentionParity::runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
    MPIContext &mpi_ctx,
    int seq_len,
    int requested_history_len,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    const char *label,
    ActivationPrecision cache_precision,
    int head_start,
    int gqa_n_rep,
    rocm::VerifierAttentionEngine engine)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    /*
     * Regression for vLLM-style all-position verifier capture: the graph
     * records KV append for the current verifier rows and then consumes the
     * same cache through AttentionComputeStage.  Warming the RoPE-on-read
     * shadow at the history length exercises the incremental cache-shadow path
     * that real decode graphs use before adding the verifier rows.
     */
    const int history_len = requested_history_len > 0 ? requested_history_len : 599 - seq_len;
    const int kv_len = history_len + seq_len;
    const int effective_gqa_n_rep = gqa_n_rep > 0 ? gqa_n_rep : n_heads / n_kv_heads;
    constexpr float rope_theta = 10000000.0f;
    constexpr float partial_rotary_factor = 0.25f;
    const size_t q_cols = static_cast<size_t>(n_heads) * head_dim;
    const size_t kv_cols = static_cast<size_t>(n_kv_heads) * head_dim;
    const size_t q_size = static_cast<size_t>(seq_len) * q_cols;
    const size_t kv_size = static_cast<size_t>(kv_len) * kv_cols;
    const size_t history_size = static_cast<size_t>(history_len) * kv_cols;

    auto Q_data = randomFP32Scaled(q_size, 0.25f);
    auto K_data_fp32 = randomFP32Scaled(kv_size, 0.25f);
    auto V_data_fp32 = randomFP32Scaled(kv_size, 0.25f);
    std::vector<uint16_t> K_data_fp16(kv_size);
    std::vector<uint16_t> V_data_fp16(kv_size);
    quantizeToFP16(K_data_fp32.data(), K_data_fp16.data(), kv_size);
    quantizeToFP16(V_data_fp32.data(), V_data_fp16.data(), kv_size);

    const DeviceId device = DeviceId::rocm(0);
    const bool turboquant_cache =
        cache_precision == ActivationPrecision::TQ4 ||
        cache_precision == ActivationPrecision::TQ8;
    auto make_kv_source =
        [&](const std::vector<float> &fp32_source,
            const std::vector<uint16_t> &fp16_source,
            size_t offset,
            size_t count,
            const std::vector<size_t> &shape) -> std::shared_ptr<TensorBase>
    {
        // Canonical quantized cache publishers consume FP32 projection rows;
        // Q8_1 uses that same publisher, not an FP16 staging tensor.
        if (turboquant_cache || cache_precision == ActivationPrecision::Q8_1 ||
            cache_precision == ActivationPrecision::FP32)
        {
            auto tensor = std::make_shared<FP32Tensor>(shape);
            std::copy(
                fp32_source.begin() + static_cast<std::ptrdiff_t>(offset),
                fp32_source.begin() + static_cast<std::ptrdiff_t>(offset + count),
                tensor->mutable_data());
            return tensor;
        }

        if (cache_precision == ActivationPrecision::BF16)
        {
            auto tensor = std::make_shared<BF16Tensor>(shape);
            tensor->from_fp32(fp32_source.data() + offset, count);
            return tensor;
        }

        return std::make_shared<FP16Tensor>(
            shape,
            std::vector<uint16_t>(
                fp16_source.begin() + static_cast<std::ptrdiff_t>(offset),
                fp16_source.begin() + static_cast<std::ptrdiff_t>(offset + count)));
    };

    auto q_grouped_tensor = std::make_shared<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), q_cols});
    auto history_k_tensor = make_kv_source(
        K_data_fp32, K_data_fp16, 0, history_size,
        std::vector<size_t>{static_cast<size_t>(history_len), kv_cols});
    auto history_v_tensor = make_kv_source(
        V_data_fp32, V_data_fp16, 0, history_size,
        std::vector<size_t>{static_cast<size_t>(history_len), kv_cols});
    auto current_k_tensor = make_kv_source(
        K_data_fp32, K_data_fp16, history_size,
        static_cast<size_t>(seq_len) * kv_cols,
        std::vector<size_t>{static_cast<size_t>(seq_len), kv_cols});
    auto current_v_tensor = make_kv_source(
        V_data_fp32, V_data_fp16, history_size,
        static_cast<size_t>(seq_len) * kv_cols,
        std::vector<size_t>{static_cast<size_t>(seq_len), kv_cols});
    auto out_grouped_tensor = std::make_shared<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), q_cols});
    std::copy(Q_data.begin(), Q_data.end(), q_grouped_tensor->mutable_data());

    hipStream_t stream = nullptr;
    ASSERT_EQ(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), hipSuccess);

    auto &transfer = TransferEngine::instance();
    ASSERT_TRUE(transfer.uploadFull(q_grouped_tensor.get(), device, stream).success);
    ASSERT_TRUE(transfer.uploadFull(history_k_tensor.get(), device, stream).success);
    ASSERT_TRUE(transfer.uploadFull(history_v_tensor.get(), device, stream).success);
    ASSERT_TRUE(transfer.uploadFull(current_k_tensor.get(), device, stream).success);
    ASSERT_TRUE(transfer.uploadFull(current_v_tensor.get(), device, stream).success);
    ASSERT_TRUE(transfer.uploadFull(out_grouped_tensor.get(), device, stream).success);

    llaminar::v2::kernels::KVCacheConfig config;
    config.precision = cache_precision;
    config.device = device;
    config.num_layers = 1;
    config.batch_size = 1;
    config.max_seq_len = kv_len + 8;
    config.n_kv_heads = n_kv_heads;
    config.head_dim = head_dim;
    std::unique_ptr<TurboQuantContext> turboquant_context;
    if (turboquant_cache)
    {
        turboquant_context =
            std::make_unique<TurboQuantContext>(head_dim, 42, 42);
        config.turboquant_ctx = turboquant_context.get();
    }
    auto kv_cache = llaminar::v2::kernels::KernelFactory::createKVCache(config);
    ASSERT_NE(kv_cache, nullptr);
    std::unique_ptr<DeviceWorkspaceManager> kv_workspace;
    if (auto *cache_workspace_consumer = dynamic_cast<IWorkspaceConsumer *>(kv_cache.get()))
    {
        /*
         * Verifier appends convert projection rows into native cache blocks
         * before publishing them. The conversion scratch must be
         * predeclared and bound before HIP graph capture; allocating it lazily
         * inside the captured verifier append would make the graph invalid.
         */
        const WorkspaceRequirements kv_reqs =
            cache_workspace_consumer->getWorkspaceRequirements(kv_len, 1, head_dim);
        kv_workspace = std::make_unique<DeviceWorkspaceManager>(
            device, kv_reqs.total_bytes_with_alignment() + 4096);
        ASSERT_TRUE(kv_workspace->allocate(kv_reqs));
        cache_workspace_consumer->bindWorkspace(kv_workspace.get());
    }
    ASSERT_TRUE(kv_cache->appendWithStream(0, 0, history_k_tensor.get(), history_v_tensor.get(), history_len, stream));
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
    ASSERT_EQ(kv_cache->get_cached_tokens(0, 0), history_len);

    IKVCache::KVReadParams warm_read_params;
    warm_read_params.rope_theta = rope_theta;
    warm_read_params.position_start = 0;
    warm_read_params.n_kv_heads = n_kv_heads;
    warm_read_params.head_dim = head_dim;
    warm_read_params.rope_dim = static_cast<int>(partial_rotary_factor * head_dim);
    warm_read_params.gpu_stream = stream;
    ITensor *warm_k = nullptr;
    ITensor *warm_v = nullptr;
    int warm_len = 0;
    ASSERT_TRUE(kv_cache->get_kv_converted(
        0, 0, ActivationPrecision::FP16, &warm_k, &warm_v, &warm_len, &warm_read_params));
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
    ASSERT_EQ(warm_len, history_len);

    AttentionComputeStage::Params attn_params;
    attn_params.device_id = device;
    attn_params.Q = q_grouped_tensor.get();
    attn_params.K = current_k_tensor.get();
    attn_params.V = current_v_tensor.get();
    attn_params.output = out_grouped_tensor.get();
    attn_params.batch_size = 1;
    attn_params.seq_len = seq_len;
    attn_params.kv_len = kv_len;
    attn_params.n_heads = n_heads;
    attn_params.n_kv_heads = n_kv_heads;
    attn_params.head_dim = head_dim;
    attn_params.causal = true;
    attn_params.auto_detect_mode = true;
    attn_params.kv_cache = kv_cache.get();
    attn_params.layer_idx = 0;
    attn_params.execution_policy.key_cache = {
        .encoding = attention::AttentionKeyCacheEncoding::
            PreRotaryDeviceTransform,
        .rope_theta = rope_theta,
        .partial_rotary_factor = partial_rotary_factor,
    };
    attn_params.turboquant_ctx = turboquant_context.get();
    attn_params.mpi_ctx = &mpi_ctx;
    attn_params.head_start = head_start;
    attn_params.gqa_n_rep = effective_gqa_n_rep;

    KVCacheAppendStage::Params append_params;
    append_params.device_id = device;
    append_params.K = current_k_tensor.get();
    append_params.V = current_v_tensor.get();
    append_params.kv_cache = kv_cache.get();
    append_params.layer_idx = 0;
    append_params.seq_idx = 0;
    append_params.num_tokens = seq_len;
    append_params.batch_size = 1;
    append_params.seq_len = seq_len;
    append_params.head_dim = head_dim;
    append_params.turboquant_ctx = turboquant_context.get();
    append_params.append_semantics = KVCacheAppendSemantics::DecodeEquivalentVerifier;

    KVCacheAppendStage append_stage(append_params);
    AttentionComputeStage attn_stage(attn_params);
    append_stage.setGPUStream(stream);
    attn_stage.setGPUStream(stream);

    const WorkspaceRequirements attn_reqs =
        attn_stage.getWorkspaceRequirements(/*m=*/seq_len, /*n=*/n_heads, /*k=*/head_dim);
    DeviceWorkspaceManager attn_workspace(device, attn_reqs.total_bytes_with_alignment() + 4096);
    ASSERT_TRUE(attn_workspace.allocate(attn_reqs));
    attn_stage.bindWorkspace(&attn_workspace);

    append_stage.updateDynamicParams(/*pos_offset=*/0, seq_len);
    attn_stage.updateDynamicParams(history_len, seq_len);
    ASSERT_TRUE(append_stage.prepareGraphLaunch(nullptr, stream));
    ASSERT_TRUE(attn_stage.prepareGraphLaunch(nullptr, stream));
    TransferEngine::requireDeviceInput(current_k_tensor.get(), device, stream);
    TransferEngine::requireDeviceInput(current_v_tensor.get(), device, stream);
    TransferEngine::requireDeviceInput(q_grouped_tensor.get(), device, stream);
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

    const bool native_verifier = engine == rocm::VerifierAttentionEngine::WmmaLaneExact;
    const size_t checkpoint_bytes = native_verifier ? kv_cache->deviceSequenceStateCheckpointBytes() : 0;
    std::unique_ptr<INT32Tensor> checkpoint;
    std::vector<float> replay_reference(q_size), replay_output(q_size);
    if (native_verifier)
    {
        ASSERT_GT(checkpoint_bytes, 0u);
        checkpoint = std::make_unique<INT32Tensor>(std::vector<size_t>{(checkpoint_bytes + 3) / 4});
        auto join_checkpoint = [&](void *) {
            if (hipStreamSynchronize(stream) != hipSuccess) std::terminate();
        };
        std::unique_ptr<void, decltype(join_checkpoint)> checkpoint_completion(checkpoint.get(), join_checkpoint);
        ASSERT_TRUE(transfer.uploadFull(checkpoint.get(), device, stream).success);
        ASSERT_TRUE(kv_cache->captureDeviceSequenceStateCheckpoint(
            0, checkpoint->gpu_data_ptr(), checkpoint_bytes, stream));
        ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
    }
    auto &worker = GPUDeviceContextPool::instance().getContext(device);
    worker.submitAndWait([&]
    {
        // Record the whole append/attention transaction on its owning worker;
        // a caller-thread engine scope cannot select a worker-local producer.
        rocm::ScopedVerifierAttentionEngine engine_scope(engine);
        HIPGraphCapture graph(stream, device.rocm_ordinal());
        auto drain = [&](void *) {
            if (hipStreamSynchronize(stream) != hipSuccess) std::terminate();
        };
        std::unique_ptr<void, decltype(drain)> completion(&worker, drain);
        ScopedBackendGraphCapture capture(worker, graph, label ? label : "Grouped HIP attention");
        ASSERT_TRUE(capture.begin());
        const bool capture_ok = append_stage.execute(nullptr) && attn_stage.execute(nullptr);
        capture.finish();
        ASSERT_TRUE(capture_ok);
        if (native_verifier)
        {
            std::vector<GPUGraphKernelNodeInfo> nodes;
            ASSERT_TRUE(graph.inspectKernelNodes(nodes));
            const auto producer = std::find_if(nodes.begin(), nodes.end(), [](const auto &node) {
                return node.name.find("flash_decode_verifier_wmma_fp16_hd256_kernel") != std::string::npos;
            });
            ASSERT_NE(producer, nodes.end());
            EXPECT_EQ(producer->block_x, 1024u);
            EXPECT_EQ(producer->grid_z, unsigned(seq_len));
            EXPECT_EQ(producer->static_shared_memory_bytes, 27152u);
            EXPECT_EQ(producer->local_memory_bytes_per_thread, 0u);
            EXPECT_EQ(std::count_if(nodes.begin(), nodes.end(), [](const auto &node) {
                return node.name.find("flash_decoding_reduce_mi50_kernel") != std::string::npos;
            }), 1);
        }
        else if (kv_len >= 256 && n_heads <= 24)
        {
            const int gqa_split_cap =
                rocm::fa2_policy::rocmGQADecodeSplitCapacity(
                    n_heads, n_kv_heads, config.max_seq_len, effective_gqa_n_rep);
            const bool gqa_hd = (head_dim == 64 || head_dim == 128 || head_dim == 256);
            const int max_sub_for_type =
                (cache_precision == ActivationPrecision::FP16) ? 6 : 8;
            const int gqa_sub =
                gqa_hd
                    ? rocm::fa2_policy::selectROCmGQADecodeSubgroupWidth(
                          n_heads, n_kv_heads, head_start, effective_gqa_n_rep, max_sub_for_type)
                    : 1;
            // PreRotaryDeviceTransform materializes native FP16 K/V for all
            // packed/quantized formats (Q8_1, TQ4, TQ8) too, so all 6 formats take
            // the CU-wave GQA producer whenever config.max_seq_len > 4096.
            const bool expect_gqa_decode =
                gqa_split_cap > attention_workspace::kMaximumDecodeSplits &&
                gqa_sub >= 4;
            if (expect_gqa_decode)
            {
                std::vector<GPUGraphKernelNodeInfo> nodes;
                std::string error;
                ASSERT_TRUE(graph.inspectKernelNodes(nodes, &error)) << error;
                size_t producers = 0;
                for (const auto &node : nodes)
                {
                    if (node.name.find("flash_decoding_gqa_rocm_kernel") == std::string::npos)
                        continue;
                    ++producers;
                    EXPECT_EQ(node.grid_x, static_cast<uint32_t>(seq_len));
                    EXPECT_GE(node.grid_y, 1u);
                    EXPECT_LT(node.grid_y, static_cast<uint32_t>(n_heads));
                    EXPECT_EQ(static_cast<uint32_t>(n_heads) % node.grid_y, 0u);
                    EXPECT_GT(node.grid_z, static_cast<uint32_t>(attention_workspace::kMaximumDecodeSplits))
                        << "Long-context GQA decode must retain CU-wave >32 KV-split parallelism: " << node.name;
                }
                EXPECT_EQ(producers, 1u) << "Missing or duplicated GQA decode producer";
            }
            else
            {
                test::expectParallelDecodeProducer(
                    graph, "flash_decoding_mi50_kernel", n_heads, seq_len);
            }
        }
        ASSERT_TRUE(graph.instantiate());
        for (int replay = 0; replay < (native_verifier ? 3 : 1); ++replay)
        {
            // The admitted prefix is unchanged. Restoring its device metadata
            // hides speculative payload bytes before the same captured append
            // overwrites them; no recapture or host cache-count repair occurs.
            if (replay)
                ASSERT_TRUE(kv_cache->restoreDeviceSequenceStateCheckpoint(
                    0, checkpoint->gpu_data_ptr(), checkpoint_bytes, stream));
            ASSERT_EQ(hipMemsetAsync(out_grouped_tensor->gpu_data_ptr(), 0xa5,
                q_size * sizeof(float), stream), hipSuccess);
            ASSERT_TRUE(graph.launch());
            ASSERT_EQ(hipMemcpyAsync(replay_output.data(), out_grouped_tensor->gpu_data_ptr(),
                q_size * sizeof(float), hipMemcpyDeviceToHost, stream), hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
            if (!replay) replay_reference = replay_output;
            else ASSERT_EQ(std::memcmp(replay_reference.data(), replay_output.data(), q_size * sizeof(float)), 0)
                << "retained append/attention replay=" << replay;
        }
    });
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    ASSERT_EQ(kv_cache->get_cached_tokens(0, 0), kv_len);

    std::vector<float> grouped_output(q_size, 0.0f);
    ASSERT_EQ(hipMemcpyAsync(grouped_output.data(), out_grouped_tensor->gpu_data_ptr(),
                             q_size * sizeof(float), hipMemcpyDeviceToHost, stream),
              hipSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

    auto ref_cache = llaminar::v2::kernels::KernelFactory::createKVCache(config);
    ASSERT_NE(ref_cache, nullptr);
    auto ref_kv_workspace =
        bindKVCacheWorkspace(*ref_cache, kv_len, /*batch_size=*/1, head_dim);
    ASSERT_NE(ref_kv_workspace, nullptr);
    // Both caches must select their quantization anchor from the same prefix.
    // Appending all future rows here would manufacture a different oracle.
    ASSERT_TRUE(ref_cache->appendWithStream(
        0, 0, history_k_tensor.get(), history_v_tensor.get(), history_len, stream));
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

    ITensor *cache_k = nullptr;
    ITensor *cache_v = nullptr;
    // Cross-policy comparison catches a kernel that records a parallel grid
    // but secretly activates only one split under deterministic mode.
    test::ScopedDeterministicKernelPolicy serial_policy(false);
    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> serial_kernel(0);
    serial_kernel.setGPUStream(stream);
    ASSERT_TRUE(setupWorkspace(serial_kernel, 1, n_heads, head_dim, stream));

    for (int row = 0; row < seq_len; ++row)
    {
        const std::vector<size_t> row_shape{1, kv_cols};
        const size_t offset = static_cast<size_t>(history_len + row) * kv_cols;
        auto row_k = make_kv_source(K_data_fp32, K_data_fp16, offset, kv_cols, row_shape);
        auto row_v = make_kv_source(V_data_fp32, V_data_fp16, offset, kv_cols, row_shape);
        ASSERT_TRUE(transfer.uploadFull(row_k.get(), device, stream).success);
        ASSERT_TRUE(transfer.uploadFull(row_v.get(), device, stream).success);
        ASSERT_TRUE(ref_cache->appendVerifierRowsDecodeEquivalent(
            0, 0, row_k.get(), row_v.get(), 1, stream));
        ASSERT_TRUE(ref_cache->get_kv_batched_converted_device_view(
            0, 0, 1, ActivationPrecision::FP16, &cache_k, &cache_v, warm_read_params));
        auto q_m1_tensor = std::make_shared<FP32Tensor>(
            std::vector<size_t>{size_t{1}, q_cols});
        auto out_m1_tensor = std::make_shared<FP32Tensor>(
            std::vector<size_t>{size_t{1}, q_cols});
        std::memcpy(q_m1_tensor->mutable_data(),
                    Q_data.data() + static_cast<size_t>(row) * q_cols,
                    q_cols * sizeof(float));
        ASSERT_TRUE(transfer.uploadFull(q_m1_tensor.get(), device, stream).success);
        ASSERT_TRUE(transfer.uploadFull(out_m1_tensor.get(), device, stream).success);

        const int row_kv_len = std::max(1, kv_len - (seq_len - 1 - row));
        ASSERT_TRUE(serial_kernel.prepareDynamicAttnParams(row_kv_len, row_kv_len - 1, 1, stream));
        ASSERT_TRUE(serial_kernel.compute_tensor(
            q_m1_tensor.get(), cache_k, cache_v, out_m1_tensor.get(),
            1, 1, row_kv_len,
            n_heads, n_kv_heads, head_dim,
            true, -1, nullptr, nullptr, &mpi_ctx, 0,
            head_start, n_heads, n_kv_heads, effective_gqa_n_rep));
        ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

        std::vector<float> m1_output(q_cols, 0.0f);
        ASSERT_EQ(hipMemcpyAsync(m1_output.data(), out_m1_tensor->gpu_data_ptr(),
                                 q_cols * sizeof(float), hipMemcpyDeviceToHost, stream),
                  hipSuccess);
        ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

        const float *grouped_row = grouped_output.data() + static_cast<size_t>(row) * q_cols;
        const std::string generated_label =
            "Captured append+attention FP16 cache Qwen3.6 M" +
            std::to_string(seq_len) +
            " RoPE-on-read vs M1";
        EXPECT_TRUE(expectBitwiseEqualFP32Rows(
            grouped_row, m1_output.data(), q_cols,
            (label ? std::string(label) : generated_label) + " row " + std::to_string(row)));
    }

    cleanupWorkspace(serial_kernel);
    ASSERT_EQ(hipStreamDestroy(stream), hipSuccess);
}

/** @brief Replay real append/RoPE/WMMA attention and compare independent serial rows. */
TEST_F(Test__ROCmFlashAttentionParity, CapturedAppendThenAttention_WmmaLaneExact_FP16HD256)
{
    const auto &hardware = rocmHardwareMetadata().at(0);
    if (hardware.isa_target != "gfx1100" && !hardware.isa_target.starts_with("gfx1100:"))
        GTEST_SKIP() << "This single-device stage fixture requires native gfx1100 as ROCm:0";
    for (const int rows : {2, 3, 4, 8, 9, 16})
        for (const int history : {30, 513})
            ASSERT_NO_FATAL_FAILURE(runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
                mpi_ctx_, rows, history, 8, 1, 256, "lane-exact WMMA append/RoPE replay",
                ActivationPrecision::FP16, 8, 16, rocm::VerifierAttentionEngine::WmmaLaneExact));
}

/**
 * @brief Prove deterministic HIP decode is parallel and byte-equivalent for M=1..16.
 *
 * Sweep all cache formats and supported head widths through captured production
 * append/attention. The common helper checks the native split grid as well as
 * every output row against ordinary serial HIP decode.
 */
TEST_F(Test__ROCmFlashAttentionParity,
       CapturedAppendThenAttention_Deterministic_Qwen36LocalTPAllFormatsRoPEOnReadRowsMatchSerialDecode)
{
    test::ScopedDeterministicKernelPolicy deterministic;
    for (const auto format : {ActivationPrecision::FP32, ActivationPrecision::FP16,
                              ActivationPrecision::BF16, ActivationPrecision::Q8_1,
                              ActivationPrecision::TQ4, ActivationPrecision::TQ8})
        for (const int width : {64, 128, 256})
            for (int rows = 1; rows <= attention::kMaxGroupedVerifierAttentionRows; ++rows)
            {
                SCOPED_TRACE("format=" + std::to_string(static_cast<int>(format)) +
                             " width=" + std::to_string(width) + " rows=" + std::to_string(rows));
                runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
                    mpi_ctx_, rows, 599 - rows, 8, 1, width,
                    "Deterministic parallel HIP decode vs serial", format, 8, 16);
                if (::testing::Test::HasFailure())
                    return;
            }
}

TEST_F(Test__ROCmFlashAttentionParity, CapturedAppendThenAttention_FP16Cache_Qwen36M2RoPEOnReadRowsMatchSerialDecode)
{
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(mpi_ctx_, 2);
}

TEST_F(Test__ROCmFlashAttentionParity, CapturedAppendThenAttention_FP16Cache_Qwen36M3RoPEOnReadRowsMatchSerialDecode)
{
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(mpi_ctx_, 3);
}

TEST_F(Test__ROCmFlashAttentionParity, CapturedAppendThenAttention_FP16Cache_Qwen36M4RoPEOnReadRowsMatchSerialDecode)
{
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(mpi_ctx_, 4);
}

TEST_F(Test__ROCmFlashAttentionParity, CapturedAppendThenAttention_FP16Cache_Qwen36LocalTPM2RoPEOnReadRowsMatchSerialDecode)
{
    /*
     * LocalTP halves the Qwen3.6 full-attention head set to eight query heads
     * and one local KV head per device.  The grouped verifier graph still has
     * to publish rows that are identical to serial decode for that local shard.
     */
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        mpi_ctx_,
        /*seq_len=*/2,
        /*history_len=*/597,
        /*n_heads=*/8,
        /*n_kv_heads=*/1,
        /*head_dim=*/256,
        "Captured append+attention FP16 cache Qwen3.6 ROCm LocalTP M2 RoPE-on-read vs M1");
}

TEST_F(Test__ROCmFlashAttentionParity, CapturedAppendThenAttention_FP16Cache_Qwen36LocalTPM3RoPEOnReadRowsMatchSerialDecode)
{
    /*
     * M3 is the first LocalTP verifier group with two speculative draft rows
     * plus the bonus row.  Byte equality here proves the ROCm captured append
     * and attention path does not accidentally use prefill-style visibility
     * across verifier rows.
     */
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        mpi_ctx_,
        /*seq_len=*/3,
        /*history_len=*/596,
        /*n_heads=*/8,
        /*n_kv_heads=*/1,
        /*head_dim=*/256,
        "Captured append+attention FP16 cache Qwen3.6 ROCm LocalTP M3 RoPE-on-read vs M1");
}

TEST_F(Test__ROCmFlashAttentionParity, CapturedAppendThenAttention_FP16Cache_Qwen36LocalTPM4RoPEOnReadRowsMatchSerialDecode)
{
    /*
     * M4 covers the widest grouped verifier row count in the current MTP
     * matrix while preserving the long-context kv_len=599 regime used by the
     * production parity failures.
     */
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        mpi_ctx_,
        /*seq_len=*/4,
        /*history_len=*/595,
        /*n_heads=*/8,
        /*n_kv_heads=*/1,
        /*head_dim=*/256,
        "Captured append+attention FP16 cache Qwen3.6 ROCm LocalTP M4 RoPE-on-read vs M1");
}

/**
 * @test Repeated original cache births publish metadata before independent-stream append/capture.
 * @note Replays the exact failed FP16/head8/M9 shape through 20 original births;
 * the existing all-native-format matrix retains the remaining format proof.
 */
TEST_F(Test__ROCmFlashAttentionParity, ColdSequenceMetadataInitializationIndependentStreamReplay)
{
    for(int replay=0;replay<20;++replay){
        constexpr auto format=ActivationPrecision::FP16;
        SCOPED_TRACE("cold metadata lifetime="+std::to_string(replay)+" precision="+std::to_string(static_cast<int>(format)));
        runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
            mpi_ctx_, 9,30,8,1,256,"Cold metadata independent stream",format,8,16);
        if(::testing::Test::HasFatalFailure())return;
    }
}


/**
 * @brief Prove every supported ROCm grouped-attention depth against serial decode.
 *
 * The grouped launcher is shared by MTP verifier rows and short prefix-cache
 * suffix prefills. Those suffixes can contain any row count through sixteen,
 * so testing only M=2..4 allowed a stale launcher cap to contradict the
 * device-parameter, workspace, and graph contracts. Sweep every legal depth
 * through the real captured append-plus-attention production sequence.
 *
 * Every production cache storage format is covered, including selectable
 * TQ8-K/TQ4-V and TQ8-K/TQ8-V. Quantized and reduced precision caches follow
 * the real converted FP16 RoPE-on-read path, and both LocalTP head offsets
 * verify that global GQA ownership remains correct on either shard. Every
 * grouped FP32 output row must match the corresponding ROCm M=1 decode row
 * byte-for-byte.
 */

TEST_F(
    Test__ROCmFlashAttentionParity,
    CapturedAppendThenAttention_AllNativeKVFormats_Qwen36LocalTPM2To16RoPEOnReadRowsMatchSerialDecode)
{
    constexpr int kFinalKVLength = 39;
    constexpr int kLocalHeads = 8;
    constexpr int kLocalKVHeads = 1;
    constexpr int kHeadDim = 256;
    constexpr int kGlobalGQARep = 16;
    constexpr std::array<ActivationPrecision, 6> kCacheFormats = {
        ActivationPrecision::FP32,
        ActivationPrecision::FP16,
        ActivationPrecision::BF16,
        ActivationPrecision::Q8_1,
        ActivationPrecision::TQ4,
        ActivationPrecision::TQ8,
    };

    for (const ActivationPrecision cache_precision : kCacheFormats)
    {
        for (const int head_start : {0, kLocalHeads})
        {
            for (int verifier_rows = 2;
                 verifier_rows <=
                     attention::kMaxGroupedVerifierAttentionRows;
                 ++verifier_rows)
            {
                SCOPED_TRACE(
                    "cache_precision=" +
                    std::to_string(static_cast<int>(cache_precision)) +
                    " head_start=" + std::to_string(head_start) +
                    " verifier_rows=" + std::to_string(verifier_rows));
                runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
                    mpi_ctx_,
                    verifier_rows,
                    kFinalKVLength - verifier_rows,
                    kLocalHeads,
                    kLocalKVHeads,
                    kHeadDim,
                    "Captured ROCm all-M grouped verifier attention vs M1",
                    cache_precision,
                    head_start,
                    kGlobalGQARep);
                if (::testing::Test::HasFatalFailure())
                    return;
            }
        }
    }
}

/**
 * @brief Cross every sequence-parallel split boundary through the real MTP graph.
 *
 * The exhaustive test above proves M-totality at one short-context geometry.
 * This companion matrix proves that cache format, LocalTP shard ownership, MTP
 * row count, and live sequence regime compose correctly. The selected M values
 * cover the first grouped case, a middle verifier depth, and the maximum
 * supported verifier pass. Final KV lengths bracket each production split
 * transition at 256, 1024 for LocalTP, and 8192.
 *
 * Each cell captures append plus grouped attention once and compares every
 * output row with an independent M=1 invocation on the same ROCm backend.
 * Equality is byte-for-byte; a numerically close result is still a failure.
 */
TEST_F(
    Test__ROCmFlashAttentionParity,
    CapturedAppendThenAttention_AllNativeKVFormats_Qwen36LocalTPSequenceParallelBoundariesMatchSerialByteExact)
{
    constexpr int kLocalHeads = 8;
    constexpr int kLocalKVHeads = 1;
    constexpr int kHeadDim = 256;
    constexpr int kGlobalGQARep = 16;
    constexpr std::array<ActivationPrecision, 6> kCacheFormats = {
        ActivationPrecision::FP32,
        ActivationPrecision::FP16,
        ActivationPrecision::BF16,
        ActivationPrecision::Q8_1,
        ActivationPrecision::TQ4,
        ActivationPrecision::TQ8,
    };
    constexpr std::array<int, 3> kVerifierRows = {2, 8, 16};
    constexpr std::array<int, 9> kFinalKVLengths = {
        255, 256, 257,
        1023, 1024, 1025,
        8191, 8192, 8193,
    };

    for (const ActivationPrecision cache_precision : kCacheFormats)
    {
        for (const int head_start : {0, kLocalHeads})
        {
            for (const int verifier_rows : kVerifierRows)
            {
                for (const int final_kv_len : kFinalKVLengths)
                {
                    ASSERT_GT(final_kv_len, verifier_rows);
                    SCOPED_TRACE(
                        "cache_precision=" +
                        std::to_string(static_cast<int>(cache_precision)) +
                        " head_start=" + std::to_string(head_start) +
                        " verifier_rows=" + std::to_string(verifier_rows) +
                        " final_kv_len=" + std::to_string(final_kv_len));
                    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
                        mpi_ctx_,
                        verifier_rows,
                        final_kv_len - verifier_rows,
                        kLocalHeads,
                        kLocalKVHeads,
                        kHeadDim,
                        "Captured ROCm sequence-parallel boundary vs M1",
                        cache_precision,
                        head_start,
                        kGlobalGQARep);
                    if (::testing::Test::HasFatalFailure())
                        return;
                }
            }
        }
    }
}

TEST_F(Test__ROCmFlashAttentionParity, CapturedAppendThenAttention_Q81Cache_Qwen36LocalTPM2RoPEOnReadRowsMatchSerialDecode)
{
    /*
     * Production ROCm MTP decode normally stores KV in Q8_1 and consumes an
     * FP16 RoPE-on-read shadow.  This focused regression keeps the same
     * captured append+attention boundary as the model graph, without the full
     * parity harness cost.
     */
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        mpi_ctx_,
        /*seq_len=*/2,
        /*history_len=*/597,
        /*n_heads=*/8,
        /*n_kv_heads=*/1,
        /*head_dim=*/256,
        "Captured append+attention Q8_1 cache Qwen3.6 ROCm LocalTP M2 RoPE-on-read vs M1",
        ActivationPrecision::Q8_1);
}

TEST_F(Test__ROCmFlashAttentionParity, CapturedAppendThenAttention_Q81Cache_Qwen36LocalTPM3RoPEOnReadRowsMatchSerialDecode)
{
    /*
     * Q8_1 M3 proves the converted-cache ROCm LocalTP path remains exactly
     * serial-row equivalent once more than one speculative draft row is present.
     */
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        mpi_ctx_,
        /*seq_len=*/3,
        /*history_len=*/596,
        /*n_heads=*/8,
        /*n_kv_heads=*/1,
        /*head_dim=*/256,
        "Captured append+attention Q8_1 cache Qwen3.6 ROCm LocalTP M3 RoPE-on-read vs M1",
        ActivationPrecision::Q8_1);
}

TEST_F(Test__ROCmFlashAttentionParity, CapturedAppendThenAttention_Q81Cache_Qwen36LocalTPM4RoPEOnReadRowsMatchSerialDecode)
{
    /*
     * Q8_1 M4 is the widest converted-cache grouped verifier attention case in
     * the focused LocalTP sweep.  The byte-exact helper below is the production
     * publication threshold, not an approximate parity hint.
     */
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        mpi_ctx_,
        /*seq_len=*/4,
        /*history_len=*/595,
        /*n_heads=*/8,
        /*n_kv_heads=*/1,
        /*head_dim=*/256,
        "Captured append+attention Q8_1 cache Qwen3.6 ROCm LocalTP M4 RoPE-on-read vs M1",
        ActivationPrecision::Q8_1);
}

TEST_F(Test__ROCmFlashAttentionParity, CapturedAppendThenAttention_Q81Cache_Qwen36LocalTPSmallHistoryM2RoPEOnReadRowsMatchSerialDecode)
{
    /*
     * The device-resident Qwen3.6 MoE publication parity fixture seeds the
     * verifier with a two-token prefix, then appends two MTP rows.  That tiny
     * KV span exercises the single-split ROCm flash-decode regime rather than
     * the long-context split-K regime covered above.  Keep this regression
     * byte-exact so a short-prefix LocalTP grouped verifier cannot drift from
     * serial decode while still looking fine in long-context attention tests.
     */
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        mpi_ctx_,
        /*seq_len=*/2,
        /*history_len=*/2,
        /*n_heads=*/8,
        /*n_kv_heads=*/1,
        /*head_dim=*/256,
        "Captured append+attention Q8_1 cache Qwen3.6 ROCm LocalTP small-history M2 RoPE-on-read vs M1",
        ActivationPrecision::Q8_1);
}

TEST_F(Test__ROCmFlashAttentionParity, CapturedAppendThenAttention_FP16Cache_Qwen36LocalTPSecondShardM2RoPEOnReadRowsMatchSerialDecode)
{
    /*
     * The second LocalTP participant has a non-zero global Q-head offset.  Its
     * local KV head mapping must use the global GQA repetition count, or local
     * row groups can verify against the wrong KV head while still looking
     * plausible in broad cosine gates.
     */
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        mpi_ctx_,
        /*seq_len=*/2,
        /*history_len=*/597,
        /*n_heads=*/8,
        /*n_kv_heads=*/1,
        /*head_dim=*/256,
        "Captured append+attention FP16 cache Qwen3.6 ROCm LocalTP shard1 M2 RoPE-on-read vs M1",
        ActivationPrecision::FP16,
        /*head_start=*/8,
        /*gqa_n_rep=*/16);
}

TEST_F(Test__ROCmFlashAttentionParity, CapturedAppendThenAttention_FP16Cache_Qwen36LocalTPSecondShardM3RoPEOnReadRowsMatchSerialDecode)
{
    /*
     * The second LocalTP shard exercises a non-zero global Q-head offset.  M3
     * makes that global GQA mapping prove itself for every publishable verifier
     * row, not only the M2 smoke shape.
     */
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        mpi_ctx_,
        /*seq_len=*/3,
        /*history_len=*/596,
        /*n_heads=*/8,
        /*n_kv_heads=*/1,
        /*head_dim=*/256,
        "Captured append+attention FP16 cache Qwen3.6 ROCm LocalTP shard1 M3 RoPE-on-read vs M1",
        ActivationPrecision::FP16,
        /*head_start=*/8,
        /*gqa_n_rep=*/16);
}

TEST_F(Test__ROCmFlashAttentionParity, CapturedAppendThenAttention_FP16Cache_Qwen36LocalTPSecondShardM4RoPEOnReadRowsMatchSerialDecode)
{
    /*
     * Same second-shard global-GQA proof at the maximum verifier group size
     * used by the current long-context MTP matrix.
     */
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        mpi_ctx_,
        /*seq_len=*/4,
        /*history_len=*/595,
        /*n_heads=*/8,
        /*n_kv_heads=*/1,
        /*head_dim=*/256,
        "Captured append+attention FP16 cache Qwen3.6 ROCm LocalTP shard1 M4 RoPE-on-read vs M1",
        ActivationPrecision::FP16,
        /*head_start=*/8,
        /*gqa_n_rep=*/16);
}

TEST_F(Test__ROCmFlashAttentionParity, CapturedAppendThenAttention_Q81Cache_Qwen36LocalTPSecondShardM2RoPEOnReadRowsMatchSerialDecode)
{
    /*
     * Same second-shard proof through Q8_1 cache storage.  This is the narrow
     * ROCm regression for grouped verifier rows that combine LocalTP,
     * graph-captured append, converted RoPE-on-read KV, and global GQA mapping.
     */
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        mpi_ctx_,
        /*seq_len=*/2,
        /*history_len=*/597,
        /*n_heads=*/8,
        /*n_kv_heads=*/1,
        /*head_dim=*/256,
        "Captured append+attention Q8_1 cache Qwen3.6 ROCm LocalTP shard1 M2 RoPE-on-read vs M1",
        ActivationPrecision::Q8_1,
        /*head_start=*/8,
        /*gqa_n_rep=*/16);
}

TEST_F(Test__ROCmFlashAttentionParity, CapturedAppendThenAttention_Q81Cache_Qwen36LocalTPSecondShardM3RoPEOnReadRowsMatchSerialDecode)
{
    /*
     * Q8_1 second-shard M3 combines converted KV storage with global GQA head
     * offsets.  Keeping this byte-exact prevents LocalTP cache conversion from
     * hiding behind broad cosine gates.
     */
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        mpi_ctx_,
        /*seq_len=*/3,
        /*history_len=*/596,
        /*n_heads=*/8,
        /*n_kv_heads=*/1,
        /*head_dim=*/256,
        "Captured append+attention Q8_1 cache Qwen3.6 ROCm LocalTP shard1 M3 RoPE-on-read vs M1",
        ActivationPrecision::Q8_1,
        /*head_start=*/8,
        /*gqa_n_rep=*/16);
}

TEST_F(Test__ROCmFlashAttentionParity, CapturedAppendThenAttention_Q81Cache_Qwen36LocalTPSecondShardM4RoPEOnReadRowsMatchSerialDecode)
{
    /*
     * Q8_1 second-shard M4 is the widest focused ROCm LocalTP attention
     * verifier case: converted cache, non-zero head offset, and four grouped
     * rows all have to line up with serial decode exactly.
     */
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        mpi_ctx_,
        /*seq_len=*/4,
        /*history_len=*/595,
        /*n_heads=*/8,
        /*n_kv_heads=*/1,
        /*head_dim=*/256,
        "Captured append+attention Q8_1 cache Qwen3.6 ROCm LocalTP shard1 M4 RoPE-on-read vs M1",
        ActivationPrecision::Q8_1,
        /*head_start=*/8,
        /*gqa_n_rep=*/16);
}

TEST_F(Test__ROCmFlashAttentionParity, FlashDecode_Q81KVCacheConsumption_Parity)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    constexpr int kv_len = 128;
    constexpr int n_heads = 14;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 64;
    constexpr int seq_len = 1;

    const size_t q_size = static_cast<size_t>(seq_len) * n_heads * head_dim;
    const size_t kv_size = static_cast<size_t>(kv_len) * n_kv_heads * head_dim;
    const size_t out_size = static_cast<size_t>(seq_len) * n_heads * head_dim;

    auto Q_data = randomFP32(q_size);
    auto K_data_fp32 = randomFP32(kv_size);
    auto V_data_fp32 = randomFP32(kv_size);

    std::vector<float> cpu_baseline_output(out_size, 0.0f);
    std::vector<float> cpu_q81_output(out_size, 0.0f);
    std::vector<float> rocm_q81_output(out_size, 0.0f);

    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;

    // Baseline decode with original FP32 K/V
    ASSERT_TRUE(cpu_kernel.compute_decode(
        Q_data.data(), K_data_fp32.data(), V_data_fp32.data(), cpu_baseline_output.data(),
        seq_len, kv_len, n_heads, n_kv_heads, head_dim,
        false));

    // Build Q8_1 cache and gather consumed K/V through IKVCache path
    MPIContext local_mpi_ctx(0, 1, MPI_COMM_WORLD);
    auto kv_cache = std::make_unique<CPURingKVCache<ActivationPrecision::Q8_1>>(
        local_mpi_ctx,
        1,      // layers
        1,      // batch_size
        kv_len, // max_seq_len
        n_kv_heads,
        head_dim,
        DeviceId::cpu());

    auto k_q81 = Q8_1Tensor::quantize_from_fp32(
        K_data_fp32.data(), {static_cast<size_t>(kv_len), static_cast<size_t>(n_kv_heads * head_dim)});
    auto v_q81 = Q8_1Tensor::quantize_from_fp32(
        V_data_fp32.data(), {static_cast<size_t>(kv_len), static_cast<size_t>(n_kv_heads * head_dim)});
    ASSERT_NE(k_q81, nullptr);
    ASSERT_NE(v_q81, nullptr);
    ASSERT_TRUE(kv_cache->append_kv(0, 0, k_q81.get(), v_q81.get(), kv_len));

    auto gathered_K_q81 = std::make_unique<Q8_1Tensor>(
        std::vector<size_t>{static_cast<size_t>(kv_len), static_cast<size_t>(n_kv_heads * head_dim)});
    auto gathered_V_q81 = std::make_unique<Q8_1Tensor>(
        std::vector<size_t>{static_cast<size_t>(kv_len), static_cast<size_t>(n_kv_heads * head_dim)});
    std::vector<int> kv_lens;
    int gathered_max = kv_cache->gather_kv_batched(0, 1, gathered_K_q81.get(), gathered_V_q81.get(), kv_lens);
    ASSERT_EQ(gathered_max, kv_len);
    ASSERT_EQ(kv_lens.size(), 1u);
    ASSERT_EQ(kv_lens[0], kv_len);

    const float *K_from_q81 = gathered_K_q81->fp32_data();
    const float *V_from_q81 = gathered_V_q81->fp32_data();
    ASSERT_NE(K_from_q81, nullptr);
    ASSERT_NE(V_from_q81, nullptr);

    // CPU decode consuming dequantized gathered K/V from Q8_1 cache
    ASSERT_TRUE(cpu_kernel.compute_decode(
        Q_data.data(), K_from_q81, V_from_q81, cpu_q81_output.data(),
        seq_len, kv_len, n_heads, n_kv_heads, head_dim,
        false));

    // ROCm decode consuming same dequantized gathered K/V
    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);
    ASSERT_TRUE(setupWorkspace(rocm_kernel, seq_len, n_heads, head_dim));

    float *d_Q = nullptr;
    float *d_K = nullptr;
    float *d_V = nullptr;
    float *d_out = nullptr;
    (void)hipMalloc(&d_Q, q_size * sizeof(float));
    (void)hipMalloc(&d_K, kv_size * sizeof(float));
    (void)hipMalloc(&d_V, kv_size * sizeof(float));
    (void)hipMalloc(&d_out, out_size * sizeof(float));

    (void)hipMemcpy(d_Q, Q_data.data(), q_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_K, K_from_q81, kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_V, V_from_q81, kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemset(d_out, 0, out_size * sizeof(float));

    bool rocm_success = rocm_kernel.compute_decode(
        d_Q, d_K, d_V, d_out,
        seq_len, kv_len, n_heads, n_kv_heads, head_dim,
        false,
        0);
    (void)hipDeviceSynchronize();
    ASSERT_TRUE(rocm_success);

    (void)hipMemcpy(rocm_q81_output.data(), d_out, out_size * sizeof(float), hipMemcpyDeviceToHost);

    cleanupWorkspace(rocm_kernel);
    (void)hipFree(d_Q);
    (void)hipFree(d_K);
    (void)hipFree(d_V);
    (void)hipFree(d_out);

    ASSERT_FALSE(hasNaNOrInf(cpu_q81_output.data(), out_size));
    ASSERT_FALSE(hasNaNOrInf(rocm_q81_output.data(), out_size));

    const double q81_rocm_cpu_cos = cosineSimilarity(rocm_q81_output.data(), cpu_q81_output.data(), out_size);
    const double q81_rocm_cpu_l2 = relativeL2Error(rocm_q81_output.data(), cpu_q81_output.data(), out_size);

    const double q81_vs_fp32_cos = cosineSimilarity(cpu_q81_output.data(), cpu_baseline_output.data(), out_size);
    const double q81_vs_fp32_l2 = relativeL2Error(cpu_q81_output.data(), cpu_baseline_output.data(), out_size);

    printComparisonStats("FlashDecode Q8_1-consumed ROCm vs CPU", q81_rocm_cpu_cos, q81_rocm_cpu_l2,
                         maxAbsError(rocm_q81_output.data(), cpu_q81_output.data(), out_size), out_size);
    printComparisonStats("FlashDecode Q8_1-consumed CPU vs FP32 baseline", q81_vs_fp32_cos, q81_vs_fp32_l2,
                         maxAbsError(cpu_q81_output.data(), cpu_baseline_output.data(), out_size), out_size);

    EXPECT_GE(q81_rocm_cpu_cos, 0.99) << "ROCm vs CPU parity too low for Q8_1-consumed path";
    EXPECT_LE(q81_rocm_cpu_l2, 0.05) << "ROCm vs CPU L2 too high for Q8_1-consumed path";

    EXPECT_GE(q81_vs_fp32_cos, 0.95) << "Q8_1-consumed drift vs FP32 baseline too high";
    EXPECT_LE(q81_vs_fp32_l2, 0.15) << "Q8_1-consumed L2 drift vs FP32 baseline too high";

    LOG_INFO("[FlashDecode_Q81KVCacheConsumption_Parity] PASSED");
}

TEST_F(Test__ROCmFlashAttentionParity, FlashDecode_Q81KVCacheConsumption_NonCausal_MHA)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    constexpr int kv_len = 96;
    constexpr int n_heads = 8;
    constexpr int n_kv_heads = 8; // MHA
    constexpr int head_dim = 64;
    constexpr int seq_len = 1;

    const size_t q_size = static_cast<size_t>(seq_len) * n_heads * head_dim;
    const size_t kv_size = static_cast<size_t>(kv_len) * n_kv_heads * head_dim;
    const size_t out_size = static_cast<size_t>(seq_len) * n_heads * head_dim;

    auto Q_data = randomFP32(q_size);
    auto K_data_fp32 = randomFP32(kv_size);
    auto V_data_fp32 = randomFP32(kv_size);

    std::vector<float> cpu_baseline_output(out_size, 0.0f);
    std::vector<float> cpu_q81_output(out_size, 0.0f);
    std::vector<float> rocm_q81_output(out_size, 0.0f);

    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;

    ASSERT_TRUE(cpu_kernel.compute_decode(
        Q_data.data(), K_data_fp32.data(), V_data_fp32.data(), cpu_baseline_output.data(),
        seq_len, kv_len, n_heads, n_kv_heads, head_dim,
        false));

    MPIContext local_mpi_ctx(0, 1, MPI_COMM_WORLD);
    auto kv_cache = std::make_unique<CPURingKVCache<ActivationPrecision::Q8_1>>(
        local_mpi_ctx, 1, 1, kv_len, n_kv_heads, head_dim, DeviceId::cpu());

    auto k_q81 = Q8_1Tensor::quantize_from_fp32(
        K_data_fp32.data(), {static_cast<size_t>(kv_len), static_cast<size_t>(n_kv_heads * head_dim)});
    auto v_q81 = Q8_1Tensor::quantize_from_fp32(
        V_data_fp32.data(), {static_cast<size_t>(kv_len), static_cast<size_t>(n_kv_heads * head_dim)});
    ASSERT_NE(k_q81, nullptr);
    ASSERT_NE(v_q81, nullptr);
    ASSERT_TRUE(kv_cache->append_kv(0, 0, k_q81.get(), v_q81.get(), kv_len));

    auto gathered_K_q81 = std::make_unique<Q8_1Tensor>(
        std::vector<size_t>{static_cast<size_t>(kv_len), static_cast<size_t>(n_kv_heads * head_dim)});
    auto gathered_V_q81 = std::make_unique<Q8_1Tensor>(
        std::vector<size_t>{static_cast<size_t>(kv_len), static_cast<size_t>(n_kv_heads * head_dim)});
    std::vector<int> kv_lens;
    int gathered_max = kv_cache->gather_kv_batched(0, 1, gathered_K_q81.get(), gathered_V_q81.get(), kv_lens);
    ASSERT_EQ(gathered_max, kv_len);

    const float *K_from_q81 = gathered_K_q81->fp32_data();
    const float *V_from_q81 = gathered_V_q81->fp32_data();
    ASSERT_NE(K_from_q81, nullptr);
    ASSERT_NE(V_from_q81, nullptr);

    ASSERT_TRUE(cpu_kernel.compute_decode(
        Q_data.data(), K_from_q81, V_from_q81, cpu_q81_output.data(),
        seq_len, kv_len, n_heads, n_kv_heads, head_dim,
        false));

    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);
    ASSERT_TRUE(setupWorkspace(rocm_kernel, seq_len, n_heads, head_dim));

    float *d_Q = nullptr;
    float *d_K = nullptr;
    float *d_V = nullptr;
    float *d_out = nullptr;
    (void)hipMalloc(&d_Q, q_size * sizeof(float));
    (void)hipMalloc(&d_K, kv_size * sizeof(float));
    (void)hipMalloc(&d_V, kv_size * sizeof(float));
    (void)hipMalloc(&d_out, out_size * sizeof(float));

    (void)hipMemcpy(d_Q, Q_data.data(), q_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_K, K_from_q81, kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_V, V_from_q81, kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemset(d_out, 0, out_size * sizeof(float));

    bool rocm_success = rocm_kernel.compute_decode(
        d_Q, d_K, d_V, d_out,
        seq_len, kv_len, n_heads, n_kv_heads, head_dim,
        false,
        0);
    (void)hipDeviceSynchronize();
    ASSERT_TRUE(rocm_success);

    (void)hipMemcpy(rocm_q81_output.data(), d_out, out_size * sizeof(float), hipMemcpyDeviceToHost);

    cleanupWorkspace(rocm_kernel);
    (void)hipFree(d_Q);
    (void)hipFree(d_K);
    (void)hipFree(d_V);
    (void)hipFree(d_out);

    const double q81_rocm_cpu_cos = cosineSimilarity(rocm_q81_output.data(), cpu_q81_output.data(), out_size);
    const double q81_rocm_cpu_l2 = relativeL2Error(rocm_q81_output.data(), cpu_q81_output.data(), out_size);
    const double q81_vs_fp32_cos = cosineSimilarity(cpu_q81_output.data(), cpu_baseline_output.data(), out_size);
    const double q81_vs_fp32_l2 = relativeL2Error(cpu_q81_output.data(), cpu_baseline_output.data(), out_size);

    printComparisonStats("FlashDecode Q8_1-consumed ROCm vs CPU (non-causal MHA)", q81_rocm_cpu_cos, q81_rocm_cpu_l2,
                         maxAbsError(rocm_q81_output.data(), cpu_q81_output.data(), out_size), out_size);

    EXPECT_GE(q81_rocm_cpu_cos, 0.99);
    EXPECT_LE(q81_rocm_cpu_l2, 0.05);
    EXPECT_GE(q81_vs_fp32_cos, 0.95);
    EXPECT_LE(q81_vs_fp32_l2, 0.15);

    LOG_INFO("[FlashDecode_Q81KVCacheConsumption_NonCausal_MHA] PASSED");
}

// ============================================================================
// Non-Causal Attention (for KV cache scenarios)
// ============================================================================

TEST_F(Test__ROCmFlashAttentionParity, FlashAttn2_FP32_NonCausal)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    // Non-causal attention (e.g., for cross-attention or encoder)
    constexpr int seq_len = 32;
    constexpr int n_heads = 8;
    constexpr int n_kv_heads = 8;
    constexpr int head_dim = 64;
    const size_t q_size = seq_len * n_heads * head_dim;
    const size_t kv_size = seq_len * n_kv_heads * head_dim;
    const size_t out_size = seq_len * n_heads * head_dim;

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);
    std::vector<float> cpu_output(out_size, 0.0f);
    std::vector<float> rocm_output(out_size, 0.0f);

    // CPU reference
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    bool cpu_success = cpu_kernel.compute(
        Q_data.data(), K_data.data(), V_data.data(), cpu_output.data(),
        seq_len, n_heads, n_kv_heads, head_dim,
        false, // NON-causal
        -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, -1);
    ASSERT_TRUE(cpu_success);

    // ROCm kernel
    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);
    bindAttentionStream(rocm_kernel);

    float *d_Q, *d_K, *d_V, *d_output;
    (void)hipMalloc(&d_Q, q_size * sizeof(float));
    (void)hipMalloc(&d_K, kv_size * sizeof(float));
    (void)hipMalloc(&d_V, kv_size * sizeof(float));
    (void)hipMalloc(&d_output, out_size * sizeof(float));

    (void)hipMemcpy(d_Q, Q_data.data(), q_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_K, K_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_V, V_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemset(d_output, 0, out_size * sizeof(float));

    bool rocm_success = rocm_kernel.compute(
        d_Q, d_K, d_V, d_output,
        seq_len, n_heads, n_kv_heads, head_dim,
        false, // NON-causal
        -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, 0);
    (void)hipDeviceSynchronize();

    ASSERT_TRUE(rocm_success);

    (void)hipMemcpy(rocm_output.data(), d_output, out_size * sizeof(float), hipMemcpyDeviceToHost);

    (void)hipFree(d_Q);
    (void)hipFree(d_K);
    (void)hipFree(d_V);
    (void)hipFree(d_output);

    ASSERT_FALSE(hasNaNOrInf(rocm_output.data(), out_size));
    ASSERT_FALSE(hasNaNOrInf(cpu_output.data(), out_size));

    double cosine = cosineSimilarity(rocm_output.data(), cpu_output.data(), out_size);
    double l2_error = relativeL2Error(rocm_output.data(), cpu_output.data(), out_size);
    double max_error = maxAbsError(rocm_output.data(), cpu_output.data(), out_size);

    printComparisonStats("FlashAttn2 FP32 Non-Causal", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.99) << "Cosine similarity too low";
    EXPECT_LE(l2_error, 0.05) << "L2 error too high";

    LOG_INFO("[FlashAttn2_FP32_NonCausal] PASSED");
}

// ============================================================================
// Additional Parity Tests (matching CUDA coverage)
// ============================================================================

TEST_F(Test__ROCmFlashAttentionParity, FlashAttn2_FP32_Large)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    // Large test case (longer sequence)
    constexpr int seq_len = 256;
    constexpr int n_heads = 14;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 64;
    const size_t q_size = seq_len * n_heads * head_dim;
    const size_t kv_size = seq_len * n_kv_heads * head_dim;
    const size_t out_size = seq_len * n_heads * head_dim;

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);
    std::vector<float> cpu_output(out_size, 0.0f);
    std::vector<float> rocm_output(out_size, 0.0f);

    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    bool cpu_success = cpu_kernel.compute(
        Q_data.data(), K_data.data(), V_data.data(), cpu_output.data(),
        seq_len, n_heads, n_kv_heads, head_dim,
        true, -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, -1);
    ASSERT_TRUE(cpu_success);

    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);
    bindAttentionStream(rocm_kernel);

    float *d_Q, *d_K, *d_V, *d_output;
    (void)hipMalloc(&d_Q, q_size * sizeof(float));
    (void)hipMalloc(&d_K, kv_size * sizeof(float));
    (void)hipMalloc(&d_V, kv_size * sizeof(float));
    (void)hipMalloc(&d_output, out_size * sizeof(float));

    (void)hipMemcpy(d_Q, Q_data.data(), q_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_K, K_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_V, V_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemset(d_output, 0, out_size * sizeof(float));

    bool rocm_success = rocm_kernel.compute(
        d_Q, d_K, d_V, d_output,
        seq_len, n_heads, n_kv_heads, head_dim,
        true, -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, 0);
    (void)hipDeviceSynchronize();

    ASSERT_TRUE(rocm_success);

    (void)hipMemcpy(rocm_output.data(), d_output, out_size * sizeof(float), hipMemcpyDeviceToHost);

    (void)hipFree(d_Q);
    (void)hipFree(d_K);
    (void)hipFree(d_V);
    (void)hipFree(d_output);

    ASSERT_FALSE(hasNaNOrInf(rocm_output.data(), out_size));

    double cosine = cosineSimilarity(rocm_output.data(), cpu_output.data(), out_size);
    double l2_error = relativeL2Error(rocm_output.data(), cpu_output.data(), out_size);
    double max_error = maxAbsError(rocm_output.data(), cpu_output.data(), out_size);

    printComparisonStats("FlashAttn2 FP32 Large", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.99);
    EXPECT_LE(l2_error, 0.05);

    LOG_INFO("[FlashAttn2_FP32_Large] PASSED");
}

TEST_F(Test__ROCmFlashAttentionParity, FlashAttn2_FP32_Qwen35LongPrefillSampledRows)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    constexpr int seq_len = 1024;
    constexpr int n_heads = 16;
    constexpr int n_kv_heads = 4;
    constexpr int head_dim = 256;
    constexpr int gqa_ratio = n_heads / n_kv_heads;
    const size_t q_size = static_cast<size_t>(seq_len) * n_heads * head_dim;
    const size_t kv_size = static_cast<size_t>(seq_len) * n_kv_heads * head_dim;
    const size_t out_size = q_size;

    // This mirrors the Qwen3.5 35B FA buffer geometry while keeping the CPU
    // oracle cheap by checking only representative causal rows.
    auto Q_data = randomFP32Scaled(q_size, 0.35f);
    auto K_data = randomFP32Scaled(kv_size, 0.35f);
    auto V_data = randomFP32Scaled(kv_size, 0.35f);
    std::vector<float> rocm_output(out_size, 0.0f);

    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);
    bindAttentionStream(rocm_kernel);

    float *d_Q = nullptr;
    float *d_K = nullptr;
    float *d_V = nullptr;
    float *d_output = nullptr;
    ASSERT_EQ(hipMalloc(&d_Q, q_size * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipMalloc(&d_K, kv_size * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipMalloc(&d_V, kv_size * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipMalloc(&d_output, out_size * sizeof(float)), hipSuccess);

    ASSERT_EQ(hipMemcpy(d_Q, Q_data.data(), q_size * sizeof(float), hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipMemcpy(d_K, K_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipMemcpy(d_V, V_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipMemset(d_output, 0, out_size * sizeof(float)), hipSuccess);

    const bool rocm_success = rocm_kernel.compute(
        d_Q, d_K, d_V, d_output,
        seq_len, n_heads, n_kv_heads, head_dim,
        true, -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, 0);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_TRUE(rocm_success);
    ASSERT_EQ(hipMemcpy(rocm_output.data(), d_output, out_size * sizeof(float), hipMemcpyDeviceToHost), hipSuccess);

    (void)hipFree(d_Q);
    (void)hipFree(d_K);
    (void)hipFree(d_V);
    (void)hipFree(d_output);

    ASSERT_FALSE(hasNaNOrInf(rocm_output.data(), out_size));

    auto computeReferenceRow = [&](int query_row, int head) -> std::vector<float>
    {
        std::vector<float> scores(static_cast<size_t>(query_row + 1));
        const int kv_head = head / gqa_ratio;
        const float *q = Q_data.data() +
                         (static_cast<size_t>(query_row) * n_heads + head) * head_dim;
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        float max_score = -std::numeric_limits<float>::infinity();

        // First pass: stable causal score maximum for this sampled row/head.
        for (int kv_pos = 0; kv_pos <= query_row; ++kv_pos)
        {
            const float *k = K_data.data() +
                             (static_cast<size_t>(kv_pos) * n_kv_heads + kv_head) * head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d)
            {
                dot += q[d] * k[d];
            }
            const float score = dot * scale;
            scores[static_cast<size_t>(kv_pos)] = score;
            max_score = std::max(max_score, score);
        }

        std::vector<float> ref(static_cast<size_t>(head_dim), 0.0f);
        double sum_exp = 0.0;

        // Second pass: normalize scores and accumulate the V-weighted row.
        for (int kv_pos = 0; kv_pos <= query_row; ++kv_pos)
        {
            const float weight = std::exp(scores[static_cast<size_t>(kv_pos)] - max_score);
            const float *v = V_data.data() +
                             (static_cast<size_t>(kv_pos) * n_kv_heads + kv_head) * head_dim;
            sum_exp += static_cast<double>(weight);
            for (int d = 0; d < head_dim; ++d)
            {
                ref[static_cast<size_t>(d)] += weight * v[d];
            }
        }

        const float inv_sum = static_cast<float>(1.0 / std::max(sum_exp, 1e-30));
        for (float &value : ref)
        {
            value *= inv_sum;
        }
        return ref;
    };

    const std::vector<int> sampled_rows = {0, 127, 511, 1023};
    double worst_cosine = 1.0;
    double worst_l2 = 0.0;
    double worst_max_error = 0.0;
    for (int row : sampled_rows)
    {
        for (int head = 0; head < n_heads; ++head)
        {
            const std::vector<float> ref = computeReferenceRow(row, head);
            const float *actual = rocm_output.data() +
                                  (static_cast<size_t>(row) * n_heads + head) * head_dim;
            const double cosine = cosineSimilarity(actual, ref.data(), ref.size());
            const double l2_error = relativeL2Error(actual, ref.data(), ref.size());
            const double max_error = maxAbsError(actual, ref.data(), ref.size());
            worst_cosine = std::min(worst_cosine, cosine);
            worst_l2 = std::max(worst_l2, l2_error);
            worst_max_error = std::max(worst_max_error, max_error);
        }
    }

    printComparisonStats("FlashAttn2 FP32 Qwen3.5 long prefill sampled rows",
                         worst_cosine, worst_l2, worst_max_error,
                         sampled_rows.size() * n_heads * head_dim);

    EXPECT_GE(worst_cosine, 0.999);
    EXPECT_LE(worst_l2, 0.01);
    EXPECT_LE(worst_max_error, 0.01);
}

TEST_F(Test__ROCmFlashAttentionParity, FlashAttn2_NativeFP16KV_Qwen35LongPrefillSampledRows)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    constexpr int seq_len = 1024;
    constexpr int n_heads = 16;
    constexpr int n_kv_heads = 4;
    constexpr int head_dim = 256;
    constexpr int gqa_ratio = n_heads / n_kv_heads;
    const size_t q_size = static_cast<size_t>(seq_len) * n_heads * head_dim;
    const size_t kv_size = static_cast<size_t>(seq_len) * n_kv_heads * head_dim;
    const size_t out_size = q_size;

    // Production ROCm prefill reads K/V back from the FP16 KV cache, so cover
    // the native FP16-KV dispatch separately from the all-FP32 path above.
    auto Q_data = randomFP32Scaled(q_size, 0.35f);
    auto K_data_fp32 = randomFP32Scaled(kv_size, 0.35f);
    auto V_data_fp32 = randomFP32Scaled(kv_size, 0.35f);
    std::vector<uint16_t> K_data_fp16(kv_size);
    std::vector<uint16_t> V_data_fp16(kv_size);
    quantizeToFP16(K_data_fp32.data(), K_data_fp16.data(), kv_size);
    quantizeToFP16(V_data_fp32.data(), V_data_fp16.data(), kv_size);

    std::vector<float> K_ref_fp32(kv_size);
    std::vector<float> V_ref_fp32(kv_size);
    dequantizeFP16(K_data_fp16.data(), K_ref_fp32.data(), kv_size);
    dequantizeFP16(V_data_fp16.data(), V_ref_fp32.data(), kv_size);

    auto q_tensor = std::make_shared<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), static_cast<size_t>(n_heads * head_dim)});
    auto k_tensor = std::make_shared<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), static_cast<size_t>(n_kv_heads * head_dim)},
        K_data_fp16);
    auto v_tensor = std::make_shared<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), static_cast<size_t>(n_kv_heads * head_dim)},
        V_data_fp16);
    auto output_tensor = std::make_shared<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), static_cast<size_t>(n_heads * head_dim)});
    std::copy(Q_data.begin(), Q_data.end(), q_tensor->mutable_data());

    const DeviceId gpu_device = DeviceId::rocm(0);
    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);
    llaminar2::test::ScopedGPUStream stream(gpu_device);
    rocm_kernel.setGPUStream(stream.get());

    ASSERT_TRUE(with_gpu_coherence(
        gpu_device,
        {q_tensor.get(), k_tensor.get(), v_tensor.get()},
        {output_tensor.get()},
        stream.get(),
        [&]
        {
            return rocm_kernel.compute_tensor(
                q_tensor.get(), k_tensor.get(), v_tensor.get(), output_tensor.get(),
                1, seq_len, seq_len, n_heads, n_kv_heads, head_dim,
                true, -1, nullptr, nullptr, &mpi_ctx_, 0);
        }));

    const float *rocm_output = output_tensor->data();
    ASSERT_NE(rocm_output, nullptr);
    ASSERT_FALSE(hasNaNOrInf(rocm_output, out_size));

    auto computeReferenceRow = [&](int query_row, int head) -> std::vector<float>
    {
        std::vector<float> scores(static_cast<size_t>(query_row + 1));
        const int kv_head = head / gqa_ratio;
        const float *q = Q_data.data() +
                         (static_cast<size_t>(query_row) * n_heads + head) * head_dim;
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        float max_score = -std::numeric_limits<float>::infinity();

        // Match the runtime path: FP32 Q, FP16-cache K/V dequantized to FP32,
        // causal attention over all preceding prompt positions.
        for (int kv_pos = 0; kv_pos <= query_row; ++kv_pos)
        {
            const float *k = K_ref_fp32.data() +
                             (static_cast<size_t>(kv_pos) * n_kv_heads + kv_head) * head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d)
            {
                dot += q[d] * k[d];
            }
            const float score = dot * scale;
            scores[static_cast<size_t>(kv_pos)] = score;
            max_score = std::max(max_score, score);
        }

        std::vector<float> ref(static_cast<size_t>(head_dim), 0.0f);
        double sum_exp = 0.0;
        for (int kv_pos = 0; kv_pos <= query_row; ++kv_pos)
        {
            const float weight = std::exp(scores[static_cast<size_t>(kv_pos)] - max_score);
            const float *v = V_ref_fp32.data() +
                             (static_cast<size_t>(kv_pos) * n_kv_heads + kv_head) * head_dim;
            sum_exp += static_cast<double>(weight);
            for (int d = 0; d < head_dim; ++d)
            {
                ref[static_cast<size_t>(d)] += weight * v[d];
            }
        }

        const float inv_sum = static_cast<float>(1.0 / std::max(sum_exp, 1e-30));
        for (float &value : ref)
        {
            value *= inv_sum;
        }
        return ref;
    };

    const std::vector<int> sampled_rows = {0, 127, 511, 1023};
    double worst_cosine = 1.0;
    double worst_l2 = 0.0;
    double worst_max_error = 0.0;
    for (int row : sampled_rows)
    {
        for (int head = 0; head < n_heads; ++head)
        {
            const std::vector<float> ref = computeReferenceRow(row, head);
            const float *actual = rocm_output +
                                  (static_cast<size_t>(row) * n_heads + head) * head_dim;
            const double cosine = cosineSimilarity(actual, ref.data(), ref.size());
            const double l2_error = relativeL2Error(actual, ref.data(), ref.size());
            const double max_error = maxAbsError(actual, ref.data(), ref.size());
            worst_cosine = std::min(worst_cosine, cosine);
            worst_l2 = std::max(worst_l2, l2_error);
            worst_max_error = std::max(worst_max_error, max_error);
        }
    }

    printComparisonStats("FlashAttn2 native FP16 KV Qwen3.5 long prefill sampled rows",
                         worst_cosine, worst_l2, worst_max_error,
                         sampled_rows.size() * n_heads * head_dim);

    EXPECT_GE(worst_cosine, 0.998);
    EXPECT_LE(worst_l2, 0.02);
    EXPECT_LE(worst_max_error, 0.03);
}

/**
 * @brief Prove request-batched ROCm prefill is byte-identical to isolated requests.
 *
 * The device-resident prefill implementation consumes request-major Q/K/V
 * spans with a fixed physical stride. A one-request test cannot detect an
 * incorrect request base: request zero remains valid while request one can
 * read inactive capacity or another cache bank.
 *
 * This regression uses the exact dense Qwen 3.6 attention geometry that exposed
 * the defect and sweeps every production prefill storage route.  Each request
 * contains different values and is compared against the same ROCm backend run
 * with batch size one.  Raw FP32 byte equality is required because changing the
 * request batch must not change the per-request forward pass.
 */
TEST_F(
    Test__ROCmFlashAttentionParity,
    FlashAttn2_RequestBatchedPrefillAllKVFormatsMatchesIsolatedRequestsByteExact)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    constexpr int batch_size = 2;
    constexpr int seq_len = 16;
    constexpr int n_heads = 24;
    constexpr int n_kv_heads = 4;
    constexpr int head_dim = 256;
    constexpr int q_width = n_heads * head_dim;
    constexpr int kv_width = n_kv_heads * head_dim;
    constexpr int total_rows = batch_size * seq_len;
    constexpr std::array<int, batch_size> request_lengths{seq_len, 11};
    const size_t q_elements = static_cast<size_t>(total_rows) * q_width;
    const size_t kv_elements = static_cast<size_t>(total_rows) * kv_width;
    const size_t request_output_elements =
        static_cast<size_t>(seq_len) * q_width;

    std::vector<float> q_data = randomFP32Scaled(q_elements, 0.25f);
    std::vector<float> k_data = randomFP32Scaled(kv_elements, 0.25f);
    std::vector<float> v_data = randomFP32Scaled(kv_elements, 0.25f);
    for (int row = request_lengths[1]; row < seq_len; ++row)
    {
        const size_t q_row =
            static_cast<size_t>(seq_len + row) * q_width;
        const size_t kv_row =
            static_cast<size_t>(seq_len + row) * kv_width;
        std::fill_n(
            q_data.begin() + static_cast<std::ptrdiff_t>(q_row),
            q_width,
            700.0f + static_cast<float>(row));
        std::fill_n(
            k_data.begin() + static_cast<std::ptrdiff_t>(kv_row),
            kv_width,
            -800.0f - static_cast<float>(row));
        std::fill_n(
            v_data.begin() + static_cast<std::ptrdiff_t>(kv_row),
            kv_width,
            900.0f + static_cast<float>(row));
    }
    const DeviceId gpu_device = DeviceId::rocm(0);
    llaminar2::test::ScopedGPUStream stream(gpu_device);

    auto makeFP32 = [](const std::vector<float> &values, int rows, int width)
        -> std::shared_ptr<TensorBase>
    {
        auto tensor = std::make_shared<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(rows),
                                static_cast<size_t>(width)});
        std::copy(values.begin(), values.end(), tensor->mutable_data());
        return tensor;
    };

    auto makeKV = [](
                      const std::vector<float> &values,
                      int rows,
                      int width,
                      ActivationPrecision precision)
        -> std::shared_ptr<TensorBase>
    {
        const std::vector<size_t> shape{
            static_cast<size_t>(rows), static_cast<size_t>(width)};
        switch (precision)
        {
        case ActivationPrecision::FP32:
        {
            auto tensor = std::make_shared<FP32Tensor>(shape);
            std::copy(values.begin(), values.end(), tensor->mutable_data());
            return tensor;
        }
        case ActivationPrecision::FP16:
        {
            std::vector<uint16_t> fp16(values.size());
            quantizeToFP16(values.data(), fp16.data(), values.size());
            return std::make_shared<FP16Tensor>(shape, std::move(fp16));
        }
        case ActivationPrecision::Q8_1:
            return Q8_1Tensor::quantize_from_fp32(values.data(), shape);
        default:
            return nullptr;
        }
    };

    const std::vector<ActivationPrecision> precisions{
        ActivationPrecision::FP32,
        ActivationPrecision::FP16,
        ActivationPrecision::Q8_1,
    };
    for (const ActivationPrecision precision : precisions)
    {
        const char *format_name =
            precision == ActivationPrecision::FP32
                ? "FP32"
                : (precision == ActivationPrecision::FP16 ? "FP16" : "Q8_1");
        SCOPED_TRACE(format_name);

        auto q_batch = makeFP32(q_data, total_rows, q_width);
        auto k_batch = makeKV(k_data, total_rows, kv_width, precision);
        auto v_batch = makeKV(v_data, total_rows, kv_width, precision);
        auto output_batch = std::make_shared<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(total_rows),
                                static_cast<size_t>(q_width)});
        ASSERT_NE(k_batch, nullptr);
        ASSERT_NE(v_batch, nullptr);

        llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32>
            batch_kernel(0);
        batch_kernel.setGPUStream(stream.get());
        ASSERT_TRUE(with_gpu_coherence(
            gpu_device,
            {q_batch.get(), k_batch.get(), v_batch.get()},
            {output_batch.get()},
            stream.get(),
            [&]
            {
                return batch_kernel.compute_tensor(
                    q_batch.get(), k_batch.get(), v_batch.get(),
                    output_batch.get(),
                    batch_size, seq_len, seq_len,
                    n_heads, n_kv_heads, head_dim,
                    /*causal=*/true, /*window_size=*/-1,
                    /*workspace_scores=*/nullptr,
                    /*workspace_mask=*/nullptr,
                    &mpi_ctx_, /*device_idx=*/0);
            }));

        for (int request = 0; request < batch_size; ++request)
        {
            const int request_seq_len = request_lengths[request];
            const size_t q_begin =
                static_cast<size_t>(request) * request_output_elements;
            const size_t kv_begin =
                static_cast<size_t>(request) *
                static_cast<size_t>(seq_len) * kv_width;
            const std::vector<float> q_request(
                q_data.begin() + static_cast<std::ptrdiff_t>(q_begin),
                q_data.begin() + static_cast<std::ptrdiff_t>(
                                     q_begin +
                                     static_cast<size_t>(request_seq_len) *
                                         q_width));
            const std::vector<float> k_request(
                k_data.begin() + static_cast<std::ptrdiff_t>(kv_begin),
                k_data.begin() + static_cast<std::ptrdiff_t>(
                                     kv_begin +
                                     static_cast<size_t>(request_seq_len) *
                                         kv_width));
            const std::vector<float> v_request(
                v_data.begin() + static_cast<std::ptrdiff_t>(kv_begin),
                v_data.begin() + static_cast<std::ptrdiff_t>(
                                     kv_begin +
                                     static_cast<size_t>(request_seq_len) *
                                         kv_width));

            auto q_single = makeFP32(q_request, request_seq_len, q_width);
            auto k_single = makeKV(
                k_request, request_seq_len, kv_width, precision);
            auto v_single = makeKV(
                v_request, request_seq_len, kv_width, precision);
            auto output_single = std::make_shared<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(request_seq_len),
                                    static_cast<size_t>(q_width)});
            ASSERT_NE(k_single, nullptr);
            ASSERT_NE(v_single, nullptr);

            llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32>
                single_kernel(0);
            single_kernel.setGPUStream(stream.get());
            ASSERT_TRUE(with_gpu_coherence(
                gpu_device,
                {q_single.get(), k_single.get(), v_single.get()},
                {output_single.get()},
                stream.get(),
                [&]
                {
                    return single_kernel.compute_tensor(
                        q_single.get(), k_single.get(), v_single.get(),
                        output_single.get(),
                        /*batch_size=*/1,
                        request_seq_len,
                        request_seq_len,
                        n_heads, n_kv_heads, head_dim,
                        /*causal=*/true, /*window_size=*/-1,
                        /*workspace_scores=*/nullptr,
                        /*workspace_mask=*/nullptr,
                        &mpi_ctx_, /*device_idx=*/0);
                }));

            ASSERT_TRUE(expectBitwiseEqualFP32Rows(
                output_batch->data() + q_begin,
                output_single->data(),
                static_cast<size_t>(request_seq_len) * q_width,
                std::string("ROCm request-batched prefill ") + format_name +
                    " request=" + std::to_string(request)));
        }
    }
}

/**
 * @brief Verify captured request-local cache growth against real serial cache publication.
 * @param prefix_lengths Independent request histories seeded into both cache authorities.
 * @param query_rows Verifier rows per request, including ordinary decode at M=1.
 * @param replays Number of consecutive launches of one immutable captured graph.
 *
 * Each cache format uses its actual projection-input contract. Both grouped and
 * scalar oracles append identical rows using decode-equivalent publication;
 * no obsolete CPU Q8 block layout stands in for the production quantized cache.
 * Capture is RAII-owned and prepared through the same public stage lifecycle.
 * After every replay, compare output bytes and each request's live converted
 * K/V bytes, excluding uninitialized capacity beyond its device-owned prefix.
 */
void Test__ROCmFlashAttentionParity::runCapturedRequestBatchCacheParity(
    const std::array<int, 2> &prefix_lengths, int query_rows, int replays)
{
    if (!hasROCm())
        GTEST_SKIP() << "ROCm not available";
    constexpr int requests = 2, heads = 4, kv_heads = 2, width = 64;
    constexpr int q_cols = heads * width, kv_cols = kv_heads * width;
    const int capacity = *std::max_element(prefix_lengths.begin(), prefix_lengths.end()) +
                         query_rows * replays + 8;
    const DeviceId device = DeviceId::rocm(0);
    const auto q_data = randomFP32Scaled(requests * query_rows * q_cols, 0.25f);
    auto k_step = randomFP32Scaled(requests * query_rows * kv_cols, 0.25f);
    auto v_step = randomFP32Scaled(requests * query_rows * kv_cols, 0.25f);
    for (int i = query_rows * kv_cols; i < requests * query_rows * kv_cols; ++i)
    {
        k_step[i] += 0.375f;
        v_step[i] -= 0.625f;
    }

    for (const auto format : {ActivationPrecision::FP32, ActivationPrecision::FP16,
                              ActivationPrecision::BF16, ActivationPrecision::Q8_1,
                              ActivationPrecision::TQ4, ActivationPrecision::TQ8})
    {
        SCOPED_TRACE(activationPrecisionToString(format));
        test::ScopedGPUStream stream_owner(device);
        const auto stream = static_cast<hipStream_t>(stream_owner.get());
        auto &transfer = TransferEngine::instance();
        const bool rotated = format == ActivationPrecision::TQ4 || format == ActivationPrecision::TQ8;
        std::unique_ptr<TurboQuantContext> rotation;
        if (rotated)
            rotation = std::make_unique<TurboQuantContext>(width, 42, 42);

        /** @brief Construct the actual native or FP32-input cache publisher payload. */
        const auto source = [&](const float *data, int rows, int cols)
            -> std::shared_ptr<TensorBase>
        {
            const std::vector<size_t> shape{static_cast<size_t>(rows), static_cast<size_t>(cols)};
            const size_t count = static_cast<size_t>(rows) * cols;
            if (format == ActivationPrecision::FP16)
            {
                std::vector<uint16_t> values(count);
                quantizeToFP16(data, values.data(), count);
                return std::make_shared<FP16Tensor>(shape, values);
            }
            if (format == ActivationPrecision::BF16)
            {
                auto result = std::make_shared<BF16Tensor>(shape);
                result->from_fp32(data, count);
                return result;
            }
            auto result = std::make_shared<FP32Tensor>(shape);
            std::copy_n(data, count, result->mutable_data());
            return result;
        };

        llaminar::v2::kernels::KVCacheConfig config;
        config.precision = format;
        config.device = device;
        config.num_layers = 1;
        config.batch_size = requests;
        config.max_seq_len = capacity;
        config.n_kv_heads = kv_heads;
        config.head_dim = width;
        config.turboquant_ctx = rotation.get();
        auto cache = llaminar::v2::kernels::KernelFactory::createKVCache(config);
        auto oracle = llaminar::v2::kernels::KernelFactory::createKVCache(config);
        ASSERT_NE(cache, nullptr);
        ASSERT_NE(oracle, nullptr);
        auto cache_workspace = bindKVCacheWorkspace(*cache, capacity, requests, width);
        auto oracle_workspace = bindKVCacheWorkspace(*oracle, capacity, requests, width);
        ASSERT_NE(cache_workspace, nullptr);
        ASSERT_NE(oracle_workspace, nullptr);
        for (int request = 0; request < requests; ++request)
        {
            const int prefix = prefix_lengths[request];
            if (prefix == 0)
                continue;
            auto k = randomFP32Scaled(prefix * kv_cols, 0.25f);
            auto v = randomFP32Scaled(prefix * kv_cols, 0.25f);
            auto kt = source(k.data(), prefix, kv_cols);
            auto vt = source(v.data(), prefix, kv_cols);
            ASSERT_TRUE(transfer.uploadFull(kt.get(), device, stream).success);
            ASSERT_TRUE(transfer.uploadFull(vt.get(), device, stream).success);
            ASSERT_TRUE(cache->appendWithStream(0, request, kt.get(), vt.get(), prefix, stream));
            ASSERT_TRUE(oracle->appendWithStream(0, request, kt.get(), vt.get(), prefix, stream));
            ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
        }

        FP32Tensor q({static_cast<size_t>(requests * query_rows), size_t{q_cols}});
        FP32Tensor output({static_cast<size_t>(requests * query_rows), size_t{q_cols}});
        FP32Tensor serial_output({size_t{1}, size_t{q_cols}});
        std::copy(q_data.begin(), q_data.end(), q.mutable_data());
        auto k = source(k_step.data(), requests * query_rows, kv_cols);
        auto v = source(v_step.data(), requests * query_rows, kv_cols);
        for (TensorBase *tensor : std::array<TensorBase *, 5>{&q, &output, &serial_output, k.get(), v.get()})
            ASSERT_TRUE(transfer.uploadFull(tensor, device, stream).success);

        KVCacheAppendStage::Params append;
        append.device_id = device;
        append.K = k.get();
        append.V = v.get();
        append.kv_cache = cache.get();
        append.layer_idx = 0;
        append.seq_idx = 0;
        append.num_tokens = requests * query_rows;
        append.batch_size = requests;
        append.seq_len = query_rows;
        append.head_dim = width;
        append.turboquant_ctx = rotation.get();
        append.append_semantics = KVCacheAppendSemantics::DecodeEquivalentVerifier;
        KVCacheAppendStage append_stage(append);
        AttentionComputeStage::Params params;
        params.device_id = device;
        params.mpi_ctx = &mpi_ctx_;
        params.Q = &q;
        params.K = k.get();
        params.V = v.get();
        params.output = &output;
        params.batch_size = requests;
        params.seq_len = query_rows;
        params.kv_len = capacity;
        params.n_heads = heads;
        params.n_kv_heads = kv_heads;
        params.head_dim = width;
        params.causal = true;
        params.auto_detect_mode = true;
        params.kv_cache = cache.get();
        params.layer_idx = 0;
        params.turboquant_ctx = rotation.get();
        params.execution_policy.key_cache = {
            .encoding = attention::AttentionKeyCacheEncoding::PreRotaryDeviceTransform,
            .rope_theta = 10000000.0f,
            .partial_rotary_factor = 0.25f};
        AttentionComputeStage attention_stage(params);
        append_stage.setGPUStream(stream);
        attention_stage.setGPUStream(stream);
        auto requirements = attention_stage.getWorkspaceRequirements(requests * query_rows, heads, width);
        DeviceWorkspaceManager attention_workspace(device, requirements.total_bytes_with_alignment() + 4096);
        ASSERT_TRUE(attention_workspace.allocate(requirements));
        attention_stage.bindWorkspace(&attention_workspace);
        append_stage.updateDynamicParams(0, query_rows);
        attention_stage.updateDynamicParams(*std::max_element(prefix_lengths.begin(), prefix_lengths.end()), query_rows);
        ASSERT_TRUE(append_stage.prepareGraphLaunch(nullptr, stream));
        ASSERT_TRUE(attention_stage.prepareGraphLaunch(nullptr, stream));
        for (ITensor *tensor : std::array<ITensor *, 3>{&q, k.get(), v.get()})
            TransferEngine::requireDeviceInput(tensor, device, stream);
        ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

        HIPGraphCapture graph(stream, device.rocm_ordinal());
        {
            ScopedBackendGraphCapture capture(graph, "Request-local append and attention");
            ASSERT_TRUE(capture.begin());
            const bool ok = append_stage.execute(nullptr) && attention_stage.execute(nullptr);
            capture.finish();
            ASSERT_TRUE(ok);
        }
        ASSERT_TRUE(graph.instantiate());
        llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> scalar(0);
        scalar.setGPUStream(stream);
        auto scalar_requirements = scalar.getWorkspaceRequirements(1, heads, width);
        DeviceWorkspaceManager scalar_workspace(device, scalar_requirements.total_bytes_with_alignment() + 4096);
        ASSERT_TRUE(scalar_workspace.allocate(scalar_requirements));
        scalar.bindWorkspace(&scalar_workspace);
        IKVCache::KVReadParams read;
        read.rope_theta = 10000000.0f;
        read.n_kv_heads = kv_heads;
        read.head_dim = width;
        read.rope_dim = width / 4;
        read.position_start = 0;
        read.gpu_stream = stream;

        for (int replay = 0; replay < replays; ++replay)
        {
            SCOPED_TRACE("replay=" + std::to_string(replay));
            ASSERT_TRUE(graph.launch());
            ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
            std::vector<float> actual(q_data.size());
            ASSERT_EQ(hipMemcpyAsync(actual.data(), output.gpu_data_ptr(), actual.size() * sizeof(float),
                                     hipMemcpyDeviceToHost, stream), hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
            for (int request = 0; request < requests; ++request)
            {
                EXPECT_EQ(cache->get_cached_tokens(0, request),
                          prefix_lengths[request] + (replay + 1) * query_rows);
                for (int row = 0; row < query_rows; ++row)
                {
                    const int index = request * query_rows + row;
                    auto kr = source(k_step.data() + index * kv_cols, 1, kv_cols);
                    auto vr = source(v_step.data() + index * kv_cols, 1, kv_cols);
                    ASSERT_TRUE(transfer.uploadFull(kr.get(), device, stream).success);
                    ASSERT_TRUE(transfer.uploadFull(vr.get(), device, stream).success);
                    ASSERT_TRUE(oracle->appendVerifierRowsDecodeEquivalent(0, request, kr.get(), vr.get(), 1, stream));
                    ITensor *cache_k = nullptr, *cache_v = nullptr;
                    ASSERT_TRUE(oracle->get_kv_batched_converted_device_view(
                        0, request, 1, ActivationPrecision::FP16, &cache_k, &cache_v, read));
                    GpuTensorView q_row(static_cast<float *>(q.gpu_data_ptr()) + index * q_cols,
                                        1, q_cols, TensorType::FP32, device);
                    const int live = prefix_lengths[request] + replay * query_rows + row + 1;
                    ASSERT_TRUE(scalar.prepareDynamicAttnParams(live, live - 1, 1, stream));
                    ASSERT_TRUE(scalar.compute_tensor(&q_row, cache_k, cache_v, &serial_output,
                        1, 1, live, heads, kv_heads, width, true, -1, nullptr, nullptr, &mpi_ctx_, 0));
                    std::array<float, q_cols> expected;
                    ASSERT_EQ(hipMemcpyAsync(expected.data(), serial_output.gpu_data_ptr(), sizeof(expected),
                                            hipMemcpyDeviceToHost, stream), hipSuccess);
                    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
                    ASSERT_TRUE(expectBitwiseEqualFP32Rows(
                        actual.data() + index * q_cols, expected.data(), q_cols,
                        "request=" + std::to_string(request) + " row=" + std::to_string(row)));
                }
            }

            // Compare the actual consumer view, not a superseded host quantizer.
            ITensor *actual_k = nullptr, *actual_v = nullptr, *expected_k = nullptr, *expected_v = nullptr;
            ASSERT_TRUE(cache->get_kv_batched_converted_device_view(
                0, 0, requests, ActivationPrecision::FP16, &actual_k, &actual_v, read));
            ASSERT_TRUE(oracle->get_kv_batched_converted_device_view(
                0, 0, requests, ActivationPrecision::FP16, &expected_k, &expected_v, read));
            for (const auto pair : {std::pair{actual_k, expected_k}, std::pair{actual_v, expected_v}})
            {
                ASSERT_EQ(pair.first->shape(), pair.second->shape());
                ASSERT_EQ(pair.first->shape()[0], static_cast<size_t>(requests * capacity));
                const size_t stride = static_cast<size_t>(capacity) * kv_cols * sizeof(uint16_t);
                for (int request = 0; request < requests; ++request)
                {
                    const size_t bytes = static_cast<size_t>(prefix_lengths[request] +
                                         (replay + 1) * query_rows) * kv_cols * sizeof(uint16_t);
                    std::vector<uint8_t> actual_bytes(bytes), expected_bytes(bytes);
                    ASSERT_EQ(hipMemcpyAsync(actual_bytes.data(),
                        static_cast<const uint8_t *>(pair.first->gpu_data_ptr()) + request * stride,
                        bytes, hipMemcpyDeviceToHost, stream), hipSuccess);
                    ASSERT_EQ(hipMemcpyAsync(expected_bytes.data(),
                        static_cast<const uint8_t *>(pair.second->gpu_data_ptr()) + request * stride,
                        bytes, hipMemcpyDeviceToHost, stream), hipSuccess);
                    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
                    EXPECT_EQ(actual_bytes, expected_bytes) << "request=" << request;
                }
            }
        }
    }
}

/** @brief Two retained replays grow independent request caches across all six formats. */
TEST_F(Test__ROCmFlashAttentionParity,
       CapturedGrowingRequestBatchAllNativeKVFormatsMatchesSerialDecodeRows)
{
    runCapturedRequestBatchCacheParity({0, 0}, 8, 2);
}

/** @brief Unequal long/short histories preserve each request's serial decode partition. */
TEST_F(Test__ROCmFlashAttentionParity,
       CapturedVariableLengthRequestBatchAllNativeKVFormatsDecodeMatchesSerialByteExact)
{
    runCapturedRequestBatchCacheParity({512, 93}, 1, 2);
}

TEST_F(Test__ROCmFlashAttentionParity, FlashAttn2_NativeFP16KV_Qwen2ScaleStress)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    constexpr int seq_len = 64;
    constexpr int n_heads = 14;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 64;
    constexpr float scale = 4.0f;

    const size_t q_size = static_cast<size_t>(seq_len) * n_heads * head_dim;
    const size_t kv_size = static_cast<size_t>(seq_len) * n_kv_heads * head_dim;
    const size_t out_size = q_size;

    auto Q_data = randomFP32Scaled(q_size, scale);
    auto K_data_fp32 = randomFP32Scaled(kv_size, scale);
    auto V_data_fp32 = randomFP32Scaled(kv_size, scale);

    std::vector<uint16_t> K_data_fp16(kv_size);
    std::vector<uint16_t> V_data_fp16(kv_size);
    quantizeToFP16(K_data_fp32.data(), K_data_fp16.data(), kv_size);
    quantizeToFP16(V_data_fp32.data(), V_data_fp16.data(), kv_size);

    std::vector<float> K_ref_fp32(kv_size);
    std::vector<float> V_ref_fp32(kv_size);
    dequantizeFP16(K_data_fp16.data(), K_ref_fp32.data(), kv_size);
    dequantizeFP16(V_data_fp16.data(), V_ref_fp32.data(), kv_size);

    std::vector<float> cpu_output(out_size, 0.0f);
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    ASSERT_TRUE(cpu_kernel.compute(
        Q_data.data(), K_ref_fp32.data(), V_ref_fp32.data(), cpu_output.data(),
        seq_len, n_heads, n_kv_heads, head_dim,
        true, -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, -1));

    auto q_tensor = std::make_shared<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), static_cast<size_t>(n_heads * head_dim)});
    auto k_tensor = std::make_shared<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), static_cast<size_t>(n_kv_heads * head_dim)},
        K_data_fp16);
    auto v_tensor = std::make_shared<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), static_cast<size_t>(n_kv_heads * head_dim)},
        V_data_fp16);
    auto output_tensor = std::make_shared<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), static_cast<size_t>(n_heads * head_dim)});
    std::copy(Q_data.begin(), Q_data.end(), q_tensor->mutable_data());

    const DeviceId gpu_device = DeviceId::rocm(0);
    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);
    llaminar2::test::ScopedGPUStream stream(gpu_device);
    rocm_kernel.setGPUStream(stream.get());

    ASSERT_TRUE(with_gpu_coherence(
        gpu_device,
        {q_tensor.get(), k_tensor.get(), v_tensor.get()},
        {output_tensor.get()},
        stream.get(),
        [&]
        {
            return rocm_kernel.compute_tensor(
                q_tensor.get(), k_tensor.get(), v_tensor.get(), output_tensor.get(),
                1, seq_len, seq_len, n_heads, n_kv_heads, head_dim,
                true, -1, nullptr, nullptr, &mpi_ctx_, 0);
        }));

    const float *rocm_output = output_tensor->data();
    ASSERT_NE(rocm_output, nullptr);
    ASSERT_FALSE(hasNaNOrInf(rocm_output, out_size));

    const double cosine = cosineSimilarity(rocm_output, cpu_output.data(), out_size);
    const double l2_error = relativeL2Error(rocm_output, cpu_output.data(), out_size);
    const double max_error = maxAbsError(rocm_output, cpu_output.data(), out_size);

    printComparisonStats("FlashAttn2 native FP16 KV Qwen2 scale-stress", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.99);
    EXPECT_LE(l2_error, 0.05);
}

TEST_F(Test__ROCmFlashAttentionParity, FlashAttn2_NativeQ81KV_Qwen2ScaleStress)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    constexpr int seq_len = 64;
    constexpr int n_heads = 14;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 64;
    constexpr float scale = 4.0f;

    const size_t q_size = static_cast<size_t>(seq_len) * n_heads * head_dim;
    const size_t kv_size = static_cast<size_t>(seq_len) * n_kv_heads * head_dim;
    const size_t out_size = q_size;

    auto Q_data = randomFP32Scaled(q_size, scale);
    auto K_data_fp32 = randomFP32Scaled(kv_size, scale);
    auto V_data_fp32 = randomFP32Scaled(kv_size, scale);

    auto k_tensor = Q8_1Tensor::quantize_from_fp32(
        K_data_fp32.data(), {static_cast<size_t>(seq_len), static_cast<size_t>(n_kv_heads * head_dim)});
    auto v_tensor = Q8_1Tensor::quantize_from_fp32(
        V_data_fp32.data(), {static_cast<size_t>(seq_len), static_cast<size_t>(n_kv_heads * head_dim)});
    ASSERT_NE(k_tensor, nullptr);
    ASSERT_NE(v_tensor, nullptr);

    const float *K_ref_fp32 = k_tensor->fp32_data();
    const float *V_ref_fp32 = v_tensor->fp32_data();
    ASSERT_NE(K_ref_fp32, nullptr);
    ASSERT_NE(V_ref_fp32, nullptr);

    std::vector<float> cpu_output(out_size, 0.0f);
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    ASSERT_TRUE(cpu_kernel.compute(
        Q_data.data(), K_ref_fp32, V_ref_fp32, cpu_output.data(),
        seq_len, n_heads, n_kv_heads, head_dim,
        true, -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, -1));

    auto q_tensor = std::make_shared<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), static_cast<size_t>(n_heads * head_dim)});
    auto output_tensor = std::make_shared<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), static_cast<size_t>(n_heads * head_dim)});
    std::copy(Q_data.begin(), Q_data.end(), q_tensor->mutable_data());

    const DeviceId gpu_device = DeviceId::rocm(0);
    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);
    llaminar2::test::ScopedGPUStream stream(gpu_device);
    rocm_kernel.setGPUStream(stream.get());

    ASSERT_TRUE(with_gpu_coherence(
        gpu_device,
        {q_tensor.get(), k_tensor.get(), v_tensor.get()},
        {output_tensor.get()},
        stream.get(),
        [&]
        {
            return rocm_kernel.compute_tensor(
                q_tensor.get(), k_tensor.get(), v_tensor.get(), output_tensor.get(),
                1, seq_len, seq_len, n_heads, n_kv_heads, head_dim,
                true, -1, nullptr, nullptr, &mpi_ctx_, 0);
        }));

    const float *rocm_output = output_tensor->data();
    ASSERT_NE(rocm_output, nullptr);
    ASSERT_FALSE(hasNaNOrInf(rocm_output, out_size));

    const double cosine = cosineSimilarity(rocm_output, cpu_output.data(), out_size);
    const double l2_error = relativeL2Error(rocm_output, cpu_output.data(), out_size);
    const double max_error = maxAbsError(rocm_output, cpu_output.data(), out_size);

    printComparisonStats("FlashAttn2 native Q8_1 KV Qwen2 scale-stress", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.99);
    EXPECT_LE(l2_error, 0.05);
}

namespace
{
    /**
     * @brief Create the fixture source only after ordinary physical admission.
     * @param context Real source context whose WeightManager retains the sole authority.
     * @param device Exact CPU/GPU source participant.
     * @param stage Actual half-open interval and terminal role consumed by the factory.
     * @return Source runner with only the three inspected layer-three snapshots selected.
     */
    std::unique_ptr<IInferenceRunner> createAdmittedAttentionSource(
        const std::shared_ptr<ModelContext> &context, DeviceId device,
        const FactoryPPStageConfig &stage)
    {
        const auto profile = ModelMemoryProfile::fromLoader(context->concreteLoader());
        const auto observed = gatherClusterInventory(nullptr);
        if (!observed || observed->ranks.empty())
            throw std::runtime_error("Attention fixture has no production rank hardware observation");
        // This direct factory fixture does not enter public MPI startup. Admit
        // the observed CPU NUMA domain explicitly before any source workspace
        // binds; GPU sources retain the same host-side startup authority.
        initCPUBackend(observed->ranks.front().cpu.numa_node);
        RankExecutionPlan plan;
        plan.rank = observed->ranks.front().rank;
        plan.first_layer = stage.first_layer;
        plan.last_layer = stage.last_layer - 1;
        plan.has_embedding = stage.has_embedding;
        plan.has_lm_head = stage.has_lm_head;
        plan.primary_device = GlobalDeviceAddress::fromLocalDeviceId(device);
        auto runtime = InferenceRunnerConfig::fromRuntime(plan.runtime);
        // Keep the factory's original default request/context configuration;
        // planning and materialization consume this same runtime projection.
        std::optional<GPUWeightLoadMemoryGeometry> upload;
        std::optional<std::vector<int>> buckets;
        if (device.is_gpu())
        {
            if (!debugEnv().execution.gpu_graphs)
                throw std::runtime_error("Attention source requires the production captured GPU program");
            upload = resolveGPUWeightLoadMemoryGeometry(maximumGGUFTensorPayloadBytes(context->model()),
                configuredGPUWeightLoadMemoryPolicy());
            if (debugEnv().execution.prefill_graph_buckets)
                buckets = debugEnv().execution.prefill_graph_bucket_sizes;
        }
        auto authority = llaminar2::test::rocm_attention_fixture::admit(
            profile, plan, observed->ranks.front(), upload, buckets);
        context->concreteWeightManager()->installPhysicalMemoryAuthority(authority);
        auto runner = createPPStageRunner(context, device, stage, runtime);
        if (!runner)
            throw std::runtime_error("Admitted attention source factory returned no runner");
        runner->setSnapshotCaptureFilter(llaminar2::test::rocm_attention_fixture::snapshotFilter());
        if (device.is_gpu())
        {
            // Snapshot topology must exist before the canonical serving-family
            // setup collects descriptors and binds each captured manifest. A
            // first forward is request replay, not a substitute for that setup.
            runner->enableSnapshotCapture();
            const auto &execution = debugEnv().execution;
            const int admitted_rows = runtime.activation_seq_len > 0
                ? runtime.activation_seq_len
                : resolveActivationBufferSeqLen(runtime.max_seq_len, device);
            const ServingGraphFamilyMaterializationPlan family{
                .prefill_bucket_rows = rawPrefillGraphBucketsForResidentCapacity(
                    execution.prefill_graph_bucket_sizes, admitted_rows, execution.prefill_graph_min_seq),
                .prefill_pad_token_id = execution.prefill_graph_pad_token_id,
                .main_decode_graph = ServingMainDecodeGraphKind::HistoryBearingSerial};
            if (!family.valid() || !runner->materializeServingGraphFamilyWithoutLaunch(family))
                throw std::runtime_error("Attention source could not materialize its admitted captured snapshot family");
        }
        return runner;
    }
}

TEST_F(Test__ROCmFlashAttentionParity, FlashAttn2_RealQwen2Layer3ContextParity)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    std::ifstream model_file(TEST_MODEL_PATH);
    if (!model_file.good())
    {
        GTEST_SKIP() << "Test model not found: " << TEST_MODEL_PATH;
    }

    auto prefix_ctx = ModelContext::createForPPStage(TEST_MODEL_PATH, 0, 4, true, false);
    ASSERT_NE(prefix_ctx, nullptr);

    FactoryPPStageConfig config;
    config.first_layer = 0;
    config.last_layer = 4;
    config.has_embedding = true;
    config.has_lm_head = false;
    ASSERT_TRUE(config.isValid());

    auto cpu_runner = createAdmittedAttentionSource(prefix_ctx, DeviceId::cpu(), config);
    ASSERT_NE(cpu_runner, nullptr);
    cpu_runner->enableSnapshotCapture();

    constexpr int seq_len = 64;
    constexpr int n_heads = 14;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 64;
    const size_t q_size = static_cast<size_t>(seq_len) * n_heads * head_dim;
    const size_t kv_size = static_cast<size_t>(seq_len) * n_kv_heads * head_dim;

    std::vector<int> tokens(seq_len);
    for (int i = 0; i < seq_len; ++i)
    {
        tokens[i] = i % 1024;
    }
    ASSERT_TRUE(cpu_runner->forward(tokens.data(), seq_len));

    auto getSnapshotVector = [&](const std::string &key, size_t expected_size) -> std::vector<float>
    {
        size_t size = 0;
        const float *data = cpu_runner->getSnapshot(key, size);
        EXPECT_NE(data, nullptr) << "Missing snapshot: " << key;
        EXPECT_EQ(size, expected_size) << "Unexpected snapshot size for " << key;
        if (!data || size != expected_size)
        {
            return {};
        }
        return std::vector<float>(data, data + size);
    };

    const std::vector<float> q_data = getSnapshotVector("layer3_Q_ROPE", q_size);
    const std::vector<float> k_data = getSnapshotVector("layer3_K_ROPE", kv_size);
    const std::vector<float> v_data = getSnapshotVector("layer3_V_PROJECTION", kv_size);
    ASSERT_EQ(q_data.size(), q_size);
    ASSERT_EQ(k_data.size(), kv_size);
    ASSERT_EQ(v_data.size(), kv_size);

    std::vector<float> cpu_output(q_size, 0.0f);
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    ASSERT_TRUE(cpu_kernel.compute(
        q_data.data(), k_data.data(), v_data.data(), cpu_output.data(),
        seq_len, n_heads, n_kv_heads, head_dim,
        true, -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, -1));

    auto q_tensor = std::make_shared<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), static_cast<size_t>(n_heads * head_dim)});
    auto k_tensor = std::make_shared<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), static_cast<size_t>(n_kv_heads * head_dim)});
    auto v_tensor = std::make_shared<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), static_cast<size_t>(n_kv_heads * head_dim)});
    auto output_tensor = std::make_shared<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), static_cast<size_t>(n_heads * head_dim)});
    std::copy(q_data.begin(), q_data.end(), q_tensor->mutable_data());
    std::copy(k_data.begin(), k_data.end(), k_tensor->mutable_data());
    std::copy(v_data.begin(), v_data.end(), v_tensor->mutable_data());

    const DeviceId gpu_device = DeviceId::rocm(0);
    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);
    llaminar2::test::ScopedGPUStream stream(gpu_device);
    rocm_kernel.setGPUStream(stream.get());

    ASSERT_TRUE(with_gpu_coherence(
        gpu_device,
        {q_tensor.get(), k_tensor.get(), v_tensor.get()},
        {output_tensor.get()},
        stream.get(),
        [&]
        {
            return rocm_kernel.compute_tensor(
                q_tensor.get(), k_tensor.get(), v_tensor.get(), output_tensor.get(),
                1, seq_len, seq_len, n_heads, n_kv_heads, head_dim,
                true, -1, nullptr, nullptr, &mpi_ctx_, 0);
        }));

    const float *rocm_output = output_tensor->data();
    ASSERT_NE(rocm_output, nullptr);
    ASSERT_FALSE(hasNaNOrInf(rocm_output, q_size));

    const double cosine = cosineSimilarity(rocm_output, cpu_output.data(), q_size);
    const double l2_error = relativeL2Error(rocm_output, cpu_output.data(), q_size);
    const double max_error = maxAbsError(rocm_output, cpu_output.data(), q_size);

    printComparisonStats("FlashAttn2 real Qwen2 layer3 context", cosine, l2_error, max_error, q_size);

    EXPECT_GE(cosine, 0.99)
        << "ROCm FlashAttention diverges on real layer-3 Qwen2 attention inputs";
    EXPECT_LE(l2_error, 0.05)
        << "ROCm FlashAttention L2 error too high on real layer-3 Qwen2 attention inputs";
}

TEST_F(Test__ROCmFlashAttentionParity, FlashAttn2_RealQwen2Layer3InputSensitivity)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    std::ifstream model_file(TEST_MODEL_PATH);
    if (!model_file.good())
    {
        GTEST_SKIP() << "Test model not found: " << TEST_MODEL_PATH;
    }

    /*
     * CPU PP fragments legally publish their terminal hidden state, so the CPU
     * snapshot source stops after layer four and does not introduce an LM-head
     * GEMV dependency. The GPU source is a genuine full-model terminal graph:
     * ordinary production admission binds terminal weight ownership to the real
     * model's final layer. An artificial early prefix plus LM head would describe
     * a different ownership topology. Both execute the identical first four
     * layers, and only their original layer-three Q/K/V snapshots are compared.
     */
    auto cpu_stage_ctx =
        ModelContext::createForPPStage(
            TEST_MODEL_PATH,
            /*first_layer=*/0,
            /*last_layer=*/4,
            /*has_embedding=*/true,
            /*has_lm_head=*/false);
    ASSERT_NE(cpu_stage_ctx, nullptr);
    const int model_layers = static_cast<int>(cpu_stage_ctx->concreteLoader().blockCount());
    auto rocm_stage_ctx =
        ModelContext::createForPPStage(
            TEST_MODEL_PATH,
            /*first_layer=*/0,
            /*last_layer=*/model_layers,
            /*has_embedding=*/true,
            /*has_lm_head=*/true);
    ASSERT_NE(cpu_stage_ctx, nullptr);
    ASSERT_NE(rocm_stage_ctx, nullptr);

    FactoryPPStageConfig cpu_config;
    cpu_config.first_layer = 0;
    cpu_config.last_layer = 4;
    cpu_config.has_embedding = true;
    cpu_config.has_lm_head = false;
    ASSERT_TRUE(cpu_config.isValid());

    FactoryPPStageConfig rocm_config = cpu_config;
    rocm_config.last_layer = model_layers;
    rocm_config.has_lm_head = true;
    ASSERT_TRUE(rocm_config.isValid());

    auto cpu_runner =
        createAdmittedAttentionSource(cpu_stage_ctx, DeviceId::cpu(), cpu_config);
    auto rocm_runner =
        createAdmittedAttentionSource(rocm_stage_ctx, DeviceId::rocm(0), rocm_config);
    ASSERT_NE(cpu_runner, nullptr);
    ASSERT_NE(rocm_runner, nullptr);

    cpu_runner->enableSnapshotCapture();
    rocm_runner->enableSnapshotCapture();

    constexpr int seq_len = 64;
    constexpr int n_heads = 14;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 64;
    const size_t q_size = static_cast<size_t>(seq_len) * n_heads * head_dim;
    const size_t kv_size = static_cast<size_t>(seq_len) * n_kv_heads * head_dim;

    std::vector<int> tokens(seq_len);
    for (int i = 0; i < seq_len; ++i)
    {
        tokens[i] = i % 1024;
    }
    ASSERT_TRUE(cpu_runner->forward(tokens.data(), seq_len));
    ASSERT_TRUE(rocm_runner->forward(tokens.data(), seq_len));

    auto getSnapshotVector = [&](IInferenceRunner *runner, const std::string &key, size_t expected_size) -> std::vector<float>
    {
        size_t size = 0;
        const float *data = runner->getSnapshot(key, size);
        EXPECT_NE(data, nullptr) << "Missing snapshot: " << key;
        EXPECT_EQ(size, expected_size) << "Unexpected snapshot size for " << key;
        if (!data || size != expected_size)
        {
            return {};
        }
        return std::vector<float>(data, data + size);
    };

    const std::vector<float> cpu_q = getSnapshotVector(cpu_runner.get(), "layer3_Q_ROPE", q_size);
    const std::vector<float> cpu_k = getSnapshotVector(cpu_runner.get(), "layer3_K_ROPE", kv_size);
    const std::vector<float> cpu_v = getSnapshotVector(cpu_runner.get(), "layer3_V_PROJECTION", kv_size);
    const std::vector<float> rocm_q = getSnapshotVector(rocm_runner.get(), "layer3_Q_ROPE", q_size);
    const std::vector<float> rocm_k = getSnapshotVector(rocm_runner.get(), "layer3_K_ROPE", kv_size);
    const std::vector<float> rocm_v = getSnapshotVector(rocm_runner.get(), "layer3_V_PROJECTION", kv_size);

    ASSERT_EQ(cpu_q.size(), q_size);
    ASSERT_EQ(cpu_k.size(), kv_size);
    ASSERT_EQ(cpu_v.size(), kv_size);
    ASSERT_EQ(rocm_q.size(), q_size);
    ASSERT_EQ(rocm_k.size(), kv_size);
    ASSERT_EQ(rocm_v.size(), kv_size);

    auto runCpuAttention = [&](const std::vector<float> &q,
                               const std::vector<float> &k,
                               const std::vector<float> &v) -> std::vector<float>
    {
        std::vector<float> output(q_size, 0.0f);
        CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
        EXPECT_TRUE(cpu_kernel.compute(
            q.data(), k.data(), v.data(), output.data(),
            seq_len, n_heads, n_kv_heads, head_dim,
            true, -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, -1));
        return output;
    };

    const std::vector<float> ref_output = runCpuAttention(cpu_q, cpu_k, cpu_v);
    const std::vector<float> rocm_input_output = runCpuAttention(rocm_q, rocm_k, rocm_v);
    const std::vector<float> q_only_output = runCpuAttention(rocm_q, cpu_k, cpu_v);
    const std::vector<float> k_only_output = runCpuAttention(cpu_q, rocm_k, cpu_v);
    const std::vector<float> v_only_output = runCpuAttention(cpu_q, cpu_k, rocm_v);

    const double all_inputs_cos = cosineSimilarity(rocm_input_output.data(), ref_output.data(), q_size);
    const double q_only_cos = cosineSimilarity(q_only_output.data(), ref_output.data(), q_size);
    const double k_only_cos = cosineSimilarity(k_only_output.data(), ref_output.data(), q_size);
    const double v_only_cos = cosineSimilarity(v_only_output.data(), ref_output.data(), q_size);

    std::cout << "  Layer3 input sensitivity: all_inputs_cos=" << std::fixed << std::setprecision(6) << all_inputs_cos
              << ", q_only_cos=" << q_only_cos
              << ", k_only_cos=" << k_only_cos
              << ", v_only_cos=" << v_only_cos << std::endl;

    // The native tiled prefill path must keep real layer snapshots close to
    // the CPU reference in addition to preserving batch invariance.
    EXPECT_GT(all_inputs_cos, 0.999)
        << "ROCm layer-3 Q/K/V snapshots should produce attention-context close to CPU reference";
}

TEST_F(Test__ROCmFlashAttentionParity, FlashDecode_FP32_VeryLong_Parity)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    // Very long KV cache - stress test for split-K with many splits
    constexpr int kv_len = 1024;
    constexpr int n_heads = 14;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 64;
    constexpr int seq_len = 1;
    const size_t q_size = seq_len * n_heads * head_dim;
    const size_t kv_size = kv_len * n_kv_heads * head_dim;
    const size_t out_size = seq_len * n_heads * head_dim;

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);
    std::vector<float> cpu_output(out_size, 0.0f);
    std::vector<float> rocm_output(out_size, 0.0f);

    // CPU reference using production CPUFlashAttentionKernelT::compute_decode()
    //
    // NOTE: For seq_len=1 decode, production (AttentionComputeStage.cpp) always
    // passes causal=false because the query is implicitly at position (kv_len-1)
    // and a causal mask would be all-zeros (sees everything). Passing causal=true
    // with position_offset=0 means "query at absolute position 0" — the CPU kernel
    // would mask out kv[1..kv_len-1] and only attend to kv[0], which is not what
    // this test intends to validate. The ROCm decode kernel does not honor a
    // causal flag at all (always behaves like causal=false), so causal=false on
    // the CPU side is the only setting that produces a meaningful parity check.
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    bool cpu_success = cpu_kernel.compute_decode(
        Q_data.data(), K_data.data(), V_data.data(), cpu_output.data(),
        seq_len, kv_len, n_heads, n_kv_heads, head_dim, false);
    ASSERT_TRUE(cpu_success) << "CPU compute_decode failed";

    // ROCm decode
    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);

    // Setup workspace for FlashDecode (required for multi-block reduction)
    ASSERT_TRUE(setupWorkspace(rocm_kernel, seq_len, n_heads, head_dim));

    float *d_Q, *d_K, *d_V, *d_output;
    (void)hipMalloc(&d_Q, q_size * sizeof(float));
    (void)hipMalloc(&d_K, kv_size * sizeof(float));
    (void)hipMalloc(&d_V, kv_size * sizeof(float));
    (void)hipMalloc(&d_output, out_size * sizeof(float));

    (void)hipMemcpy(d_Q, Q_data.data(), q_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_K, K_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_V, V_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemset(d_output, 0, out_size * sizeof(float));

    bool rocm_success = rocm_kernel.compute_decode(
        d_Q, d_K, d_V, d_output,
        seq_len, kv_len, n_heads, n_kv_heads, head_dim,
        false, // causal (see note above — production also uses false for seq_len=1)
        0);    // position_offset
    (void)hipDeviceSynchronize();

    ASSERT_TRUE(rocm_success);

    (void)hipMemcpy(rocm_output.data(), d_output, out_size * sizeof(float), hipMemcpyDeviceToHost);

    // Cleanup workspace before freeing GPU memory
    cleanupWorkspace(rocm_kernel);

    (void)hipFree(d_Q);
    (void)hipFree(d_K);
    (void)hipFree(d_V);
    (void)hipFree(d_output);

    ASSERT_FALSE(hasNaNOrInf(rocm_output.data(), out_size));

    double cosine = cosineSimilarity(rocm_output.data(), cpu_output.data(), out_size);
    double l2_error = relativeL2Error(rocm_output.data(), cpu_output.data(), out_size);
    double max_error = maxAbsError(rocm_output.data(), cpu_output.data(), out_size);

    printComparisonStats("FlashDecode FP32 VeryLong Parity (kv=1024, split-K)", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.99) << "Cosine similarity too low";
    EXPECT_LE(l2_error, 0.05) << "L2 error too high";

    LOG_INFO("[FlashDecode_FP32_VeryLong_Parity] PASSED");
}

TEST_F(Test__ROCmFlashAttentionParity, FlashDecode_FP32_MHA_Parity)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    // Multi-head attention (not GQA) - n_heads == n_kv_heads
    constexpr int kv_len = 256;
    constexpr int n_heads = 8;
    constexpr int n_kv_heads = 8; // MHA
    constexpr int head_dim = 64;
    constexpr int seq_len = 1;
    const size_t q_size = seq_len * n_heads * head_dim;
    const size_t kv_size = kv_len * n_kv_heads * head_dim;
    const size_t out_size = seq_len * n_heads * head_dim;

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);
    std::vector<float> cpu_output(out_size, 0.0f);
    std::vector<float> rocm_output(out_size, 0.0f);

    // CPU reference using production CPUFlashAttentionKernelT::compute_decode()
    // (see VeryLong test above for note on why causal=false is correct here)
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    bool cpu_success = cpu_kernel.compute_decode(
        Q_data.data(), K_data.data(), V_data.data(), cpu_output.data(),
        seq_len, kv_len, n_heads, n_kv_heads, head_dim, false);
    ASSERT_TRUE(cpu_success) << "CPU compute_decode failed";

    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);

    // Setup workspace for FlashDecode (required for multi-block reduction)
    ASSERT_TRUE(setupWorkspace(rocm_kernel, seq_len, n_heads, head_dim));
    float *d_Q, *d_K, *d_V, *d_output;
    (void)hipMalloc(&d_Q, q_size * sizeof(float));
    (void)hipMalloc(&d_K, kv_size * sizeof(float));
    (void)hipMalloc(&d_V, kv_size * sizeof(float));
    (void)hipMalloc(&d_output, out_size * sizeof(float));

    (void)hipMemcpy(d_Q, Q_data.data(), q_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_K, K_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_V, V_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemset(d_output, 0, out_size * sizeof(float));

    bool rocm_success = rocm_kernel.compute_decode(
        d_Q, d_K, d_V, d_output,
        seq_len, kv_len, n_heads, n_kv_heads, head_dim,
        false, // causal (see VeryLong test for explanation)
        0);    // position_offset
    (void)hipDeviceSynchronize();

    ASSERT_TRUE(rocm_success);

    (void)hipMemcpy(rocm_output.data(), d_output, out_size * sizeof(float), hipMemcpyDeviceToHost);

    // Cleanup workspace before freeing GPU memory
    cleanupWorkspace(rocm_kernel);
    (void)hipFree(d_Q);
    (void)hipFree(d_K);
    (void)hipFree(d_V);
    (void)hipFree(d_output);

    ASSERT_FALSE(hasNaNOrInf(rocm_output.data(), out_size));

    double cosine = cosineSimilarity(rocm_output.data(), cpu_output.data(), out_size);
    double l2_error = relativeL2Error(rocm_output.data(), cpu_output.data(), out_size);
    double max_error = maxAbsError(rocm_output.data(), cpu_output.data(), out_size);

    printComparisonStats("FlashDecode FP32 MHA Parity (n_heads=n_kv_heads)", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.99);
    EXPECT_LE(l2_error, 0.05);

    LOG_INFO("[FlashDecode_FP32_MHA_Parity] PASSED");
}

TEST_F(Test__ROCmFlashAttentionParity, FlashDecode_FP32_HeadDim128_Parity)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    // Llama-style head_dim=128
    constexpr int kv_len = 256;
    constexpr int n_heads = 8;
    constexpr int n_kv_heads = 8;
    constexpr int head_dim = 128;
    constexpr int seq_len = 1;
    const size_t q_size = seq_len * n_heads * head_dim;
    const size_t kv_size = kv_len * n_kv_heads * head_dim;
    const size_t out_size = seq_len * n_heads * head_dim;

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);
    std::vector<float> cpu_output(out_size, 0.0f);
    std::vector<float> rocm_output(out_size, 0.0f);

    // CPU reference using production CPUFlashAttentionKernelT::compute_decode()
    // (see VeryLong test above for note on why causal=false is correct here)
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    bool cpu_success = cpu_kernel.compute_decode(
        Q_data.data(), K_data.data(), V_data.data(), cpu_output.data(),
        seq_len, kv_len, n_heads, n_kv_heads, head_dim, false);
    ASSERT_TRUE(cpu_success) << "CPU compute_decode failed";

    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);

    // Setup workspace for FlashDecode (required for multi-block reduction)
    ASSERT_TRUE(setupWorkspace(rocm_kernel, seq_len, n_heads, head_dim));
    float *d_Q, *d_K, *d_V, *d_output;
    (void)hipMalloc(&d_Q, q_size * sizeof(float));
    (void)hipMalloc(&d_K, kv_size * sizeof(float));
    (void)hipMalloc(&d_V, kv_size * sizeof(float));
    (void)hipMalloc(&d_output, out_size * sizeof(float));

    (void)hipMemcpy(d_Q, Q_data.data(), q_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_K, K_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_V, V_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemset(d_output, 0, out_size * sizeof(float));

    bool rocm_success = rocm_kernel.compute_decode(
        d_Q, d_K, d_V, d_output,
        seq_len, kv_len, n_heads, n_kv_heads, head_dim,
        false, // causal (see VeryLong test for explanation)
        0);    // position_offset
    (void)hipDeviceSynchronize();

    ASSERT_TRUE(rocm_success);

    (void)hipMemcpy(rocm_output.data(), d_output, out_size * sizeof(float), hipMemcpyDeviceToHost);

    // Cleanup workspace before freeing GPU memory
    cleanupWorkspace(rocm_kernel);
    (void)hipFree(d_Q);
    (void)hipFree(d_K);
    (void)hipFree(d_V);
    (void)hipFree(d_output);

    ASSERT_FALSE(hasNaNOrInf(rocm_output.data(), out_size));

    double cosine = cosineSimilarity(rocm_output.data(), cpu_output.data(), out_size);
    double l2_error = relativeL2Error(rocm_output.data(), cpu_output.data(), out_size);
    double max_error = maxAbsError(rocm_output.data(), cpu_output.data(), out_size);

    printComparisonStats("FlashDecode FP32 HeadDim128 Parity", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.99);
    EXPECT_LE(l2_error, 0.05);

    LOG_INFO("[FlashDecode_FP32_HeadDim128_Parity] PASSED");
}

TEST_F(Test__ROCmFlashAttentionParity, FlashDecode_FP32_NonCausal_Parity)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    // Non-causal decode (bidirectional attention)
    constexpr int kv_len = 128;
    constexpr int n_heads = 8;
    constexpr int n_kv_heads = 8;
    constexpr int head_dim = 64;
    constexpr int seq_len = 1;
    const size_t q_size = seq_len * n_heads * head_dim;
    const size_t kv_size = kv_len * n_kv_heads * head_dim;
    const size_t out_size = seq_len * n_heads * head_dim;

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);
    std::vector<float> cpu_output(out_size, 0.0f);
    std::vector<float> rocm_output(out_size, 0.0f);

    // CPU reference using production CPUFlashAttentionKernelT::compute_decode()
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    bool cpu_success = cpu_kernel.compute_decode(
        Q_data.data(), K_data.data(), V_data.data(), cpu_output.data(),
        seq_len, kv_len, n_heads, n_kv_heads, head_dim, false); // non-causal
    ASSERT_TRUE(cpu_success) << "CPU compute_decode failed";

    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);

    // Setup workspace for FlashDecode (required for multi-block reduction)
    ASSERT_TRUE(setupWorkspace(rocm_kernel, seq_len, n_heads, head_dim));
    float *d_Q, *d_K, *d_V, *d_output;
    (void)hipMalloc(&d_Q, q_size * sizeof(float));
    (void)hipMalloc(&d_K, kv_size * sizeof(float));
    (void)hipMalloc(&d_V, kv_size * sizeof(float));
    (void)hipMalloc(&d_output, out_size * sizeof(float));

    (void)hipMemcpy(d_Q, Q_data.data(), q_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_K, K_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_V, V_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemset(d_output, 0, out_size * sizeof(float));

    bool rocm_success = rocm_kernel.compute_decode(
        d_Q, d_K, d_V, d_output,
        seq_len, kv_len, n_heads, n_kv_heads, head_dim,
        false, // non-causal
        0);    // position_offset
    (void)hipDeviceSynchronize();

    ASSERT_TRUE(rocm_success);

    (void)hipMemcpy(rocm_output.data(), d_output, out_size * sizeof(float), hipMemcpyDeviceToHost);

    // Cleanup workspace before freeing GPU memory
    cleanupWorkspace(rocm_kernel);
    (void)hipFree(d_Q);
    (void)hipFree(d_K);
    (void)hipFree(d_V);
    (void)hipFree(d_output);

    ASSERT_FALSE(hasNaNOrInf(rocm_output.data(), out_size));

    double cosine = cosineSimilarity(rocm_output.data(), cpu_output.data(), out_size);
    double l2_error = relativeL2Error(rocm_output.data(), cpu_output.data(), out_size);
    double max_error = maxAbsError(rocm_output.data(), cpu_output.data(), out_size);

    printComparisonStats("FlashDecode FP32 NonCausal Parity", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.99);
    EXPECT_LE(l2_error, 0.05);

    LOG_INFO("[FlashDecode_FP32_NonCausal_Parity] PASSED");
}

TEST_F(Test__ROCmFlashAttentionParity, FlashDecode_BatchDecoding)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    // Test batch decoding: multiple independent sequences decoded in parallel
    // Each batch element has seq_len=1 (decode) with different KV cache lengths
    constexpr int batch_size = 4;
    constexpr int kv_len = 256; // Context length
    constexpr int n_heads = 14;
    constexpr int n_kv_heads = 2; // GQA
    constexpr int head_dim = 64;

    // For batch decoding, we process each batch sequentially using compute_decode
    // Q: [1, n_heads, head_dim] per batch
    // K/V: [kv_len, n_kv_heads, head_dim] per batch
    const size_t q_per_batch = 1 * n_heads * head_dim;
    const size_t kv_per_batch = kv_len * n_kv_heads * head_dim;
    const size_t out_per_batch = 1 * n_heads * head_dim;

    std::vector<float> Q_data = randomFP32(batch_size * q_per_batch);
    std::vector<float> K_data = randomFP32(batch_size * kv_per_batch);
    std::vector<float> V_data = randomFP32(batch_size * kv_per_batch);
    std::vector<float> rocm_output(batch_size * out_per_batch, 0.0f);

    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);

    // Setup workspace for FlashDecode (required for multi-block reduction)
    // Use batch_size=1 since we process one batch element at a time
    ASSERT_TRUE(setupWorkspace(rocm_kernel, 1, n_heads, head_dim));

    // Allocate device memory for largest batch element
    float *d_Q, *d_K, *d_V, *d_output;
    (void)hipMalloc(&d_Q, q_per_batch * sizeof(float));
    (void)hipMalloc(&d_K, kv_per_batch * sizeof(float));
    (void)hipMalloc(&d_V, kv_per_batch * sizeof(float));
    (void)hipMalloc(&d_output, out_per_batch * sizeof(float));

    bool all_success = true;

    // Process each batch element
    for (int b = 0; b < batch_size; b++)
    {
        (void)hipMemcpy(d_Q, Q_data.data() + b * q_per_batch,
                  q_per_batch * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_K, K_data.data() + b * kv_per_batch,
                  kv_per_batch * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_V, V_data.data() + b * kv_per_batch,
                  kv_per_batch * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemset(d_output, 0, out_per_batch * sizeof(float));

        // Use compute_decode for single-token decode
        bool success = rocm_kernel.compute_decode(
            d_Q, d_K, d_V, d_output,
            1,      // seq_len = 1 for decode
            kv_len, // kv_len from cache
            n_heads, n_kv_heads, head_dim,
            true, // causal
            0);   // position_offset
        (void)hipDeviceSynchronize();

        if (!success)
        {
            std::cerr << "Batch " << b << " decode failed" << std::endl;
            all_success = false;
            continue;
        }

        (void)hipMemcpy(rocm_output.data() + b * out_per_batch, d_output,
                  out_per_batch * sizeof(float), hipMemcpyDeviceToHost);
    }

    // Cleanup workspace before freeing GPU memory
    cleanupWorkspace(rocm_kernel);

    (void)hipFree(d_Q);
    (void)hipFree(d_K);
    (void)hipFree(d_V);
    (void)hipFree(d_output);

    ASSERT_TRUE(all_success) << "All batch decode operations should succeed";
    ASSERT_FALSE(hasNaNOrInf(rocm_output.data(), batch_size * out_per_batch));

    // Verify each batch element has valid output
    bool all_batches_valid = true;
    for (int b = 0; b < batch_size; b++)
    {
        float batch_sum = 0.0f;
        float batch_max = -std::numeric_limits<float>::infinity();
        float batch_min = std::numeric_limits<float>::infinity();

        for (int h = 0; h < n_heads; h++)
        {
            for (int d = 0; d < head_dim; d++)
            {
                float val = rocm_output[b * out_per_batch + h * head_dim + d];
                batch_sum += val;
                batch_max = std::max(batch_max, val);
                batch_min = std::min(batch_min, val);
            }
        }

        // Each batch should have non-trivial output
        bool batch_valid = (batch_sum != 0.0f) &&
                           (batch_max != batch_min) &&
                           std::isfinite(batch_sum);

        if (!batch_valid)
        {
            std::cerr << "Batch " << b << " invalid: sum=" << batch_sum
                      << ", min=" << batch_min << ", max=" << batch_max << std::endl;
            all_batches_valid = false;
        }
    }

    EXPECT_TRUE(all_batches_valid) << "All batch elements should have valid, non-trivial output";

    // Verify batches are independent (different inputs should give different outputs)
    // Compare batch 0 and batch 1 outputs
    float diff_sum = 0.0f;
    for (size_t i = 0; i < out_per_batch; i++)
    {
        float diff = rocm_output[i] - rocm_output[out_per_batch + i];
        diff_sum += diff * diff;
    }
    EXPECT_GT(diff_sum, 0.0f) << "Different batch inputs should produce different outputs";

    std::cout << "  FlashDecode BatchDecoding: batch_size=" << batch_size
              << ", kv_len=" << kv_len << ", n_heads=" << n_heads
              << ", n_kv_heads=" << n_kv_heads << " - PASSED" << std::endl;

    LOG_INFO("[FlashDecode_BatchDecoding] PASSED");
}

TEST_F(Test__ROCmFlashAttentionParity, FlashAttn2_CausalMasking)
{
    if (!hasROCm())
    {
        GTEST_SKIP() << "ROCm not available";
    }

    // Test that causal masking is correctly applied:
    // Position i should only attend to positions j where j <= i
    constexpr int seq_len = 64;
    constexpr int n_heads = 8;
    constexpr int n_kv_heads = 8;
    constexpr int head_dim = 64;
    const size_t q_size = seq_len * n_heads * head_dim;
    const size_t kv_size = seq_len * n_kv_heads * head_dim;
    const size_t out_size = seq_len * n_heads * head_dim;

    // Use structured data to verify masking behavior
    // Q[i] = i+1 (so position 0 has Q=1, position 1 has Q=2, etc.)
    // K[j] = 1 for all j
    // V[j] = j+1 for all j
    // With causal masking, output[i] should be weighted average of V[0..i]
    std::vector<float> Q_data(q_size);
    std::vector<float> K_data(kv_size, 1.0f);
    std::vector<float> V_data(kv_size);

    for (int pos = 0; pos < seq_len; pos++)
    {
        for (int h = 0; h < n_heads; h++)
        {
            for (int d = 0; d < head_dim; d++)
            {
                Q_data[pos * n_heads * head_dim + h * head_dim + d] = static_cast<float>(pos + 1);
            }
        }
    }
    for (int pos = 0; pos < seq_len; pos++)
    {
        for (int h = 0; h < n_kv_heads; h++)
        {
            for (int d = 0; d < head_dim; d++)
            {
                V_data[pos * n_kv_heads * head_dim + h * head_dim + d] = static_cast<float>(pos + 1);
            }
        }
    }

    std::vector<float> cpu_output(out_size, 0.0f);
    std::vector<float> rocm_output(out_size, 0.0f);

    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    bool cpu_success = cpu_kernel.compute(
        Q_data.data(), K_data.data(), V_data.data(), cpu_output.data(),
        seq_len, n_heads, n_kv_heads, head_dim,
        true, // causal
        -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, -1);
    ASSERT_TRUE(cpu_success);

    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> rocm_kernel(0);
    bindAttentionStream(rocm_kernel);

    float *d_Q, *d_K, *d_V, *d_output;
    (void)hipMalloc(&d_Q, q_size * sizeof(float));
    (void)hipMalloc(&d_K, kv_size * sizeof(float));
    (void)hipMalloc(&d_V, kv_size * sizeof(float));
    (void)hipMalloc(&d_output, out_size * sizeof(float));

    (void)hipMemcpy(d_Q, Q_data.data(), q_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_K, K_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_V, V_data.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemset(d_output, 0, out_size * sizeof(float));

    bool rocm_success = rocm_kernel.compute(
        d_Q, d_K, d_V, d_output,
        seq_len, n_heads, n_kv_heads, head_dim,
        true, // causal
        -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, 0);
    (void)hipDeviceSynchronize();

    ASSERT_TRUE(rocm_success);

    (void)hipMemcpy(rocm_output.data(), d_output, out_size * sizeof(float), hipMemcpyDeviceToHost);

    (void)hipFree(d_Q);
    (void)hipFree(d_K);
    (void)hipFree(d_V);
    (void)hipFree(d_output);

    ASSERT_FALSE(hasNaNOrInf(rocm_output.data(), out_size));

    double cosine = cosineSimilarity(rocm_output.data(), cpu_output.data(), out_size);
    double l2_error = relativeL2Error(rocm_output.data(), cpu_output.data(), out_size);
    double max_error = maxAbsError(rocm_output.data(), cpu_output.data(), out_size);

    printComparisonStats("FlashAttn2 CausalMasking", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.99);
    EXPECT_LE(l2_error, 0.05);

    // Additional verification: first position should only see V[0]
    // and last position should see weighted average of all V
    float first_pos_val = rocm_output[0];                                 // First element of first position
    float last_pos_val = rocm_output[(seq_len - 1) * n_heads * head_dim]; // First element of last position

    // First position with uniform K should output V[0] = 1.0
    EXPECT_NEAR(first_pos_val, 1.0f, 0.01f) << "First position should only attend to position 0";

    // Last position should have higher value (attending to all positions)
    EXPECT_GT(last_pos_val, first_pos_val) << "Last position should attend to more context";

    LOG_INFO("[FlashAttn2_CausalMasking] PASSED");
}

/**
 * @brief Direct native FP16 ring attention is byte-identical to contiguous K/V.
 *
 * The physical cache rows deliberately cross the ring boundary. Device-owned
 * head/count metadata derives their logical origin on the HIP stream, and the
 * production kernel must match its contiguous execution byte for byte for
 * both decode and suffix-prefill.
 */
TEST_F(Test__ROCmFlashAttentionParity, NativeFP16RingWrappedDecodeAndPrefillAreByteExact)
{
    if (!hasROCm())
        GTEST_SKIP() << "ROCm not available";

    constexpr int capacity = 64;
    constexpr int kv_len = 37;
    constexpr int ring_origin = 53;
    constexpr int n_heads = 8;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 64;
    constexpr size_t kv_cols =
        static_cast<size_t>(n_kv_heads) * head_dim;
    constexpr size_t q_cols =
        static_cast<size_t>(n_heads) * head_dim;

    const auto logical_k_fp32 = randomFP32(
        static_cast<size_t>(kv_len) * kv_cols);
    const auto logical_v_fp32 = randomFP32(
        static_cast<size_t>(kv_len) * kv_cols);
    std::vector<uint16_t> logical_k(logical_k_fp32.size());
    std::vector<uint16_t> logical_v(logical_v_fp32.size());
    std::vector<uint16_t> physical_k(
        static_cast<size_t>(capacity) * kv_cols, 0);
    std::vector<uint16_t> physical_v(
        static_cast<size_t>(capacity) * kv_cols, 0);
    quantizeToFP16(
        logical_k_fp32.data(), logical_k.data(), logical_k.size());
    quantizeToFP16(
        logical_v_fp32.data(), logical_v.data(), logical_v.size());
    for (int logical_row = 0; logical_row < kv_len; ++logical_row)
    {
        const int physical_row =
            (ring_origin + logical_row) % capacity;
        std::copy_n(
            logical_k.data() + static_cast<size_t>(logical_row) * kv_cols,
            kv_cols,
            physical_k.data() + static_cast<size_t>(physical_row) * kv_cols);
        std::copy_n(
            logical_v.data() + static_cast<size_t>(logical_row) * kv_cols,
            kv_cols,
            physical_v.data() + static_cast<size_t>(physical_row) * kv_cols);
    }

    FP16Tensor contiguous_k(
        {static_cast<size_t>(kv_len), kv_cols}, logical_k);
    FP16Tensor contiguous_v(
        {static_cast<size_t>(kv_len), kv_cols}, logical_v);
    FP16Tensor ring_k(
        {static_cast<size_t>(capacity), kv_cols}, physical_k);
    FP16Tensor ring_v(
        {static_cast<size_t>(capacity), kv_cols}, physical_v);

    const DeviceId gpu_device = DeviceId::rocm(0);
    hipStream_t stream = nullptr;
    ASSERT_EQ(
        hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), hipSuccess);
    auto &transfer = TransferEngine::instance();
    ASSERT_TRUE(transfer.uploadFull(&contiguous_k, gpu_device, stream).success);
    ASSERT_TRUE(transfer.uploadFull(&contiguous_v, gpu_device, stream).success);
    ASSERT_TRUE(transfer.uploadFull(&ring_k, gpu_device, stream).success);
    ASSERT_TRUE(transfer.uploadFull(&ring_v, gpu_device, stream).success);

    int *device_count = nullptr;
    int *device_head = nullptr;
    const int ring_head = (ring_origin + kv_len) % capacity;
    ASSERT_EQ(hipMalloc(&device_count, sizeof(int)), hipSuccess);
    ASSERT_EQ(hipMalloc(&device_head, sizeof(int)), hipSuccess);
    ASSERT_EQ(
        hipMemcpyAsync(
            device_count, &kv_len, sizeof(int), hipMemcpyHostToDevice, stream),
        hipSuccess);
    ASSERT_EQ(
        hipMemcpyAsync(
            device_head, &ring_head, sizeof(int), hipMemcpyHostToDevice, stream),
        hipSuccess);

    llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32>
        kernel(0);
    ASSERT_TRUE(setupWorkspace(
        kernel, /*batch_size=*/1, n_heads, head_dim, stream));

    for (const int seq_len : {1, 7})
    {
        const auto query = randomFP32(
            static_cast<size_t>(seq_len) * q_cols);
        FP32Tensor q_tensor({static_cast<size_t>(seq_len), q_cols});
        FP32Tensor ring_output({static_cast<size_t>(seq_len), q_cols});
        FP32Tensor contiguous_output({static_cast<size_t>(seq_len), q_cols});
        std::copy(query.begin(), query.end(), q_tensor.mutable_data());
        ASSERT_TRUE(transfer.uploadFull(&q_tensor, gpu_device, stream).success);
        ASSERT_TRUE(transfer.uploadFull(&ring_output, gpu_device, stream).success);
        ASSERT_TRUE(transfer.uploadFull(&contiguous_output, gpu_device, stream).success);

        ASSERT_TRUE(kernel.prepareDynamicAttnParamsFromDeviceSequenceState(
            device_count,
            seq_len,
            /*query_rows=*/1,
            stream,
            capacity,
            /*active_query_rows_device=*/nullptr,
            /*prefill_capture=*/{},
            device_head,
            capacity));
        ASSERT_TRUE(kernel.compute_tensor(
            &q_tensor, &ring_k, &ring_v, &ring_output,
            /*batch_size=*/1, seq_len, kv_len,
            n_heads, n_kv_heads, head_dim,
            /*causal=*/true, /*window_size=*/-1,
            nullptr, nullptr, &mpi_ctx_, 0));

        ASSERT_TRUE(kernel.prepareDynamicAttnParams(
            kv_len, kv_len - seq_len, /*query_rows=*/1, stream));
        ASSERT_TRUE(kernel.compute_tensor(
            &q_tensor, &contiguous_k, &contiguous_v, &contiguous_output,
            /*batch_size=*/1, seq_len, kv_len,
            n_heads, n_kv_heads, head_dim,
            /*causal=*/true, /*window_size=*/-1,
            nullptr, nullptr, &mpi_ctx_, 0));
        ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

        const size_t output_bytes =
            static_cast<size_t>(seq_len) * q_cols * sizeof(float);
        std::vector<float> ring_result(
            static_cast<size_t>(seq_len) * q_cols);
        std::vector<float> contiguous_result(ring_result.size());
        ASSERT_EQ(
            hipMemcpyAsync(
                ring_result.data(), ring_output.gpu_data_ptr(), output_bytes,
                hipMemcpyDeviceToHost, stream),
            hipSuccess);
        ASSERT_EQ(
            hipMemcpyAsync(
                contiguous_result.data(),
                contiguous_output.gpu_data_ptr(), output_bytes,
                hipMemcpyDeviceToHost, stream),
            hipSuccess);
        ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
        EXPECT_EQ(
            std::memcmp(
                ring_result.data(), contiguous_result.data(), output_bytes),
            0)
            << "direct wrapped ring changed ROCm attention bytes for seq_len="
            << seq_len;
    }

    cleanupWorkspace(kernel);
    EXPECT_EQ(hipFree(device_count), hipSuccess);
    EXPECT_EQ(hipFree(device_head), hipSuccess);
    EXPECT_EQ(hipStreamDestroy(stream), hipSuccess);
}

/**
 * @brief Replay optimized decode through tiny rings, wrap, and shrinking histories.
 *
 * One immutable graph consumes device-owned lengths, origins, and active row
 * counts. Its live rows must equal independent scalar decode over physically
 * contiguous copies of the same cache bytes at the same allocated capacity.
 * Odd and boundary head widths exercise the generic body. Q8_1 admits complete
 * 32-element blocks only. Tiny rings exercise strides larger than capacity;
 * long non-power-of-two rings exercise the normalized cursor and the optimized
 * 256-dimension kernel. Native graph identity proves that the
 * compiled dimension specialization actually executes without a timing limit.
 */
TEST_F(Test__ROCmFlashAttentionParity,
       CapturedNativeDecodeDimensionAndRingCursorAreByteExact)
{
    if (!hasROCm())
        GTEST_SKIP() << "ROCm not available";

    const DeviceId device = DeviceId::rocm(0);
    test::ScopedGPUStream owner(device);
    const auto stream = static_cast<hipStream_t>(owner.get());
    auto &transfer = TransferEngine::instance();
    constexpr int heads = 4;
    constexpr int kv_heads = 1;

    // Quantization is row-local for every native format below. Moving complete
    // rows therefore preserves storage bytes as well as mathematical values.
    const auto makeKV = [](const std::vector<float> &values, int rows, int width,
                           ActivationPrecision precision) -> std::shared_ptr<TensorBase>
    {
        const std::vector<size_t> shape{static_cast<size_t>(rows), static_cast<size_t>(width)};
        switch (precision)
        {
        case ActivationPrecision::FP32:
        {
            auto tensor = std::make_shared<FP32Tensor>(shape);
            std::copy(values.begin(), values.end(), tensor->mutable_data());
            return tensor;
        }
        case ActivationPrecision::FP16:
        {
            std::vector<uint16_t> data(values.size());
            quantizeToFP16(values.data(), data.data(), data.size());
            return std::make_shared<FP16Tensor>(shape, std::move(data));
        }
        case ActivationPrecision::BF16:
        {
            auto tensor = std::make_shared<BF16Tensor>(shape);
            tensor->from_fp32(values.data(), values.size());
            return tensor;
        }
        case ActivationPrecision::Q8_1:
            return Q8_1Tensor::quantize_from_fp32(values.data(), shape);
        default:
            return nullptr;
        }
    };

    for (const auto precision : {ActivationPrecision::FP32, ActivationPrecision::FP16,
                                ActivationPrecision::BF16, ActivationPrecision::Q8_1})
    for (const int width : {32, 63, 64, 65, 96, 127, 128, 129, 192, 255, 256})
    for (const int capacity : {1, 3, 64, 8193, 65537})
    {
        if (precision == ActivationPrecision::Q8_1 && width % 32 != 0)
            continue;
        SCOPED_TRACE("precision=" + std::to_string(static_cast<int>(precision)) +
                     " width=" + std::to_string(width) + " capacity=" + std::to_string(capacity));
        const int rows =
            std::min(std::max(1, capacity - 1), attention::kMaxGroupedVerifierAttentionRows);
        const size_t q_columns = static_cast<size_t>(heads) * width;
        const size_t kv_columns = static_cast<size_t>(kv_heads) * width;
        const auto physical_k = randomFP32Scaled(static_cast<size_t>(capacity) * kv_columns, 0.25f);
        const auto physical_v = randomFP32Scaled(physical_k.size(), 0.25f);
        auto ring_k = makeKV(physical_k, capacity, kv_columns, precision);
        auto ring_v = makeKV(physical_v, capacity, kv_columns, precision);
        ASSERT_NE(ring_k, nullptr);
        ASSERT_NE(ring_v, nullptr);
        FP32Tensor query({static_cast<size_t>(rows), q_columns});
        FP32Tensor output({static_cast<size_t>(rows), q_columns});
        FP32Tensor serial_query({size_t{1}, q_columns});
        FP32Tensor serial_output({size_t{1}, q_columns});
        const auto query_values = randomFP32Scaled(static_cast<size_t>(rows) * q_columns, 0.25f);
        std::copy(query_values.begin(), query_values.end(), query.mutable_data());
        INT32Tensor cached({size_t{1}}, std::vector<int32_t>{capacity});
        INT32Tensor head({size_t{1}}, std::vector<int32_t>{0});
        INT32Tensor active({size_t{1}}, std::vector<int32_t>{rows});
        for (TensorBase *tensor : std::array<TensorBase *, 9>{ring_k.get(), ring_v.get(),
                               &query, &output, &serial_query, &serial_output,
                               &cached, &head, &active})
            ASSERT_TRUE(transfer.uploadFull(tensor, device, stream).success);

        rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> grouped(0), serial(0);
        grouped.setGPUStream(stream);
        serial.setGPUStream(stream);
        const auto requirements = grouped.getWorkspaceRequirements(rows, heads, width);
        DeviceWorkspaceManager grouped_workspace(device, requirements.total_bytes_with_alignment());
        DeviceWorkspaceManager serial_workspace(device, requirements.total_bytes_with_alignment());
        ASSERT_TRUE(grouped_workspace.allocate(requirements));
        ASSERT_TRUE(serial_workspace.allocate(requirements));
        grouped.bindWorkspace(&grouped_workspace);
        serial.bindWorkspace(&serial_workspace);
        const auto enqueueGrouped = [&]
        {
            if (!grouped.prepareDynamicAttnParamsFromDeviceSequenceState(
                    static_cast<const int *>(cached.gpu_data_ptr()), rows, rows, stream,
                    capacity, static_cast<const int *>(active.gpu_data_ptr()), {},
                    static_cast<const int *>(head.gpu_data_ptr()), capacity))
                return false;
            // The explicit grouped contract admits every native KV format,
            // including FP32, without relying on tensor-entrypoint dispatch.
            return rows > 1
                ? grouped.compute_verifier_rows_decode_equivalent(
                    &query, ring_k.get(), ring_v.get(), &output, rows, capacity,
                    heads, kv_heads, width, true, -1, &mpi_ctx_, 0)
                : grouped.compute_tensor(&query, ring_k.get(), ring_v.get(), &output,
                    1, rows, capacity, heads, kv_heads, width, true, -1,
                    nullptr, nullptr, &mpi_ctx_, 0);
        };
        ASSERT_TRUE(enqueueGrouped());
        ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
        HIPGraphCapture graph(stream, 0);
        {
            GraphCaptureGuard guard;
            ASSERT_TRUE(graph.beginCapture());
            const bool recorded = enqueueGrouped();
            ASSERT_TRUE(graph.endCapture());
            ASSERT_TRUE(recorded);
        }
        std::vector<GPUGraphKernelNodeInfo> nodes;
        std::string error;
        ASSERT_TRUE(graph.inspectKernelNodes(nodes, &error)) << error;
        const auto producer = std::find_if(nodes.begin(), nodes.end(), [](const auto &node)
        {
            return node.name.find("flash_decoding_mi50_kernel") != std::string::npos ||
                   node.name.find("flash_decoding_gqa_rocm_kernel") != std::string::npos;
        });
        ASSERT_NE(producer, nodes.end());
        if (width == 256)
        {
            // HIP exposes the native Itanium symbol. Its second template
            // argument must encode the compiled 256-element head width.
            EXPECT_NE(producer->name.find("ELi256E"), std::string::npos) << producer->name;
        }
        ASSERT_TRUE(graph.instantiate());

        // Deliberately replay large -> small -> large with one retained graph.
        const std::array<int, 6> lengths{capacity, std::min(capacity, 37), 1,
                                       std::min(capacity, 8192), capacity, 1};
        const std::array<int, 6> active_rows{rows, 4, 1, 8, rows, 1};
        for (size_t replay = 0; replay < lengths.size(); ++replay)
        {
            const int length = lengths[replay];
            const int live_rows = std::min({rows, length, active_rows[replay]});
            const int origin = (capacity - 1 + static_cast<int>(replay) * 7) % capacity;
            // Test input publication precedes graph replay. Production append
            // publishes these counters on device; no copy belongs to the graph.
            const int ring_head = (origin + length) % capacity;
            ASSERT_EQ(hipMemcpyAsync(cached.gpu_data_ptr(), &length, sizeof(length),
                                    hipMemcpyHostToDevice, stream), hipSuccess);
            ASSERT_EQ(hipMemcpyAsync(head.gpu_data_ptr(), &ring_head, sizeof(ring_head),
                                    hipMemcpyHostToDevice, stream), hipSuccess);
            ASSERT_EQ(hipMemcpyAsync(active.gpu_data_ptr(), &live_rows, sizeof(live_rows),
                                    hipMemcpyHostToDevice, stream), hipSuccess);
            ASSERT_TRUE(graph.launch());
            std::vector<float> actual(query_values.size());
            ASSERT_EQ(hipMemcpyAsync(actual.data(), output.gpu_data_ptr(), actual.size() * sizeof(float),
                                    hipMemcpyDeviceToHost, stream), hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

            // Capacity is part of the captured split envelope. Keep the
            // scalar cache capacity identical while changing only its physical
            // row order; unused rows must not affect either result.
            std::vector<float> logical_k(static_cast<size_t>(capacity) * kv_columns);
            std::vector<float> logical_v(logical_k.size());
            for (int row = 0; row < length; ++row)
            {
                const size_t source = static_cast<size_t>((origin + row) % capacity) * kv_columns;
                std::copy_n(physical_k.data() + source, kv_columns, logical_k.data() + row * kv_columns);
                std::copy_n(physical_v.data() + source, kv_columns, logical_v.data() + row * kv_columns);
            }
            auto reference_k = makeKV(logical_k, capacity, kv_columns, precision);
            auto reference_v = makeKV(logical_v, capacity, kv_columns, precision);
            ASSERT_TRUE(transfer.uploadFull(reference_k.get(), device, stream).success);
            ASSERT_TRUE(transfer.uploadFull(reference_v.get(), device, stream).success);
            for (int row = 0; row < live_rows; ++row)
            {
                const int visible = length - live_rows + row + 1;
                std::copy_n(query_values.data() + row * q_columns, q_columns, serial_query.mutable_data());
                ASSERT_TRUE(transfer.uploadFull(&serial_query, device, stream).success);
                ASSERT_TRUE(serial.prepareDynamicAttnParams(visible, visible - 1, 1, stream, capacity));
                ASSERT_TRUE(serial.compute_tensor(&serial_query, reference_k.get(), reference_v.get(),
                    &serial_output, 1, 1, visible, heads, kv_heads, width, true, -1,
                    nullptr, nullptr, &mpi_ctx_, 0));
                std::vector<float> expected(q_columns);
                ASSERT_EQ(hipMemcpyAsync(expected.data(), serial_output.gpu_data_ptr(),
                    expected.size() * sizeof(float), hipMemcpyDeviceToHost, stream), hipSuccess);
                ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
                ASSERT_EQ(std::memcmp(actual.data() + row * q_columns, expected.data(),
                                      expected.size() * sizeof(float)), 0)
                    << "replay=" << replay << " row=" << row << " origin=" << origin;
            }
        }
        graph.reset();
        serial.unbindWorkspace();
        grouped.unbindWorkspace();
    }
}

#endif // HAVE_ROCM

// ============================================================================
// No ROCm Fallback
// ============================================================================

TEST_F(Test__ROCmFlashAttentionParity, NoROCm_SkipsGracefully)
{
    if (!hasROCm())
    {
        SUCCEED() << "ROCm not available - tests skip gracefully";
    }
    else
    {
        SUCCEED() << "ROCm available - tests will run";
    }
}

/**
 * @brief Prove generic/wide prefill arithmetic, LDS residency and ring replay.
 *
 * Dyadic Q/K values are exactly representable in FP16. Sparse one-hot V rows
 * expose attention probabilities directly, allowing an independent CPU softmax
 * oracle to detect duplicated packed lanes even when both GPU schedules share
 * the same arithmetic defect. Dense/MoE participant geometries replay large,
 * small and boundary contexts through one graph while physical ring origins
 * wrap. Generic widths and an odd-dimensional tail cover the shared loaders
 * and P/V mapping outside the wide fast path. Poisoned summary storage detects
 * stale-capacity consumption. Finite additive biases, fully masked rows and
 * valid scores whose probabilities underflow exercise the cooperative softmax
 * publication without changing the original ascending-key P/V arithmetic.
 */
TEST_F(Test__ROCmFlashAttentionParity,
       FA2WideNativeRingMatchesIndependentProbabilityReference)
{
#ifndef HAVE_ROCM
    GTEST_SKIP() << "ROCm support is disabled";
#else
    if (!hasROCm())
        GTEST_SKIP() << "ROCm not available";
    namespace policy = llaminar2::rocm::fa2_policy;
    constexpr int rows = 17;
    constexpr int capacity = 8193;
    const auto properties =
        llaminar2::rocm::queryROCmFlashAttentionDeviceProperties(0);
    for (const int width : {32, 64, 96, 128, 160, 192, 224, 255, 256})
    for (const auto [heads, kv_heads] :
         {std::pair{8, 1}, std::pair{12, 2}})
    for (const bool external_mask : {false, true})
    {
        SCOPED_TRACE("width=" + std::to_string(width));
        SCOPED_TRACE("heads=" + std::to_string(heads));
        SCOPED_TRACE("external_mask=" + std::to_string(external_mask));
        const auto plan = policy::selectROCmFA2PrefillParallelPlan({
            .batch_size = 1, .query_rows = rows,
            .local_query_heads = heads, .head_dim = width,
            .kv_capacity = capacity,
            .compute_unit_count = properties.compute_unit_count,
            .lds_capacity_bytes = properties.lds_capacity_bytes,
            .requested_axis = attention::AttentionPrefillParallelAxis::KeyValueContext,
        });
        ASSERT_TRUE(plan.valid);
        if (width == 256)
            ASSERT_LE(plan.tile.lds_bytes * 3, properties.lds_capacity_bytes);
        const size_t output_elements = static_cast<size_t>(rows) * heads * width;
        const size_t kv_elements = static_cast<size_t>(capacity) * kv_heads * width;
        std::vector<float> query(output_elements), keys(kv_elements), values(kv_elements, 0.0f);
        const auto dyadic = [](uint32_t index)
        {
            index ^= index >> 16;
            index *= 0x7feb352du;
            index ^= index >> 15;
            index *= 0x846ca68bu;
            index ^= index >> 16;
            return (static_cast<int>(index & 31U) - 15) / 16.0f;
        };
        for (size_t i = 0; i < query.size(); ++i)
            query[i] = dyadic(static_cast<uint32_t>(i) ^ 123U);
        for (size_t i = 0; i < keys.size(); ++i)
            keys[i] = dyadic(static_cast<uint32_t>(i) ^ 456U);
        std::vector<float> mask(static_cast<size_t>(rows) * capacity);
        for (int row = 0; row < rows; ++row)
        for (int key = 0; key < capacity; ++key)
        {
            mask[static_cast<size_t>(row) * capacity + key] =
                row == 5 || key % 23 == 11 ? -std::numeric_limits<float>::infinity() :
                key % 17 == 3 ? -200.0f : dyadic(static_cast<uint32_t>(row * capacity + key));
        }
        for (int key = 0; key < capacity; ++key)
            for (int head = 0; head < kv_heads; ++head)
                values[(static_cast<size_t>(key) * kv_heads + head) * width +
                       (key + head * 7) % width] = 1.0f;
        const auto native_keys = encodeROCmFA2KV(keys, ROCmFA2KVFormat::FP16, width);
        const auto native_values = encodeROCmFA2KV(values, ROCmFA2KVFormat::FP16, width);
        std::vector<uint8_t> physical_keys(native_keys.size()), physical_values(native_values.size());
        ScopedHIPAllocation dq, dk, dv, output, partial, partial_m, partial_l, parameters, dmask;
        ASSERT_TRUE(dq.allocate(query.size() * sizeof(float)));
        ASSERT_TRUE(dk.allocate(native_keys.size()));
        ASSERT_TRUE(dv.allocate(native_values.size()));
        ASSERT_TRUE(output.allocate(output_elements * sizeof(float)));
        ASSERT_TRUE(partial.allocate(plan.partial_output_bytes));
        ASSERT_TRUE(partial_m.allocate(plan.partial_m_bytes));
        ASSERT_TRUE(partial_l.allocate(plan.partial_l_bytes));
        ASSERT_TRUE(parameters.allocate(sizeof(attention::AttentionDeviceParams)));
        ASSERT_EQ(hipMemcpyAsync(dq.get(), query.data(), query.size() * sizeof(float),
                                hipMemcpyHostToDevice, test_stream_), hipSuccess);
        if (external_mask)
        {
            ASSERT_TRUE(dmask.allocate(mask.size() * sizeof(float)));
            ASSERT_EQ(hipMemcpyAsync(dmask.get(), mask.data(), mask.size() * sizeof(float),
                                    hipMemcpyHostToDevice, test_stream_), hipSuccess);
        }

        /**
         * @brief Record the admitted tile with exact native K/V addresses.
         * @param keys Native key base whose vector alignment is checked at admission.
         * @param values Native value base with the same independent alignment contract.
         * @return The native bridge status; invalid addresses must launch no work.
         */
        const auto launch = [&](const void *keys, const void *values)
        {
            return hipFlashAttn_prefill_fa2_fp16_context_parallel(
                static_cast<const float *>(dq.get()), keys, values,
                static_cast<float *>(output.get()),
                static_cast<float *>(partial.get()), static_cast<float *>(partial_m.get()),
                static_cast<float *>(partial_l.get()), 1, rows, capacity,
                heads, kv_heads, width, true, -1, 0,
                static_cast<const attention::AttentionDeviceParams *>(parameters.get()),
                static_cast<const float *>(dmask.get()),
                policy::kROCmFA2CanonicalContextPartitionKeys, plan.max_context_partitions,
                plan.context_partition_slots, plan.context_phase_block_slots,
                plan.device_direct_partition_limit, plan.reducer_dimension_wavefronts,
                plan.reducer_block_slots, static_cast<void *>(test_stream_), 0, 0);
        };
        if (width == 256)
        {
            for (const size_t offset : {2U, 4U, 8U})
            {
                SCOPED_TRACE("misaligned byte offset=" + std::to_string(offset));
                EXPECT_EQ(launch(static_cast<const uint8_t *>(dk.get()) + offset, dv.get()), -1);
                EXPECT_EQ(launch(dk.get(), static_cast<const uint8_t *>(dv.get()) + offset), -1);
            }
        }

        /** Retire the executable before the native graph, including assertion exits. */
        struct GraphOwner
        {
            hipGraph_t graph = nullptr;
            hipGraphExec_t exec = nullptr;
            /** Release capture resources after the test's terminal readback. */
            ~GraphOwner()
            {
                if (exec) (void)hipGraphExecDestroy(exec);
                if (graph) (void)hipGraphDestroy(graph);
            }
        } captured;
        ASSERT_EQ(hipStreamSynchronize(test_stream_), hipSuccess);
        {
            GraphCaptureGuard capture_guard;
            ASSERT_EQ(hipStreamBeginCapture(test_stream_, hipStreamCaptureModeGlobal), hipSuccess);
            const int status = launch(dk.get(), dv.get());
            const auto capture_status = hipStreamEndCapture(test_stream_, &captured.graph);
            ASSERT_EQ(status, 0);
            ASSERT_EQ(capture_status, hipSuccess);
        }
        size_t count = 0;
        ASSERT_EQ(hipGraphGetNodes(captured.graph, nullptr, &count), hipSuccess);
        ASSERT_EQ(count, 3U);
        std::vector<hipGraphNode_t> nodes(count);
        ASSERT_EQ(hipGraphGetNodes(captured.graph, nodes.data(), &count), hipSuccess);
        int phase_nodes = 0;
        for (const auto node : nodes)
        {
            hipKernelNodeParams native{};
            ASSERT_EQ(hipGraphKernelNodeGetParams(node, &native), hipSuccess);
            if (native.sharedMemBytes && native.gridDim.y == 1 &&
                native.gridDim.x == static_cast<unsigned>(plan.context_phase_block_slots))
            {
                ++phase_nodes;
                EXPECT_EQ(native.blockDim.x, 256U);
                if (width == 256)
                    EXPECT_LE(native.sharedMemBytes * 3, properties.lds_capacity_bytes);
                EXPECT_EQ(native.sharedMemBytes, plan.tile.lds_bytes);
            }
        }
        ASSERT_EQ(phase_nodes, 1);
        ASSERT_EQ(hipGraphInstantiate(&captured.exec, captured.graph, nullptr, nullptr, 0), hipSuccess);

        for (const int live : {513, 17, 257, 513})
        {
            SCOPED_TRACE("live=" + std::to_string(live));
            std::vector<double> expected(output_elements, 0.0);
            for (int row = 0; row < rows; ++row)
            for (int head = 0; head < heads; ++head)
            {
                const int kv_head = head / (heads / kv_heads);
                const int visible = live - rows + row + 1;
                const size_t q_offset = (static_cast<size_t>(row) * heads + head) * width;
                std::vector<double> scores(visible);
                double maximum = -std::numeric_limits<double>::infinity();
                for (int key = 0; key < visible; ++key)
                {
                    const size_t k_offset = (static_cast<size_t>(key) * kv_heads + kv_head) * width;
                    double dot = 0.0;
                    for (int d = 0; d < width; ++d)
                        dot += static_cast<double>(query[q_offset + d]) * keys[k_offset + d];
                    scores[key] = dot / std::sqrt(static_cast<double>(width));
                    if (external_mask)
                        scores[key] += mask[static_cast<size_t>(row) * capacity + key];
                    maximum = std::max(maximum, scores[key]);
                }
                if (!std::isfinite(maximum))
                    continue; // A fully masked row publishes the initialized zero output.
                double denominator = 0.0;
                for (double &score : scores)
                {
                    score = std::exp(score - maximum);
                    denominator += score;
                }
                for (int key = 0; key < visible; ++key)
                    expected[q_offset + (key + kv_head * 7) % width] += scores[key] / denominator;
            }
            std::vector<float> linear_output;
            for (const int origin : {0, capacity - 7, capacity - 1})
            {
                SCOPED_TRACE("origin=" + std::to_string(origin));
                const size_t row_bytes = static_cast<size_t>(kv_heads) * width * sizeof(uint16_t);
                for (int row = 0; row < capacity; ++row)
                {
                    const int physical = (origin + row) % capacity;
                    std::memcpy(physical_keys.data() + physical * row_bytes,
                                native_keys.data() + row * row_bytes, row_bytes);
                    std::memcpy(physical_values.data() + physical * row_bytes,
                                native_values.data() + row * row_bytes, row_bytes);
                }
                const attention::AttentionDeviceParams params{
                    .kv_len = live, .kv_stride = capacity,
                    .position_offset = live - rows, .mask_stride = capacity,
                    .ring_row_origin = origin, .ring_row_capacity = capacity,
                };
                ASSERT_EQ(hipMemcpyAsync(dk.get(), physical_keys.data(), physical_keys.size(), hipMemcpyHostToDevice, test_stream_), hipSuccess);
                ASSERT_EQ(hipMemcpyAsync(dv.get(), physical_values.data(), physical_values.size(), hipMemcpyHostToDevice, test_stream_), hipSuccess);
                ASSERT_EQ(hipMemcpyAsync(parameters.get(), &params, sizeof(params), hipMemcpyHostToDevice, test_stream_), hipSuccess);
                ASSERT_EQ(hipMemsetAsync(partial.get(), 0x7f, plan.partial_output_bytes, test_stream_), hipSuccess);
                ASSERT_EQ(hipMemsetAsync(partial_m.get(), 0x7f, plan.partial_m_bytes, test_stream_), hipSuccess);
                ASSERT_EQ(hipMemsetAsync(partial_l.get(), 0x7f, plan.partial_l_bytes, test_stream_), hipSuccess);
                ASSERT_EQ(hipGraphLaunch(captured.exec, test_stream_), hipSuccess);
                std::vector<float> observed(output_elements);
                ASSERT_EQ(hipMemcpyAsync(observed.data(), output.get(), observed.size() * sizeof(float), hipMemcpyDeviceToHost, test_stream_), hipSuccess);
                ASSERT_EQ(hipStreamSynchronize(test_stream_), hipSuccess);
                double maximum_error = 0.0;
                for (size_t i = 0; i < observed.size(); ++i)
                {
                    ASSERT_TRUE(std::isfinite(observed[i]));
                    maximum_error = std::max(maximum_error, std::abs(observed[i] - expected[i]));
                }
                ASSERT_LT(maximum_error, 2.0e-6);
                if (origin == 0)
                    linear_output = observed;
                else
                    ASSERT_EQ(std::memcmp(linear_output.data(), observed.data(), observed.size() * sizeof(float)), 0);
            }
        }
    }
#endif
}


/**
 * @brief Prove the installed exact register-score body with native graph resources.
 *
 * All six dense/MoE sharded and replicated head mappings retain one query
 * graph and one canonical context graph through boundary tails and long/short
 * replays. A one-partition device-direct limit forces the independent canonical
 * producer/reducer for every tested length; both observers cannot accidentally
 * execute the new query body. Normal and largest finite native-half V certify
 * score ownership, K-to-V publication and unchanged FP32 accumulation together.
 */
TEST_F(Test__ROCmFlashAttentionParity, RegisterScoreCapturedLifecycleIsCanonicalByteExact)
{
#ifndef HAVE_ROCM
    GTEST_SKIP() << "ROCm support is disabled";
#else
    if (!hasROCm()) GTEST_SKIP() << "ROCm not available";
    namespace policy = llaminar2::rocm::fa2_policy;
    constexpr int width = 256;
    struct Heads
    {
        int query; ///< Participant-local query heads.
        int kv; ///< Sharded or replicated native K/V heads.
        int start; ///< Global query offset for replicated K/V.
        int repetition; ///< Explicit global GQA grouping, or zero for local grouping.
    };
    constexpr std::array<Heads, 6> geometries{{
        {8, 1, 0, 0}, {12, 2, 0, 0}, {16, 2, 0, 0},
        {24, 4, 0, 0}, {8, 2, 8, 8}, {12, 4, 12, 6}}};
    const auto physical = llaminar2::rocm::queryROCmFlashAttentionDeviceProperties(0);
    for (const int rows : {512, 513, 1024, 2048, 4096})
    for (const auto geometry : geometries)
    {
        const int capacity = rows == 512 ? 65536 : 16384;
        SCOPED_TRACE("physical_queries=" + std::to_string(rows));
        SCOPED_TRACE("query_heads=" + std::to_string(geometry.query));
        const auto plan = policy::selectROCmFA2PrefillParallelPlan({
            .batch_size = 1, .query_rows = rows, .local_query_heads = geometry.query,
            .head_dim = width, .kv_capacity = capacity,
            .compute_unit_count = physical.compute_unit_count,
            .lds_capacity_bytes = physical.lds_capacity_bytes,
            .requested_axis = attention::AttentionPrefillParallelAxis::KeyValueContext,
            .kv_format = TensorType::FP16,
            .visibility = policy::ROCmFA2VisibilityPolicy::CausalFullContext});
        ASSERT_TRUE(plan.valid);
        ASSERT_TRUE(plan.usesContextParallelism());
        const size_t output_elements = static_cast<size_t>(rows) * geometry.query * width;
        const size_t kv_elements = static_cast<size_t>(capacity) * geometry.kv * width;
        const auto query = randomFP32Scaled(output_elements, 0.25f);
        const auto keys = encodeROCmFA2KV(randomFP32Scaled(kv_elements, 0.25f), ROCmFA2KVFormat::FP16, width);
        const auto normal_values = randomFP32Scaled(kv_elements, 0.25f);
        ScopedHIPAllocation dq, dk, dv, direct, canonical, partial, partial_m, partial_l, params;
        ASSERT_TRUE(dq.allocate(output_elements * sizeof(float)));
        ASSERT_TRUE(dk.allocate(keys.size()));
        ASSERT_TRUE(dv.allocate(keys.size()));
        ASSERT_TRUE(direct.allocate(output_elements * sizeof(float)));
        ASSERT_TRUE(canonical.allocate(output_elements * sizeof(float)));
        ASSERT_TRUE(partial.allocate(plan.partial_output_bytes));
        ASSERT_TRUE(partial_m.allocate(plan.partial_m_bytes));
        ASSERT_TRUE(partial_l.allocate(plan.partial_l_bytes));
        ASSERT_TRUE(params.allocate(sizeof(attention::AttentionDeviceParams)));
        ASSERT_EQ(hipMemcpyAsync(dq.get(), query.data(), query.size() * sizeof(float),
            hipMemcpyHostToDevice, test_stream_), hipSuccess);
        ASSERT_EQ(hipMemcpyAsync(dk.get(), keys.data(), keys.size(),
            hipMemcpyHostToDevice, test_stream_), hipSuccess);
        ASSERT_EQ(hipStreamSynchronize(test_stream_), hipSuccess);
        /** Retain native topology until all stream-ordered witnesses have completed. */
        struct GraphOwner
        {
            hipGraph_t graph = nullptr;
            hipGraphExec_t exec = nullptr;
            /** Retire the executable before the underlying captured graph. */
            ~GraphOwner()
            {
                if (exec) (void)hipGraphExecDestroy(exec);
                if (graph) (void)hipGraphDestroy(graph);
            }
        } query_graph, context_graph;
        /**
         * @brief Record one preallocated stream-owned transaction.
         * @param owner RAII native graph authority.
         * @param launch Native launcher with immutable addresses/geometry.
         * @return True only when capture and executable admission both succeed.
         */
        const auto capture = [&](GraphOwner &owner, auto &&launch)
        {
            int submitted = -1;
            hipError_t status = hipSuccess;
            {
                GraphCaptureGuard guard;
                if (hipStreamBeginCapture(test_stream_, hipStreamCaptureModeGlobal) != hipSuccess)
                    return false;
                submitted = launch();
                status = hipStreamEndCapture(test_stream_, &owner.graph);
            }
            return submitted == 0 && status == hipSuccess && owner.graph &&
                hipGraphInstantiate(&owner.exec, owner.graph, nullptr, nullptr, 0) == hipSuccess;
        };
        ASSERT_TRUE(capture(query_graph, [&]
        {
            return hipFlashAttn_prefill_fa2_fp16(dq.as<float>(), dk.get(), dv.get(), direct.as<float>(),
                1, rows, capacity, geometry.query, geometry.kv, width, true, -1, 0,
                params.as<attention::AttentionDeviceParams>(), nullptr,
                static_cast<void *>(test_stream_), geometry.start, geometry.repetition);
        }));
        ASSERT_TRUE(capture(context_graph, [&]
        {
            return hipFlashAttn_prefill_fa2_fp16_context_parallel(
                dq.as<float>(), dk.get(), dv.get(), canonical.as<float>(),
                partial.as<float>(), partial_m.as<float>(), partial_l.as<float>(),
                1, rows, capacity, geometry.query, geometry.kv, width, true, -1, 0,
                params.as<attention::AttentionDeviceParams>(), nullptr,
                policy::kROCmFA2CanonicalContextPartitionKeys, plan.max_context_partitions,
                plan.context_partition_slots, plan.context_phase_block_slots, 1,
                plan.reducer_dimension_wavefronts, plan.reducer_block_slots,
                static_cast<void *>(test_stream_), geometry.start, geometry.repetition);
        }));
        size_t node_count = 0;
        ASSERT_EQ(hipGraphGetNodes(query_graph.graph, nullptr, &node_count), hipSuccess);
        ASSERT_EQ(node_count, 1U);
        hipGraphNode_t node = nullptr;
        ASSERT_EQ(hipGraphGetNodes(query_graph.graph, &node, &node_count), hipSuccess);
        hipKernelNodeParams native{};
        ASSERT_EQ(hipGraphKernelNodeGetParams(node, &native), hipSuccess);
        EXPECT_EQ(native.sharedMemBytes, 16384U);
        EXPECT_EQ(native.blockDim.x, 256U);
        hipFuncAttributes attributes{};
        ASSERT_EQ(hipFuncGetAttributes(&attributes, native.func), hipSuccess);
        EXPECT_EQ(attributes.localSizeBytes, 0U);
        // Register counts have different allocation economics across native
        // targets. The actual function's occupancy and zero scratch below are
        // the portable economy contract; retain observed counts for diagnosis.
        SCOPED_TRACE("native registers=" + std::to_string(attributes.numRegs));
        EXPECT_GT(attributes.numRegs, 0);
        int resident = 0;
        ASSERT_EQ(hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &resident, native.func, 256, native.sharedMemBytes), hipSuccess);
        EXPECT_GE(resident, 4);
        std::cout << "Register-score native resources: rows=" << rows
                  << " query_heads=" << geometry.query << " kv_heads=" << geometry.kv
                  << " query_head_start=" << geometry.start << " kv_capacity=" << capacity
                  << " registers=" << attributes.numRegs
                  << " scratch_bytes=" << attributes.localSizeBytes
                  << " lds_bytes=" << native.sharedMemBytes
                  << " threads=" << native.blockDim.x
                  << " resident_blocks=" << resident << std::endl;
        ASSERT_EQ(hipGraphGetNodes(context_graph.graph, nullptr, &node_count), hipSuccess);
        ASSERT_EQ(node_count, 3U);
        std::vector<float> actual(output_elements), expected(output_elements), replay(output_elements);
        for (const int pattern : {0, 1, -1})
        {
            if (rows != 512 && pattern != 0) continue;
            SCOPED_TRACE("native_V_pattern=" + std::to_string(pattern));
            const auto values = encodeROCmFA2KV(pattern == 0 ? normal_values :
                std::vector<float>(kv_elements, pattern * 65504.0f), ROCmFA2KVFormat::FP16, width);
            ASSERT_EQ(hipMemcpyAsync(dv.get(), values.data(), values.size(),
                hipMemcpyHostToDevice, test_stream_), hipSuccess);
            ASSERT_EQ(hipMemsetAsync(partial.get(), 0x7f, plan.partial_output_bytes, test_stream_), hipSuccess);
            // A retained M512 bucket also serves a partial final prompt chunk.
            // Its device-published position offset uses the actual query count;
            // changing that count must not change topology or score ownership.
            const std::vector<std::pair<int, int>> lifecycle = rows == 512
                ? std::vector<std::pair<int, int>>{{512, 512}, {8192, 512}, {8193, 512}, {16384, 512},
                    {16793, 512}, {32768, 512}, {65536, 512}, {512, 1},
                    {8193, 2}, {8193, 3}, {8193, 15}, {8193, 16}, {65536, 17},
                    {8193, 255}, {512, 511}, {512, 512}}
                : std::vector<std::pair<int, int>>{{8192, rows}, {8193, rows}, {16384, rows},
                    {8193, 1}, {8193, rows - 1}, {8193, rows}};
            for (const auto [length, logical_rows] : lifecycle)
            {
                SCOPED_TRACE("live_KV=" + std::to_string(length));
                SCOPED_TRACE("logical_queries=" + std::to_string(logical_rows));
                attention::AttentionDeviceParams live{
                    .kv_len = length, .kv_stride = capacity, .position_offset = length - logical_rows,
                    .mask_stride = capacity};
                ASSERT_EQ(hipMemcpyAsync(params.get(), &live, sizeof(live),
                    hipMemcpyHostToDevice, test_stream_), hipSuccess);
                ASSERT_EQ(hipMemsetAsync(partial_m.get(), 0x7f, plan.partial_m_bytes, test_stream_), hipSuccess);
                ASSERT_EQ(hipMemsetAsync(partial_l.get(), 0x7f, plan.partial_l_bytes, test_stream_), hipSuccess);
                ASSERT_EQ(hipMemsetAsync(direct.get(), 0x7f, actual.size() * sizeof(float), test_stream_), hipSuccess);
                ASSERT_EQ(hipMemsetAsync(canonical.get(), 0x7f, expected.size() * sizeof(float), test_stream_), hipSuccess);
                ASSERT_EQ(hipGraphLaunch(query_graph.exec, test_stream_), hipSuccess);
                ASSERT_EQ(hipGraphLaunch(context_graph.exec, test_stream_), hipSuccess);
                ASSERT_EQ(hipMemcpyAsync(actual.data(), direct.get(), actual.size() * sizeof(float),
                    hipMemcpyDeviceToHost, test_stream_), hipSuccess);
                ASSERT_EQ(hipMemcpyAsync(expected.data(), canonical.get(), expected.size() * sizeof(float),
                    hipMemcpyDeviceToHost, test_stream_), hipSuccess);
                ASSERT_EQ(hipStreamSynchronize(test_stream_), hipSuccess);
                ASSERT_FALSE(hasNaNOrInf(actual.data(), actual.size()));
                ASSERT_EQ(std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)), 0);
                ASSERT_EQ(hipMemsetAsync(direct.get(), 0x7f, actual.size() * sizeof(float), test_stream_), hipSuccess);
                ASSERT_EQ(hipGraphLaunch(query_graph.exec, test_stream_), hipSuccess);
                ASSERT_EQ(hipMemcpyAsync(replay.data(), direct.get(), replay.size() * sizeof(float),
                    hipMemcpyDeviceToHost, test_stream_), hipSuccess);
                ASSERT_EQ(hipStreamSynchronize(test_stream_), hipSuccess);
                ASSERT_EQ(std::memcmp(actual.data(), replay.data(), actual.size() * sizeof(float)), 0);
            }
        }
    }
#endif
}


/**
 * @brief Compare short prefixes to a first-class native-half unoptimized batch.
 *
 * The B2 reference has identical operands in two request banks and cannot select
 * the B1 register-score specialization. Its retained one-node graph therefore
 * provides an independent canonical implementation even for a one-partition
 * prefix. Both bank outputs must equal the optimized output byte for byte.
 */
TEST_F(Test__ROCmFlashAttentionParity, RegisterScoreShortPrefixesMatchUnoptimizedNativeBatch)
{
#ifndef HAVE_ROCM
    GTEST_SKIP() << "ROCm support is disabled";
#else
    if (!hasROCm()) GTEST_SKIP() << "ROCm not available";
    constexpr int rows = 512, width = 256, capacity = 512;
    struct Heads { int query; int kv; int start; int repetition; };
    for (const auto geometry : std::array<Heads, 6>{{
        {8, 1, 0, 0}, {12, 2, 0, 0}, {16, 2, 0, 0},
        {24, 4, 0, 0}, {8, 2, 8, 8}, {12, 4, 12, 6}}})
    {
        SCOPED_TRACE("short_prefix_query_heads=" + std::to_string(geometry.query));
        const size_t output_elements = static_cast<size_t>(rows) * geometry.query * width;
        const size_t kv_elements = static_cast<size_t>(capacity) * geometry.kv * width;
        const auto query = randomFP32Scaled(output_elements, 0.25f);
        const auto keys = encodeROCmFA2KV(randomFP32Scaled(kv_elements, 0.25f), ROCmFA2KVFormat::FP16, width);
        const auto normal = randomFP32Scaled(kv_elements, 0.25f);
        ScopedHIPAllocation dq, dk, dv, optimized, reference, params;
        ASSERT_TRUE(dq.allocate(2 * output_elements * sizeof(float)));
        ASSERT_TRUE(dk.allocate(2 * keys.size()));
        ASSERT_TRUE(dv.allocate(2 * keys.size()));
        ASSERT_TRUE(optimized.allocate(output_elements * sizeof(float)));
        ASSERT_TRUE(reference.allocate(2 * output_elements * sizeof(float)));
        ASSERT_TRUE(params.allocate(sizeof(attention::AttentionDeviceParams)));
        for (const int bank : {0, 1})
        {
            ASSERT_EQ(hipMemcpyAsync(dq.as<float>() + bank * output_elements, query.data(),
                output_elements * sizeof(float), hipMemcpyHostToDevice, test_stream_), hipSuccess);
            ASSERT_EQ(hipMemcpyAsync(dk.as<uint8_t>() + bank * keys.size(), keys.data(),
                keys.size(), hipMemcpyHostToDevice, test_stream_), hipSuccess);
        }
        ASSERT_EQ(hipStreamSynchronize(test_stream_), hipSuccess);
        /** Retain both graph resources through terminal test observations. */
        struct GraphOwner
        {
            hipGraph_t graph = nullptr;
            hipGraphExec_t exec = nullptr;
            /** Retire executable references before the underlying graph. */
            ~GraphOwner()
            {
                if (exec) (void)hipGraphExecDestroy(exec);
                if (graph) (void)hipGraphDestroy(graph);
            }
        } candidate_graph, reference_graph;
        for (const int batch : {1, 2})
        {
            auto &owner = batch == 1 ? candidate_graph : reference_graph;
            int submitted = -1;
            hipError_t end_status = hipSuccess;
            {
                GraphCaptureGuard guard;
                ASSERT_EQ(hipStreamBeginCapture(test_stream_, hipStreamCaptureModeGlobal), hipSuccess);
                submitted = hipFlashAttn_prefill_fa2_fp16(dq.as<float>(), dk.get(), dv.get(),
                    batch == 1 ? optimized.as<float>() : reference.as<float>(), batch,
                    rows, capacity, geometry.query, geometry.kv, width, true, -1, 0,
                    params.as<attention::AttentionDeviceParams>(), nullptr,
                    static_cast<void *>(test_stream_), geometry.start, geometry.repetition);
                end_status = hipStreamEndCapture(test_stream_, &owner.graph);
            }
            ASSERT_EQ(submitted, 0);
            ASSERT_EQ(end_status, hipSuccess);
            ASSERT_EQ(hipGraphInstantiate(&owner.exec, owner.graph, nullptr, nullptr, 0), hipSuccess);
            size_t count = 0;
            ASSERT_EQ(hipGraphGetNodes(owner.graph, nullptr, &count), hipSuccess);
            ASSERT_EQ(count, 1U);
            hipGraphNode_t node = nullptr;
            ASSERT_EQ(hipGraphGetNodes(owner.graph, &node, &count), hipSuccess);
            hipKernelNodeParams native{};
            ASSERT_EQ(hipGraphKernelNodeGetParams(node, &native), hipSuccess);
            EXPECT_EQ(native.sharedMemBytes, batch == 1 ? 16384U : 26432U);
            EXPECT_EQ(native.gridDim.z, static_cast<unsigned>(batch));
            hipFuncAttributes attributes{};
            ASSERT_EQ(hipFuncGetAttributes(&attributes, native.func), hipSuccess);
            EXPECT_EQ(attributes.localSizeBytes, 0U);
        }
        std::vector<float> actual(output_elements), expected(2 * output_elements);
        for (const int pattern : {0, 1, -1})
        {
            SCOPED_TRACE("short_prefix_V_pattern=" + std::to_string(pattern));
            const auto values = encodeROCmFA2KV(pattern == 0 ? normal :
                std::vector<float>(kv_elements, pattern * 65504.0f), ROCmFA2KVFormat::FP16, width);
            for (const int bank : {0, 1})
                ASSERT_EQ(hipMemcpyAsync(dv.as<uint8_t>() + bank * values.size(), values.data(),
                    values.size(), hipMemcpyHostToDevice, test_stream_), hipSuccess);
            for (const int length : {1, 2, 3, 15, 16, 17, 31, 127, 255, 256, 257, 511, 512, 17, 1})
            {
                SCOPED_TRACE("short_live_KV=" + std::to_string(length));
                attention::AttentionDeviceParams live{
                    .kv_len = length, .kv_stride = capacity,
                    .position_offset = length - std::min(length, 17), .mask_stride = capacity};
                ASSERT_EQ(hipMemcpyAsync(params.get(), &live, sizeof(live),
                    hipMemcpyHostToDevice, test_stream_), hipSuccess);
                ASSERT_EQ(hipMemsetAsync(optimized.get(), 0x7f, actual.size() * sizeof(float), test_stream_), hipSuccess);
                ASSERT_EQ(hipMemsetAsync(reference.get(), 0x7f, expected.size() * sizeof(float), test_stream_), hipSuccess);
                ASSERT_EQ(hipGraphLaunch(candidate_graph.exec, test_stream_), hipSuccess);
                ASSERT_EQ(hipGraphLaunch(reference_graph.exec, test_stream_), hipSuccess);
                ASSERT_EQ(hipMemcpyAsync(actual.data(), optimized.get(), actual.size() * sizeof(float),
                    hipMemcpyDeviceToHost, test_stream_), hipSuccess);
                ASSERT_EQ(hipMemcpyAsync(expected.data(), reference.get(), expected.size() * sizeof(float),
                    hipMemcpyDeviceToHost, test_stream_), hipSuccess);
                ASSERT_EQ(hipStreamSynchronize(test_stream_), hipSuccess);
                ASSERT_FALSE(hasNaNOrInf(actual.data(), actual.size()));
                for (const int bank : {0, 1})
                    ASSERT_EQ(std::memcmp(actual.data(), expected.data() + bank * output_elements,
                        actual.size() * sizeof(float)), 0);
            }
        }
    }
#endif
}

#ifdef HAVE_ROCM
/** @test Direct FP32 admission retains exact global GQA mapping, not local divisibility. */
TEST_F(Test__ROCmFlashAttentionParity, Qwen4ExpTP8DirectFP32ReplicatedHeadMapping)
{
    llaminar2::test::proveReplicatedGQADirectGuard<llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32>>(DeviceId::rocm(0));
}
/** @test Actual captured attention stage retains odd local Q3 over the original full two-KV bank. */
TEST_F(Test__ROCmFlashAttentionParity, Qwen4ExpTP8CapturedReplicatedHeadMapping)
{
    for(const int head_start:{0,3,6,9,12,15,18,21})
        for(const int rows:{1,3})
        {
            runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
                mpi_ctx_,rows,5,3,2,256,"QFN TP8 Q3/fullKV2 original global mapping",ActivationPrecision::FP16,head_start,12);
            if(::testing::Test::HasFatalFailure())return;
        }
}
#endif

#ifdef HAVE_ROCM
namespace
{
/** @brief Immutable public attention geometry retained by the paired QK graphs. */
struct NativeWmmaQKCase
{
    int rows;
    int capacity;
    int query_heads;
    int kv_heads;
    int batch = 1;
    int head_start = 0;
    int repetition = 0;
    ROCmFA2KVFormat format = ROCmFA2KVFormat::FP16;
    int window = -1; ///< Immutable window, independently excluding adaptive Auto.
    bool masked = false; ///< Retain an explicit zero additive-mask operand.
    bool causal = true; ///< Immutable visibility contract.
};

/** @return An admitted native gfx1100 ordinal, or -1 when this proof is unavailable. */
int nativeWmmaQKDevice()
{
    initializeROCmHardwareMetadata();
    for (int ordinal = 0; ordinal < static_cast<int>(rocmHardwareMetadata().size()); ++ordinal)
    {
        const auto &isa = rocmHardwareMetadata().at(ordinal).isa_target;
        if (isa == "gfx1100" || isa.starts_with("gfx1100:")) return ordinal;
    }
    return -1;
}

/**
 * @brief Compare retained native QK engines using the public production FA2 entries.
 * @param ordinal Actual native gfx1100 endpoint, independent of visible-device order.
 * @param c Complete immutable request/head/cache geometry.
 * @param lifecycle Device-published pairs of live KV length and logical query rows.
 * @param context_parallel Also retain the canonical context producer/reducer graphs.
 * @param half_extrema Include both largest finite native-half value banks.
 * @param candidate Requested automatic/native/adaptive Q/K engine compared against Dot2.
 * @param expected_automatic Independently authored automatic query-engine expectation; mandatory for Auto.
 *
 * Each graph owns a distinct output and context-summary bank. Explicit Dot2
 * is the arithmetic authority even after Automatic installs measured WMMA.
 * Ring repacking preserves the original logical K/V rows, and each wrapped
 * result must equal the contiguous Dot2 witness. All setup and observations
 * remain outside capture; only device-owned parameters change during replay.
 */
void runNativeWmmaQKParity(int ordinal, const NativeWmmaQKCase &c,
    std::span<const std::pair<int,int>> lifecycle, bool context_parallel, bool half_extrema,
    llaminar2::rocm::FlashAttentionQKEngine candidate = llaminar2::rocm::FlashAttentionQKEngine::WmmaFourPlane,
    llaminar2::rocm::FlashAttentionQKEngine expected_automatic = llaminar2::rocm::FlashAttentionQKEngine::Automatic)
{
    namespace policy = llaminar2::rocm::fa2_policy;
    using Engine = llaminar2::rocm::FlashAttentionQKEngine;
    const bool automatic = candidate == Engine::Automatic;
    ASSERT_FALSE(automatic && expected_automatic == Engine::Automatic);
    constexpr int width = 256;
    const auto device = DeviceId::rocm(ordinal);
    auto &worker = GPUDeviceContextPool::instance().getContext(device);
    worker.submitAndWait([&]
    {
        SCOPED_TRACE(::testing::Message() << "M=" << c.rows << " capacity=" << c.capacity
            << " Q=" << c.query_heads << " KV=" << c.kv_heads << " batch=" << c.batch
            << " format=" << rocmFA2KVFormatName(c.format));
        // Auto explicitly shadows this diagnostic request while recording.
        // Existing captured graphs subsequently ignore every host TLS scope.
        llaminar2::rocm::ScopedFlashAttentionQKEngine enclosing(Engine::WmmaFourPlane);
        auto *backend = getBackendFor(device);
        void *const stream = worker.defaultStream();
        const auto native_stream = static_cast<hipStream_t>(stream);
        ASSERT_NE(backend,nullptr);
        ASSERT_NE(stream,nullptr);
        ASSERT_FALSE(lifecycle.empty());
        const size_t output_elements = size_t(c.batch) * c.rows * c.query_heads * width;
        const size_t kv_elements = size_t(c.batch) * c.capacity * c.kv_heads * width;
        std::vector<float> query(output_elements), keys(kv_elements), values(kv_elements);
        // Distinct request/head words expose batch and replicated-GQA addressing.
        for (size_t i = 0; i < keys.size(); ++i)
            keys[i] = std::sin(float(i % 32749) * .031f) * .23f;
        const auto encoded_keys = encodeROCmFA2KV(keys,c.format,width);
        ASSERT_FALSE(encoded_keys.empty());
        const size_t request_bytes = encoded_keys.size() / c.batch;
        const size_t row_bytes = request_bytes / c.capacity;
        std::vector<uint8_t> physical_keys(encoded_keys.size()), physical_values(encoded_keys.size());
        std::array<std::vector<float>,4> observed;
        for (auto &bank : observed) bank.resize(output_elements);
        std::vector<float> linear_reference(output_elements), repeated(output_elements);
        ScopedHIPAllocation dq, dk, dv, parameters, mask;
        std::array<ScopedHIPAllocation,4> outputs;
        std::array<ScopedHIPAllocation,2> partial, partial_m, partial_l;
        ASSERT_TRUE(dq.allocate(query.size()*sizeof(float)));
        ASSERT_TRUE(dk.allocate(encoded_keys.size()));
        ASSERT_TRUE(dv.allocate(encoded_keys.size()));
        ASSERT_TRUE(parameters.allocate(sizeof(attention::AttentionDeviceParams)));
        if (c.masked)
        {
            const size_t mask_bytes = size_t(c.rows)*c.capacity*sizeof(float);
            ASSERT_TRUE(mask.allocate(mask_bytes));
            ASSERT_EQ(hipMemsetAsync(mask.get(),0,mask_bytes,native_stream),hipSuccess);
        }
        const int graph_count = context_parallel ? 4 : 2;
        for (int path = 0; path < graph_count; ++path)
            ASSERT_TRUE(outputs[path].allocate(output_elements*sizeof(float)));
        const auto physical = llaminar2::rocm::queryROCmFlashAttentionDeviceProperties(ordinal);
        const TensorType cache_type = c.format == ROCmFA2KVFormat::FP32 ? TensorType::FP32 :
            c.format == ROCmFA2KVFormat::FP16 ? TensorType::FP16 :
            c.format == ROCmFA2KVFormat::BF16 ? TensorType::BF16 : TensorType::Q8_1;
        const auto plan = policy::selectROCmFA2PrefillParallelPlan({
            .batch_size = c.batch, .query_rows = c.rows, .local_query_heads = c.query_heads,
            .head_dim = width, .kv_capacity = c.capacity,
            .compute_unit_count = physical.compute_unit_count, .lds_capacity_bytes = physical.lds_capacity_bytes,
            .requested_axis = attention::AttentionPrefillParallelAxis::KeyValueContext,
            .kv_format = cache_type,
            .visibility = policy::ROCmFA2VisibilityPolicy::CausalFullContext});
        if (context_parallel)
        {
            ASSERT_TRUE(plan.valid);
            ASSERT_TRUE(plan.usesContextParallelism());
            for (int path = 0; path < 2; ++path)
            {
                ASSERT_TRUE(partial[path].allocate(plan.partial_output_bytes));
                ASSERT_TRUE(partial_m[path].allocate(plan.partial_m_bytes));
                ASSERT_TRUE(partial_l[path].allocate(plan.partial_l_bytes));
            }
        }
        std::array<std::unique_ptr<IGPUGraphCapture>,4> graphs;
        // The observation boundary precedes graph, buffer and source retirement
        // on every assertion/exception exit, including a disabled-node control.
        auto drain = [&](void *) { (void)backend->synchronizeStream(stream,ordinal); };
        std::unique_ptr<void,decltype(drain)> completion(&worker,drain);
        const auto launch = [&](int path)
        {
            const auto *params = parameters.as<attention::AttentionDeviceParams>();
            if (path >= 2)
            {
                const int bank = path - 2;
                const auto submit = [&](auto entry)
                {
                    return entry(dq.as<float>(),dk.get(),dv.get(),outputs[path].as<float>(),
                        partial[bank].as<float>(),partial_m[bank].as<float>(),partial_l[bank].as<float>(),
                        c.batch,c.rows,c.capacity,c.query_heads,c.kv_heads,width,c.causal,c.window,0,params,mask.as<float>(),
                        policy::kROCmFA2CanonicalContextPartitionKeys,plan.max_context_partitions,
                        plan.context_partition_slots,plan.context_phase_block_slots,1,
                        plan.reducer_dimension_wavefronts,plan.reducer_block_slots,stream,c.head_start,c.repetition);
                };
                switch (c.format)
                {
                case ROCmFA2KVFormat::FP32: return submit(hipFlashAttn_prefill_fa2_context_parallel);
                case ROCmFA2KVFormat::FP16: return submit(hipFlashAttn_prefill_fa2_fp16_context_parallel);
                case ROCmFA2KVFormat::BF16: return submit(hipFlashAttn_prefill_fa2_bf16_context_parallel);
                case ROCmFA2KVFormat::Q8_1: return submit(hipFlashAttn_prefill_fa2_q8_1_context_parallel);
                }
            }
            switch (c.format)
            {
            case ROCmFA2KVFormat::FP32:
                return hipFlashAttn_prefill_fa2(dq.as<float>(),dk.as<float>(),dv.as<float>(),outputs[path].as<float>(),
                    c.batch,c.rows,c.capacity,c.query_heads,c.kv_heads,width,c.causal,c.window,0,params,mask.as<float>(),stream,c.head_start,c.repetition);
            case ROCmFA2KVFormat::FP16:
                return hipFlashAttn_prefill_fa2_fp16(dq.as<float>(),dk.get(),dv.get(),outputs[path].as<float>(),
                    c.batch,c.rows,c.capacity,c.query_heads,c.kv_heads,width,c.causal,c.window,0,params,mask.as<float>(),stream,c.head_start,c.repetition);
            case ROCmFA2KVFormat::BF16:
                return hipFlashAttn_prefill_fa2_bf16(dq.as<float>(),dk.get(),dv.get(),outputs[path].as<float>(),
                    c.batch,c.rows,c.capacity,c.query_heads,c.kv_heads,width,c.causal,c.window,0,params,mask.as<float>(),stream,c.head_start,c.repetition);
            case ROCmFA2KVFormat::Q8_1:
                return hipFlashAttn_prefill_fa2_q8_1(dq.as<float>(),dk.get(),dv.get(),outputs[path].as<float>(),
                    c.batch,c.rows,c.capacity,c.query_heads,c.kv_heads,width,c.causal,c.window,0,params,mask.as<float>(),stream,c.head_start,c.repetition);
            }
            return -1;
        };
        const attention::AttentionDeviceParams initial{.kv_len = c.capacity, .kv_stride = c.capacity,
            .position_offset = c.capacity-c.rows, .mask_stride = c.capacity};
        ASSERT_TRUE(backend->hostToDevice(parameters.get(),&initial,sizeof(initial),ordinal,stream));
        ASSERT_TRUE(backend->hostToDevice(dk.get(),encoded_keys.data(),encoded_keys.size(),ordinal,stream));
        const auto initial_values = encodeROCmFA2KV(values,c.format,width);
        ASSERT_TRUE(backend->hostToDevice(dv.get(),initial_values.data(),initial_values.size(),ordinal,stream));
        ASSERT_TRUE(backend->hostToDevice(dq.get(),query.data(),query.size()*sizeof(float),ordinal,stream));
        const auto submissions = [&](const char *engine_name = nullptr) {
            double total = 0;
            for (const auto &record : PerfStatsCollector::snapshot({"gpu_graph_inventory"}))
                if (record.name == "rocm_fa2_qk_kernel_submissions" &&
                    (!engine_name || record.tags.at("qk_engine") == engine_name)) total += record.value;
            return total;
        };
        for (int path = 0; path < graph_count; ++path)
        {
            llaminar2::rocm::ScopedFlashAttentionQKEngine engine(path % 2 ? candidate : Engine::OrderedDot2);
            ASSERT_EQ(launch(path),0);
            ASSERT_TRUE(backend->synchronizeStream(stream,ordinal));
            graphs[path] = worker.createGraphCapture(stream);
            ASSERT_NE(graphs[path],nullptr);
            const Engine expected_engine = path % 2 == 0 ? Engine::OrderedDot2 : automatic
                ? (path >= 2 ? Engine::OrderedDot2 : expected_automatic) : candidate;
            const char *expected_name = llaminar2::rocm::flashAttentionQKEngineName(expected_engine);
            const double before = automatic ? submissions(expected_name) : 0;
            ScopedBackendGraphCapture capture(worker,*graphs[path],"native QK engine byte replay");
            ASSERT_TRUE(capture.begin());
            const int status = launch(path);
            capture.finish();
            ASSERT_EQ(status,0);
            if (automatic) ASSERT_EQ(submissions(expected_name)-before,path >= 2 ? 2.0 : 1.0);
            std::vector<GPUGraphKernelNodeInfo> nodes;
            ASSERT_TRUE(graphs[path]->inspectKernelNodes(nodes));
            ASSERT_EQ(nodes.size(),path >= 2 ? 3u : 1u);
            int producers = 0;
            for (const auto &node : nodes)
            {
                ASSERT_EQ(node.local_memory_bytes_per_thread,0u) << node.name;
                if (node.name.find("flash_attention_2_mi50_kernel") == std::string::npos) continue;
                ++producers;
                const bool wmma = node.name.find("Lb1EE") != std::string::npos ||
                    node.name.find(", true>(") != std::string::npos;
                ASSERT_EQ(wmma,expected_engine != Engine::OrderedDot2) << node.name;
                const bool adaptive = node.name.find("FlashAttentionQKBranchPolicyE1ELb1EE") != std::string::npos ||
                    node.name.find("FlashAttentionQKBranchPolicy)1, true>(") != std::string::npos;
                ASSERT_EQ(adaptive,expected_engine == Engine::ContextAdaptive) << node.name;
                ASSERT_EQ(node.block_x,256u) << node.name;
                ASSERT_GT(node.max_active_blocks_per_sm,0u) << node.name;
            }
            ASSERT_GE(producers,1);
            ASSERT_TRUE(graphs[path]->instantiate());
        }
        const double captured_submissions = automatic ? submissions() : 0;
        if (automatic)
        {
            bool found = false;
            for (const auto &record : PerfStatsCollector::snapshot({"gpu_graph_inventory"}))
                if (record.name == "rocm_fa2_qk_kernel_submissions" &&
                    record.tags.at("qk_engine") == llaminar2::rocm::flashAttentionQKEngineName(expected_automatic))
                {
                    found = true;
                    EXPECT_EQ(record.tags.at("visible_kv_heads"),std::to_string(c.kv_heads));
                    EXPECT_EQ(record.tags.at("head_start"),std::to_string(c.head_start));
                    EXPECT_EQ(record.tags.at("replicated_gqa_n_rep"),std::to_string(c.repetition));
                    EXPECT_EQ(record.tags.at("query_rows"),std::to_string(c.rows));
                    EXPECT_EQ(record.tags.at("kv_capacity"),std::to_string(c.capacity));
                    EXPECT_EQ(record.tags.at("qk_branch_policy"),expected_automatic == Engine::ContextAdaptive
                        ? "device_live_prefix" : "unconditional");
                }
            ASSERT_TRUE(found);
        }
        const auto poison = [&](int path)
        {
            ASSERT_EQ(hipMemsetAsync(outputs[path].get(),0x7f,output_elements*sizeof(float),native_stream),hipSuccess);
            if (path >= 2)
            {
                const int bank = path-2;
                ASSERT_EQ(hipMemsetAsync(partial[bank].get(),0x7f,plan.partial_output_bytes,native_stream),hipSuccess);
                ASSERT_EQ(hipMemsetAsync(partial_m[bank].get(),0x7f,plan.partial_m_bytes,native_stream),hipSuccess);
                ASSERT_EQ(hipMemsetAsync(partial_l[bank].get(),0x7f,plan.partial_l_bytes,native_stream),hipSuccess);
            }
        };
        const int generations = half_extrema ? 3 : 2;
        for (int generation = 0; generation < generations; ++generation)
        {
            SCOPED_TRACE("activation_generation="+std::to_string(generation));
            for (size_t i = 0; i < query.size(); ++i)
                query[i] = std::sin(float(i % 8191 + generation*37)*.017f)*.37f;
            for (size_t i = 0; i < values.size(); ++i)
                values[i] = half_extrema && generation ? (generation == 1 ? 65504.f : -65504.f) :
                    std::cos(float(i % 32749 + generation*19)*.023f)*.31f;
            const auto encoded_values = encodeROCmFA2KV(values,c.format,width);
            ASSERT_EQ(encoded_values.size(),encoded_keys.size());
            ASSERT_TRUE(backend->hostToDevice(dq.get(),query.data(),query.size()*sizeof(float),ordinal,stream));
            for (const auto [length,logical_rows] : lifecycle)
            {
                SCOPED_TRACE("live_KV="+std::to_string(length)+" logical_queries="+std::to_string(logical_rows));
                ASSERT_GT(length,0);
                ASSERT_LE(length,c.capacity);
                ASSERT_GT(logical_rows,0);
                ASSERT_LE(logical_rows,std::min(length,c.rows));
                for (const auto [origin, ring_capacity] : std::array<std::pair<int,int>,3>{{
                    {0,0}, {0,c.capacity}, {c.capacity-13,c.capacity}}})
                {
                    SCOPED_TRACE("ring_origin="+std::to_string(origin));
                    for (int request = 0; request < c.batch; ++request)
                        for (int row = 0; row < c.capacity; ++row)
                        {
                            const size_t source = size_t(request)*request_bytes+size_t(row)*row_bytes;
                            const size_t destination = size_t(request)*request_bytes+size_t((origin+row)%c.capacity)*row_bytes;
                            std::memcpy(physical_keys.data()+destination,encoded_keys.data()+source,row_bytes);
                            std::memcpy(physical_values.data()+destination,encoded_values.data()+source,row_bytes);
                        }
                    ASSERT_TRUE(backend->hostToDevice(dk.get(),physical_keys.data(),physical_keys.size(),ordinal,stream));
                    ASSERT_TRUE(backend->hostToDevice(dv.get(),physical_values.data(),physical_values.size(),ordinal,stream));
                    const attention::AttentionDeviceParams live{.kv_len=length,.kv_stride=c.capacity,
                        .position_offset=length-logical_rows,.mask_stride=c.capacity,
                        .ring_row_origin=origin,.ring_row_capacity=ring_capacity};
                    ASSERT_TRUE(backend->hostToDevice(parameters.get(),&live,sizeof(live),ordinal,stream));
                    for (int path = 0; path < graph_count; ++path)
                    {
                        SCOPED_TRACE("graph_path="+std::to_string(path));
                        ASSERT_NO_FATAL_FAILURE(poison(path));
                        ASSERT_TRUE(graphs[path]->launch());
                        ASSERT_TRUE(backend->deviceToHost(observed[path].data(),outputs[path].get(),
                            output_elements*sizeof(float),ordinal,stream));
                        ASSERT_TRUE(backend->synchronizeStream(stream,ordinal));
                        ASSERT_FALSE(hasNaNOrInf(observed[path].data(),output_elements));
                        if (path == 0 && origin == 0) linear_reference = observed[path];
                        ASSERT_EQ(std::memcmp(observed[path].data(),linear_reference.data(),output_elements*sizeof(float)),0)
                            << "native QK engine or ring addressing changed the explicit Dot2 bytes";
                    }
                    // Repeated dirty replay cannot depend on the previous candidate's output.
                    ASSERT_NO_FATAL_FAILURE(poison(1));
                    ASSERT_TRUE(graphs[1]->launch());
                    ASSERT_TRUE(backend->deviceToHost(repeated.data(),outputs[1].get(),output_elements*sizeof(float),ordinal,stream));
                    ASSERT_TRUE(backend->synchronizeStream(stream,ordinal));
                    ASSERT_EQ(std::memcmp(repeated.data(),linear_reference.data(),output_elements*sizeof(float)),0);
                }
            }
        }
        if (automatic) EXPECT_EQ(submissions(),captured_submissions)
            << "retained replay must not fabricate host kernel submissions";
    });
}
} // namespace

/** @test Automatic records one adaptive kernel and crosses its live threshold without recapture. */
TEST(ROCmFlashAttentionAutomaticQK, CapturedThresholdResetCountersAndStorageByteExact)
{
    const int ordinal = nativeWmmaQKDevice();
    if (ordinal < 0) GTEST_SKIP() << "Native gfx1100 is not visible";
    QKSubmissionObservation evidence;
    ASSERT_TRUE(PerfStatsCollector::isRecordFamilyEnabled(
        "gpu_graph_inventory", "rocm_fa2_qk_kernel_submissions"));
    constexpr std::array<std::pair<int,int>,11> lifecycle{{{512,512},{1023,512},{1024,512},
        {1025,512},{8192,512},{8193,512},{65536,512},{65536,17},{512,1},{512,512},{1024,512}}};
    for (const auto [query_heads,kv_heads] : std::array<std::pair<int,int>,2>{{{12,2},{8,1}}})
    {
        PerfStatsCollector::reset();
        runNativeWmmaQKParity(ordinal,{512,65536,query_heads,kv_heads},lifecycle,true,false,
            llaminar2::rocm::FlashAttentionQKEngine::Automatic,
            llaminar2::rocm::FlashAttentionQKEngine::ContextAdaptive);
        if (::testing::Test::HasFatalFailure()) return;
    }
    PerfStatsCollector::reset();
}

/** @test Every neighboring immutable Auto exclusion records ordered arithmetic and preserves replay bytes. */
TEST(ROCmFlashAttentionAutomaticQK, CapturedImmutableExclusionsByteExact)
{
    const int ordinal = nativeWmmaQKDevice();
    if (ordinal < 0) GTEST_SKIP() << "Native gfx1100 is not visible";
    QKSubmissionObservation evidence;
    ASSERT_TRUE(PerfStatsCollector::isRecordFamilyEnabled(
        "gpu_graph_inventory", "rocm_fa2_qk_kernel_submissions"));
    std::vector<NativeWmmaQKCase> cases{{511,65536,12,2},{513,65536,12,2},
        {512,65535,12,2},{512,65537,12,2},{512,65536,12,2,2},
        {512,65536,6,1},{512,65536,12,4,1,12,6},{512,65536,12,2,1,0,6}};
    for (auto format : {ROCmFA2KVFormat::FP32,ROCmFA2KVFormat::BF16,ROCmFA2KVFormat::Q8_1})
        cases.push_back({512,65536,12,2,1,0,0,format});
    cases.push_back({512,65536,12,2,1,0,0,ROCmFA2KVFormat::FP16,31});
    cases.push_back({512,65536,12,2,1,0,0,ROCmFA2KVFormat::FP16,-1,true});
    cases.push_back({512,65536,12,2,1,0,0,ROCmFA2KVFormat::FP16,-1,false,false});
    for (const auto &c : cases)
    {
        PerfStatsCollector::reset();
        const std::array<std::pair<int,int>,3> lifecycle{{{1024,c.rows},{1025,17},{1024,c.rows}}};
        runNativeWmmaQKParity(ordinal,c,lifecycle,false,false,
            llaminar2::rocm::FlashAttentionQKEngine::Automatic,
            llaminar2::rocm::FlashAttentionQKEngine::OrderedDot2);
        if (::testing::Test::HasFatalFailure()) return;
    }
    PerfStatsCollector::reset();
}

/** @test One adaptive graph preserves bytes through threshold, partial, ring and reset changes. */
TEST(ROCmFlashAttentionAdaptiveQK, CapturedThresholdResetAndStorageByteExact)
{
    const int ordinal = nativeWmmaQKDevice();
    if (ordinal < 0) GTEST_SKIP() << "Native gfx1100 is not visible";
    constexpr std::array<std::pair<int,int>,11> lifecycle{{{512,512},{1023,512},{1024,512},
        {1025,512},{8192,512},{8193,512},{65536,512},{65536,17},{512,1},{512,512},{1024,512}}};
    for (const auto [query_heads,kv_heads] : std::array<std::pair<int,int>,2>{{{12,2},{8,1}}})
    {
        runNativeWmmaQKParity(ordinal,{512,65536,query_heads,kv_heads},lifecycle,false,false,
            llaminar2::rocm::FlashAttentionQKEngine::ContextAdaptive);
        if (::testing::Test::HasFatalFailure()) return;
    }
}

/** @test Every native cache format and request bank retains Dot2 bytes across wrapped tile tails. */
TEST(ROCmFlashAttentionWmmaQK, CapturedAllNativeFormatsAndRingByteExact)
{
    const int ordinal = nativeWmmaQKDevice();
    if (ordinal < 0) GTEST_SKIP() << "Native gfx1100 is not visible";
    constexpr std::array<std::pair<int,int>,8> lifecycle{{{257,17},{1,1},{15,15},{16,16},
        {17,17},{256,16},{257,1},{257,17}}};
    for (const auto format : {ROCmFA2KVFormat::FP32,ROCmFA2KVFormat::FP16,ROCmFA2KVFormat::BF16,ROCmFA2KVFormat::Q8_1})
    {
        runNativeWmmaQKParity(ordinal,{17,257,4,1,1,0,0,format},lifecycle,true,false);
        if (::testing::Test::HasFatalFailure()) return;
    }
    runNativeWmmaQKParity(ordinal,{17,257,3,2,2,11,12},lifecycle,true,false);
}

/** @test Direct and context-partitioned native QK preserve bytes through 64K/reset/partial replay. */
TEST(ROCmFlashAttentionWmmaQK, CapturedContextLifecycleThrough64KByteExact)
{
    const int ordinal = nativeWmmaQKDevice();
    if (ordinal < 0) GTEST_SKIP() << "Native gfx1100 is not visible";
    constexpr std::array<std::pair<int,int>,11> long_lifecycle{{{65536,33},{8191,33},{8192,33},
        {8193,33},{65535,33},{65536,17},{257,16},{17,1},{1,1},{65536,1},{65536,33}}};
    runNativeWmmaQKParity(ordinal,{33,65536,4,1},long_lifecycle,true,false);
    if (::testing::Test::HasFatalFailure()) return;
    constexpr std::array<std::pair<int,int>,7> bucket_lifecycle{{{8193,512},{8192,512},{512,512},
        {17,17},{8193,1},{8193,511},{8193,512}}};
    runNativeWmmaQKParity(ordinal,{512,8193,3,2,1,11,12},bucket_lifecycle,true,false);
}

/** @test Short prefixes retain FP32 totals with both largest finite native-half value signs. */
TEST(ROCmFlashAttentionWmmaQK, ShortPrefixHalfExtremaByteExact)
{
    const int ordinal = nativeWmmaQKDevice();
    if (ordinal < 0) GTEST_SKIP() << "Native gfx1100 is not visible";
    constexpr std::array<std::pair<int,int>,6> lifecycle{{{257,17},{1,1},{16,16},{17,17},{255,1},{257,17}}};
    runNativeWmmaQKParity(ordinal,{17,257,4,1},lifecycle,false,true);
}

/** @test A forced unsupported native ISA or head width records no attention work. */
TEST(ROCmFlashAttentionWmmaQK, ForcedEngineRejectsUnsupportedGeometry)
{
    initializeROCmHardwareMetadata();
    const auto &hardware = rocmHardwareMetadata();
    if (hardware.size() == 0) GTEST_SKIP() << "No native ROCm device is visible";
    std::vector<std::pair<int,int>> rejected;
    bool native_added = false, other_added = false;
    for (int ordinal = 0; ordinal < static_cast<int>(hardware.size()); ++ordinal)
    {
        const auto &isa = hardware.at(ordinal).isa_target;
        const bool native = isa == "gfx1100" || isa.starts_with("gfx1100:");
        if (native && !native_added)
        {
            rejected.emplace_back(ordinal,128);
            native_added = true;
        }
        if (!native && !other_added)
        {
            rejected.emplace_back(ordinal,256);
            other_added = true;
        }
    }
    for (const auto [ordinal,width] : rejected)
    {
        SCOPED_TRACE("rejected native ordinal="+std::to_string(ordinal)+" HD="+std::to_string(width));
        auto &worker = GPUDeviceContextPool::instance().getContext(DeviceId::rocm(ordinal));
        worker.submitAndWait([&]
        {
            constexpr int rows = 17;
            void *const stream = worker.defaultStream();
            ASSERT_NE(stream,nullptr);
            ScopedHIPAllocation q,k,v,output;
            ASSERT_TRUE(q.allocate(size_t(rows)*width*sizeof(float)));
            ASSERT_TRUE(k.allocate(size_t(rows)*width*sizeof(uint16_t)));
            ASSERT_TRUE(v.allocate(size_t(rows)*width*sizeof(uint16_t)));
            ASSERT_TRUE(output.allocate(size_t(rows)*width*sizeof(float)));
            auto graph = worker.createGraphCapture(stream);
            ASSERT_NE(graph,nullptr);
            llaminar2::rocm::ScopedFlashAttentionQKEngine engine(
                llaminar2::rocm::FlashAttentionQKEngine::WmmaFourPlane);
            ScopedBackendGraphCapture capture(worker,*graph,"rejected native QK geometry");
            ASSERT_TRUE(capture.begin());
            const int status = hipFlashAttn_prefill_fa2_fp16(q.as<float>(),k.get(),v.get(),output.as<float>(),
                1,rows,rows,1,1,width,true,-1,0,nullptr,nullptr,stream,0,0);
            capture.finish();
            ASSERT_EQ(status,-1);
            auto *native = dynamic_cast<HIPGraphCapture *>(graph.get());
            ASSERT_NE(native,nullptr);
            size_t nodes = 0;
            ASSERT_EQ(hipGraphGetNodes(native->graph(),nullptr,&nodes),hipSuccess);
            ASSERT_EQ(nodes,0u) << "Unsupported forced work must fail before recording a producer";
        });
    }
}

/**
 * @test ROCm CU-wave GQA-grouped Flash-Decode & Multi-Row SharedKVVerifier are
 *       strictly 0-ULP bit-exact across 120-split Fused LBR, 2-kernel reduce,
 *       serial M=1 vs grouped M=2..16 (including split-stride step boundaries,
 *       partial row tiles, ring wraps, and replicated TP=4 head_start={0,6,12,18}).
 */
TEST(ROCmFlashAttentionGQADecode, Fused120SplitAndGroupedVerifierMultiRowAreSerialByteExact)
{
    initializeROCmHardwareMetadata();
    const auto &hardware = rocmHardwareMetadata();
    if (hardware.size() == 0) GTEST_SKIP() << "No native ROCm device is visible";
    auto &worker = GPUDeviceContextPool::instance().getContext(DeviceId::rocm(0));
    worker.submitAndWait([&]
    {
        hipStream_t stream = static_cast<hipStream_t>(worker.defaultStream());
        ASSERT_NE(stream, nullptr);

        constexpr int kMaxKV = 5200;
        constexpr int kMaxH = 24;
        constexpr int kMaxKVH = 2;
        constexpr int kMaxHD = 256;
        constexpr int kMaxM = 16;
        constexpr int kMaxSplits = 128;

        std::mt19937 rng(20261211);
        std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
        std::vector<float> h_Q(kMaxM * kMaxH * kMaxHD);
        for (float &x : h_Q) x = dist(rng);
        std::vector<float> h_Kf32(size_t(kMaxKV) * kMaxKVH * kMaxHD);
        std::vector<float> h_Vf32(size_t(kMaxKV) * kMaxKVH * kMaxHD);
        std::vector<uint16_t> h_K16(h_Kf32.size()), h_V16(h_Vf32.size());
        std::vector<uint16_t> h_Kbf(h_Kf32.size()), h_Vbf(h_Vf32.size());
        auto floatToBF16 = [](float x) -> uint16_t {
            uint32_t bits = 0;
            std::memcpy(&bits, &x, 4);
            return static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
        };
        for (size_t i = 0; i < h_Kf32.size(); ++i)
        {
            h_Kf32[i] = dist(rng);
            h_Vf32[i] = dist(rng);
            const __half hk = __float2half(h_Kf32[i]);
            const __half hv = __float2half(h_Vf32[i]);
            std::memcpy(&h_K16[i], &hk, 2);
            std::memcpy(&h_V16[i], &hv, 2);
            h_Kbf[i] = floatToBF16(h_Kf32[i]);
            h_Vbf[i] = floatToBF16(h_Vf32[i]);
        }

        ScopedHIPAllocation d_Q, d_Kf32, d_Vf32, d_K16, d_V16, d_Kbf, d_Vbf;
        ScopedHIPAllocation d_O_serial, d_O_fused, d_O_grouped, d_Op, d_mp, d_lp, d_params, d_cnt;
        ASSERT_TRUE(d_Q.allocate(h_Q.size() * sizeof(float)));
        ASSERT_TRUE(d_Kf32.allocate(h_Kf32.size() * sizeof(float)));
        ASSERT_TRUE(d_Vf32.allocate(h_Vf32.size() * sizeof(float)));
        ASSERT_TRUE(d_K16.allocate(h_K16.size() * 2));
        ASSERT_TRUE(d_V16.allocate(h_V16.size() * 2));
        ASSERT_TRUE(d_Kbf.allocate(h_Kbf.size() * 2));
        ASSERT_TRUE(d_Vbf.allocate(h_Vbf.size() * 2));
        ASSERT_TRUE(d_O_serial.allocate(kMaxM * kMaxH * kMaxHD * sizeof(float)));
        ASSERT_TRUE(d_O_fused.allocate(kMaxM * kMaxH * kMaxHD * sizeof(float)));
        ASSERT_TRUE(d_O_grouped.allocate(kMaxM * kMaxH * kMaxHD * sizeof(float)));
        ASSERT_TRUE(d_Op.allocate(size_t(kMaxM) * kMaxH * kMaxSplits * kMaxHD * sizeof(float)));
        ASSERT_TRUE(d_mp.allocate(size_t(kMaxM) * kMaxH * kMaxSplits * sizeof(float)));
        ASSERT_TRUE(d_lp.allocate(size_t(kMaxM) * kMaxH * kMaxSplits * sizeof(float)));
        ASSERT_TRUE(d_params.allocate(kMaxM * sizeof(attention::AttentionDeviceParams)));
        ASSERT_TRUE(d_cnt.allocate(kMaxM * kMaxH * sizeof(unsigned)));

        ASSERT_EQ(hipMemcpyAsync(d_Q.get(), h_Q.data(), h_Q.size() * sizeof(float), hipMemcpyHostToDevice, stream), hipSuccess);
        ASSERT_EQ(hipMemcpyAsync(d_Kf32.get(), h_Kf32.data(), h_Kf32.size() * sizeof(float), hipMemcpyHostToDevice, stream), hipSuccess);
        ASSERT_EQ(hipMemcpyAsync(d_Vf32.get(), h_Vf32.data(), h_Vf32.size() * sizeof(float), hipMemcpyHostToDevice, stream), hipSuccess);
        ASSERT_EQ(hipMemcpyAsync(d_K16.get(), h_K16.data(), h_K16.size() * 2, hipMemcpyHostToDevice, stream), hipSuccess);
        ASSERT_EQ(hipMemcpyAsync(d_V16.get(), h_V16.data(), h_V16.size() * 2, hipMemcpyHostToDevice, stream), hipSuccess);
        ASSERT_EQ(hipMemcpyAsync(d_Kbf.get(), h_Kbf.data(), h_Kbf.size() * 2, hipMemcpyHostToDevice, stream), hipSuccess);
        ASSERT_EQ(hipMemcpyAsync(d_Vbf.get(), h_Vbf.data(), h_Vbf.size() * 2, hipMemcpyHostToDevice, stream), hipSuccess);
        ASSERT_EQ(hipMemsetAsync(d_cnt.get(), 0, kMaxM * kMaxH * sizeof(unsigned), stream), hipSuccess);

        // 1) Fused 120-split & 32-split LBR == 2-kernel Reduce across FP16/BF16/FP32 & HD64/128/256.
        struct FusedCase { int n_h, n_kvh, hd, kv, splits, hs, rep; };
        const std::vector<FusedCase> fused_cases = {
            {6, 1, 256, 5121, 120, 0, 0},
            {12, 1, 256, 5121, 120, 0, 0},
            {6, 2, 256, 5121, 120, 6, 12},
            {6, 2, 256, 5121, 120, 18, 12},
            {6, 1, 128, 5121, 120, 0, 0},
            {6, 1, 64, 5121, 120, 0, 0},
            {8, 1, 256, 5121, 120, 0, 0},
            {6, 1, 256, 595, 32, 0, 0},
            {12, 1, 256, 595, 32, 0, 0},
        };
        for (const auto &fc : fused_cases)
        {
            attention::AttentionDeviceParams hp{};
            hp.kv_len = fc.kv;
            hp.kv_stride = kMaxKV;
            hp.position_offset = fc.kv - 1;
            hp.ring_row_origin = 0;
            hp.ring_row_capacity = 0;
            ASSERT_EQ(hipMemcpyAsync(d_params.get(), &hp, sizeof(hp), hipMemcpyHostToDevice, stream), hipSuccess);

            const size_t out_n = size_t(fc.n_h) * fc.hd;
            std::vector<float> ref(out_n), got(out_n);
            for (int fmt = 0; fmt < 3; ++fmt)
            {
                int rc0 = -1, rc1 = -1;
                if (fmt == 0)
                {
                    rc0 = hipFlashAttn_decode_fp16(d_Q.as<float>(), d_K16.get(), d_V16.get(), d_O_serial.as<float>(),
                        d_Op.as<float>(), d_mp.as<float>(), d_lp.as<float>(),
                        1, fc.kv, fc.n_h, fc.n_kvh, fc.hd, fc.splits,
                        d_params.as<attention::AttentionDeviceParams>(), stream, fc.hs, fc.rep);
                    rc1 = hipFlashAttn_decode_fp16_fused(d_Q.as<float>(), d_K16.get(), d_V16.get(), d_O_fused.as<float>(),
                        d_Op.as<float>(), d_mp.as<float>(), d_lp.as<float>(),
                        1, fc.kv, fc.n_h, fc.n_kvh, fc.hd, fc.splits,
                        d_params.as<attention::AttentionDeviceParams>(), nullptr, nullptr, 0, kMaxKV,
                        d_cnt.as<unsigned>(), stream, fc.hs, fc.rep);
                }
                else if (fmt == 1)
                {
                    rc0 = hipFlashAttn_decode_bf16(d_Q.as<float>(), d_Kbf.get(), d_Vbf.get(), d_O_serial.as<float>(),
                        d_Op.as<float>(), d_mp.as<float>(), d_lp.as<float>(),
                        1, fc.kv, fc.n_h, fc.n_kvh, fc.hd, fc.splits,
                        d_params.as<attention::AttentionDeviceParams>(), stream, fc.hs, fc.rep);
                    rc1 = hipFlashAttn_decode_bf16_fused(d_Q.as<float>(), d_Kbf.get(), d_Vbf.get(), d_O_fused.as<float>(),
                        d_Op.as<float>(), d_mp.as<float>(), d_lp.as<float>(),
                        1, fc.kv, fc.n_h, fc.n_kvh, fc.hd, fc.splits,
                        d_params.as<attention::AttentionDeviceParams>(), nullptr, nullptr, 0, kMaxKV,
                        d_cnt.as<unsigned>(), stream, fc.hs, fc.rep);
                }
                else
                {
                    rc0 = hipFlashAttn_decode_fp32(d_Q.as<float>(), d_Kf32.as<float>(), d_Vf32.as<float>(), d_O_serial.as<float>(),
                        d_Op.as<float>(), d_mp.as<float>(), d_lp.as<float>(),
                        1, fc.kv, fc.n_h, fc.n_kvh, fc.hd, fc.splits,
                        d_params.as<attention::AttentionDeviceParams>(), stream, fc.hs, fc.rep);
                    rc1 = hipFlashAttn_decode_fp32_fused(d_Q.as<float>(), d_Kf32.as<float>(), d_Vf32.as<float>(), d_O_fused.as<float>(),
                        d_Op.as<float>(), d_mp.as<float>(), d_lp.as<float>(),
                        1, fc.kv, fc.n_h, fc.n_kvh, fc.hd, fc.splits,
                        d_params.as<attention::AttentionDeviceParams>(), nullptr, nullptr, 0, kMaxKV,
                        d_cnt.as<unsigned>(), stream, fc.hs, fc.rep);
                }
                ASSERT_EQ(rc0, 0);
                ASSERT_EQ(rc1, 0);
                ASSERT_EQ(hipMemcpyAsync(ref.data(), d_O_serial.get(), out_n * sizeof(float), hipMemcpyDeviceToHost, stream), hipSuccess);
                ASSERT_EQ(hipMemcpyAsync(got.data(), d_O_fused.get(), out_n * sizeof(float), hipMemcpyDeviceToHost, stream), hipSuccess);
                ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
                ASSERT_EQ(std::memcmp(ref.data(), got.data(), out_n * sizeof(float)), 0)
                    << "Fused LBR mismatch fmt=" << fmt << " h=" << fc.n_h << " hd=" << fc.hd
                    << " kv=" << fc.kv << " splits=" << fc.splits << " hs=" << fc.hs;
            }
        }

        // 2) Multi-row SharedKVVerifier (M in {2,3,4,5,7,8,15,16}) == Serial M=1 (memcmp==0!),
        //    covering aligned prefix+tail, split-size step boundary (4804 = 40*120+4), ring wrap, and replicated TP4.
        struct VerifierCase { int M, n_h, n_kvh, hd, max_kv, splits, hs, rep, ring_orig, ring_cap; bool bf16; };
        const std::vector<VerifierCase> v_cases = {
            {16,  6, 1, 256, 5121, 120,  0,  0,    0,    0, false},
            { 8,  6, 1, 256, 5121, 120,  0,  0,    0,    0, false},
            { 7,  6, 1, 256, 4804, 120,  0,  0,    0,    0, false}, // crosses 4800=40*120 split-stride boundary!
            { 5, 12, 1, 256, 5121, 120,  0,  0,    0,    0, false},
            { 3,  6, 1, 256, 5121, 120,  0,  0,    0,    0, false},
            { 2,  6, 1, 128, 5121, 120,  0,  0,    0,    0, false},
            {16,  6, 2, 256, 5121, 120, 12, 12,    0,    0, false}, // replicated TP4 rank 2
            {15,  6, 1, 256, 3950,  32,  0,  0, 3800, 4096, false}, // ring-wrapped + partial tile
            { 8,  6, 1, 256,  595,  32,  0,  0,    0,    0, false},
            { 8,  6, 1, 256, 5121, 120,  0,  0,    0,    0, true }, // BF16 grouped verifier
        };
        for (const auto &vc : v_cases)
        {
            std::vector<attention::AttentionDeviceParams> hp(vc.M);
            for (int r = 0; r < vc.M; ++r)
            {
                hp[r].kv_len = vc.max_kv - (vc.M - 1 - r);
                hp[r].kv_stride = kMaxKV;
                hp[r].position_offset = hp[r].kv_len - 1;
                hp[r].ring_row_origin = vc.ring_orig;
                hp[r].ring_row_capacity = vc.ring_cap;
            }
            const size_t row_elems = size_t(vc.n_h) * vc.hd;
            std::vector<float> serial_out(vc.M * row_elems), grouped_out(vc.M * row_elems);
            for (int r = 0; r < vc.M; ++r)
            {
                ASSERT_EQ(hipMemcpyAsync(d_params.get(), &hp[r], sizeof(hp[r]), hipMemcpyHostToDevice, stream), hipSuccess);
                const float *q_r = d_Q.as<float>() + size_t(r) * row_elems;
                float *o_r = d_O_serial.as<float>() + size_t(r) * row_elems;
                const int rc = vc.bf16
                    ? hipFlashAttn_decode_bf16_fused(q_r, d_Kbf.get(), d_Vbf.get(), o_r,
                          d_Op.as<float>(), d_mp.as<float>(), d_lp.as<float>(),
                          1, hp[r].kv_len, vc.n_h, vc.n_kvh, vc.hd, vc.splits,
                          d_params.as<attention::AttentionDeviceParams>(), nullptr, nullptr, 0, kMaxKV,
                          d_cnt.as<unsigned>(), stream, vc.hs, vc.rep)
                    : hipFlashAttn_decode_fp16_fused(q_r, d_K16.get(), d_V16.get(), o_r,
                          d_Op.as<float>(), d_mp.as<float>(), d_lp.as<float>(),
                          1, hp[r].kv_len, vc.n_h, vc.n_kvh, vc.hd, vc.splits,
                          d_params.as<attention::AttentionDeviceParams>(), nullptr, nullptr, 0, kMaxKV,
                          d_cnt.as<unsigned>(), stream, vc.hs, vc.rep);
                ASSERT_EQ(rc, 0);
            }
            ASSERT_EQ(hipMemcpyAsync(d_params.get(), hp.data(), vc.M * sizeof(hp[0]), hipMemcpyHostToDevice, stream), hipSuccess);
            const int rc_g = vc.bf16
                ? hipFlashAttn_decode_bf16_grouped_verifier_rows(
                      d_Q.as<float>(), d_Kbf.get(), d_Vbf.get(), d_O_grouped.as<float>(),
                      d_Op.as<float>(), d_mp.as<float>(), d_lp.as<float>(),
                      vc.M, vc.max_kv, vc.n_h, vc.n_kvh, vc.hd, vc.splits,
                      d_params.as<attention::AttentionDeviceParams>(), stream, vc.hs, vc.rep)
                : hipFlashAttn_decode_fp16_grouped_verifier_rows(
                      d_Q.as<float>(), d_K16.get(), d_V16.get(), d_O_grouped.as<float>(),
                      d_Op.as<float>(), d_mp.as<float>(), d_lp.as<float>(),
                      vc.M, vc.max_kv, vc.n_h, vc.n_kvh, vc.hd, vc.splits,
                      d_params.as<attention::AttentionDeviceParams>(), stream, vc.hs, vc.rep);
            ASSERT_EQ(rc_g, 0);
            ASSERT_EQ(hipMemcpyAsync(serial_out.data(), d_O_serial.get(), serial_out.size() * sizeof(float), hipMemcpyDeviceToHost, stream), hipSuccess);
            ASSERT_EQ(hipMemcpyAsync(grouped_out.data(), d_O_grouped.get(), grouped_out.size() * sizeof(float), hipMemcpyDeviceToHost, stream), hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
            ASSERT_EQ(std::memcmp(serial_out.data(), grouped_out.data(), serial_out.size() * sizeof(float)), 0)
                << "Grouped verifier != serial M=1: M=" << vc.M << " h=" << vc.n_h
                << " hd=" << vc.hd << " max_kv=" << vc.max_kv << " splits=" << vc.splits
                << " ring=" << vc.ring_cap << " bf16=" << vc.bf16;
        }
    });
}
#endif

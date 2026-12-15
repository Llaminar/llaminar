/**
 * @file Test__CUDAFlashAttentionParity.cpp
 * @brief CUDA attention parity, graph-lifecycle, and grouped-verifier regressions.
 *
 * The suite validates numerical agreement with CPU references where the two
 * backends intentionally use different arithmetic, and raw-byte identity where
 * CUDA production paths must preserve a canonical reduction order.  In
 * particular, grouped MTP verifier rows must equal serial M=1 decode. Ordered
 * HD256 prefill geometries retain their original arithmetic; safeguarded FP16
 * tensor tiles have independent range and retained-replay accuracy checks.
 * Large automatic tensor prefills use compact, capacity-checked summaries and
 * replay device-published context lengths without selecting the legacy body.
 *
 * **Tests**:
 * - Flash Attention 2 (prefill) vs CPU attention
 * - Flash Decoding (decode) vs CPU attention
 * - Head dimensions 64, 128, and Qwen3.6 HD256
 * - GQA configurations (n_heads != n_kv_heads)
 * - FP32 and native FP16 KV-cache inputs
 * - Captured append/attention lifecycle and device-owned runtime parameters
 * - Empty device-owned decode prefixes across all native split-KV kernels
 * - Deterministic capture retains parallel KV splits and serial/grouped bytes
 * - HD256 P@V stripe geometries across short tails and long suffix prefills
 * - Automatic half-producer/cooperative-float storage preserves explicit P/V bytes
 * - Finite additive masks against an independent scaled-dot-product oracle
 * - Context summary vector stores preserve partial head widths and buffer guards
 * - Long varying-score tiles preserve denominator updates across native formats, sharded KV, and replicated TP offsets
 *
 * **Pass Criteria**:
 * - Cosine similarity >= 0.99 (attention is numerically sensitive)
 * - No NaN/Inf in outputs
 * - Relative error < 5% for cross-backend FP32 comparisons
 * - Raw-byte equality for grouped decode and same-arithmetic CUDA variants
 *
 * @author David Sanftenberg
 * @date January 2026
 */

#include <gtest/gtest.h>
#include "../../ReplicatedGQADirectGuardProof.h"

// Include project headers BEFORE CUDATestUtils.h
#include "tensors/Tensors.h"
#include "execution/config/RuntimeConfig.h"
#include "execution/compute_stages/stages/AttentionComputeStage.h"
#include "execution/compute_stages/stages/KVCacheAppendStage.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "kernels/KernelFactory.h"
#include "kernels/cpu/turboquant/TurboQuantContext.h"
#include "transfer/TransferEngine.h"
#include "utils/DebugEnv.h"
#include "utils/MPIContext.h"
#include "utils/PerfStatsCollector.h"
#include "kernels/cpu/CPURingKVCache.h"
#include "tensors/FP16Utils.h"

#ifdef HAVE_CUDA
#include "backends/cuda/CUDABackend.h"
#include "backends/cuda/CUDAGraphCapture.h"
#include "kernels/cuda/attention/CUDAFlashAttentionHardware.h"
#include "kernels/cuda/attention/CUDAFlashAttentionKernelT.h"
#include "kernels/cuda/attention/CUDAFlashAttentionLaunchPolicy.h"
#include "kernels/cuda/attention/CUDATensorPrefillKernels.h"
#include "kernels/cpu/attention/CPUFlashAttentionKernelT.h"
#include "tensors/GpuTensorView.h"
#include <cuda_runtime.h>
#endif

// Now include test utils
#include "../../../../utils/CUDATestUtils.h"
#include "../../../../utils/TestTensorFactory.h"
#include "../../../../utils/DecodeAttentionGraphAssertions.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <array>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cmath>
#include <random>
#include <iostream>
#include <iomanip>
#include <memory>
#include <limits>
#include <filesystem>
#include <string>
#include <utility>
#include <stdexcept>

#if LLAMINAR_CUDA_ATTENTION_PARITY_HAS_CNPY
#include <cnpy.h>
#endif

using namespace llaminar2;
using namespace llaminar2::test::cuda;
using namespace llaminar2::test;

#ifdef HAVE_CUDA
extern "C"
{
    /** @brief Production FP32 split decode, including an empty device-owned prefix. */
    int cudaFlashAttn_decode_fp32(
        const float *, const float *, const float *, float *, float *, float *, float *,
        int, int, int, int, int, int, const attention::AttentionDeviceParams *, void *, int, int, int);
    /** @brief Production FP16 split decode over the same partial-publication contract. */
    int cudaFlashAttn_decode_fp16kv(
        const float *, const void *, const void *, float *, float *, float *, float *,
        int, int, int, int, int, int, const attention::AttentionDeviceParams *, void *, int, int, int);
    /** @brief Production BF16 split decode over the same partial-publication contract. */
    int cudaFlashAttn_decode_bf16kv(
        const float *, const void *, const void *, float *, float *, float *, float *,
        int, int, int, int, int, int, const attention::AttentionDeviceParams *, void *, int, int, int);
    /** @brief Production grouped verifier decode sharing one K/V cache across rows. */
    int cudaFlashAttn_decode_nativekv_grouped_verifier_rows(
        TensorType, const float *, const void *, const void *, float *, float *, float *, float *,
        int, int, int, int, int, int, const attention::AttentionDeviceParams *, void *, int, int, int);
    /** @brief Production batched independent-request native-KV decode. */
    int cudaFlashAttn_decode_nativekv_grouped_request_rows(
        TensorType, const float *, const void *, const void *, float *, float *, float *, float *,
        int, int, int, int, int, int, const attention::AttentionDeviceParams *, void *, int, int, int);
    /** @brief Production packed Q8_1 split decode over the same partial-publication contract. */
    int cudaFlashAttn_decode_q8_1(
        const float *, const void *, const void *, float *, float *, float *, float *,
        int, int, int, int, int, int, const attention::AttentionDeviceParams *, void *, int, int, int);
    /** @brief Production fused TQ8-K/TQ4-V split decode with physical block sizes. */
    int cudaFlashAttn_decode_tqkv(
        const float *, float *, float *, float *, float *, const void *, const void *,
        const float *, const float *, int, int, int, int, int, int, int, int, int, int,
        const attention::AttentionDeviceParams *, void *, int, int, int);

    /** @brief Launch the production CUDA FA2 path over FP32 K/V storage. */
    int cudaFlashAttn_prefill_fa2(
        const float *Q,
        const float *K,
        const float *V,
        float *O,
        int batch_size,
        int seq_len,
        int kv_len,
        int n_heads,
        int n_kv_heads,
        int head_dim,
        bool causal,
        int window_size,
        int position_offset,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const float *mask,
        void *stream,
        int device_idx,
        int head_start,
        int gqa_n_rep);

    /** @brief Launch the production CUDA FA2 path over native FP16 K/V storage. */
    int cudaFlashAttn_prefill_fa2_fp16kv(
        const float *Q,
        const void *K_fp16,
        const void *V_fp16,
        float *O,
        int batch_size,
        int seq_len,
        int kv_len,
        int n_heads,
        int n_kv_heads,
        int head_dim,
        bool causal,
        int window_size,
        int position_offset,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const float *mask,
        void *stream,
        int device_idx,
        int head_start,
        int gqa_n_rep);

    /** @brief Launch fixed K/V partitions as ordered captured graph nodes. */
    int cudaFlashAttn_prefill_fa2_fp16kv_partitioned_sequence(
        const float *Q,
        const void *K_fp16,
        const void *V_fp16,
        float *O,
        float *O_partial,
        float *m_partial,
        float *l_partial,
        int batch_size,
        int seq_len,
        int kv_len,
        int n_heads,
        int n_kv_heads,
        int head_dim,
        bool causal,
        int window_size,
        int position_offset,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const float *mask,
        int context_partition_size,
        int max_context_partitions,
        int context_partition_slots,
        int device_direct_partition_limit,
        int reducer_dimension_warps,
        void *capture_conditional,
        void *stream,
        int device_idx,
        int head_start,
        int gqa_n_rep);

    /** @brief Launch fixed K/V partitions over native FP32 cache storage. */
    int cudaFlashAttn_prefill_fa2_context_parallel(
        const float *Q,
        const float *K,
        const float *V,
        float *O,
        float *O_partial,
        float *m_partial,
        float *l_partial,
        int batch_size,
        int seq_len,
        int kv_len,
        int n_heads,
        int n_kv_heads,
        int head_dim,
        bool causal,
        int window_size,
        int position_offset,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const float *mask,
        int context_partition_size,
        int max_context_partitions,
        int context_partition_slots,
        int device_direct_partition_limit,
        int reducer_dimension_warps,
        void *capture_conditional,
        void *stream,
        int device_idx,
        int head_start,
        int gqa_n_rep);

    /** @brief Launch fixed K/V partitions as one context-parallel grid. */
    int cudaFlashAttn_prefill_fa2_fp16kv_context_parallel(
        const float *Q,
        const void *K_fp16,
        const void *V_fp16,
        float *O,
        float *O_partial,
        float *m_partial,
        float *l_partial,
        int batch_size,
        int seq_len,
        int kv_len,
        int n_heads,
        int n_kv_heads,
        int head_dim,
        bool causal,
        int window_size,
        int position_offset,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const float *mask,
        int context_partition_size,
        int max_context_partitions,
        int context_partition_slots,
        int device_direct_partition_limit,
        int reducer_dimension_warps,
        void *capture_conditional,
        void *stream,
        int device_idx,
        int head_start,
        int gqa_n_rep);

    /** @brief Native BF16 uses the same typed pointer ABI as FP16 prefill. */
    decltype(cudaFlashAttn_prefill_fa2_fp16kv) cudaFlashAttn_prefill_fa2_bf16kv;
    /** @brief Native BF16 retains the same fixed-context transaction ABI. */
    decltype(cudaFlashAttn_prefill_fa2_fp16kv_context_parallel)
        cudaFlashAttn_prefill_fa2_bf16kv_context_parallel;
}
#endif

namespace
{
    /**
     * @brief Restore one temporary process environment setting on scope exit.
     *
     * PerfStats deliberately observes the live environment so an integration
     * test can enable evidence collection without mutating cached runtime
     * configuration shared by unrelated cases in this large binary.
     */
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


    /**
     * @brief Temporarily select one exact CUDA FA2 query-row partition.
     *
     * The production launcher consumes this capture-time setting before graph
     * construction.  The parity sweep changes it between ordinary production
     * launches and restores the process configuration on every exit path.
     */
    class ScopedFA2QueryWarpGroupPolicy final
    {
    public:
        ScopedFA2QueryWarpGroupPolicy()
            : original_(mutableDebugEnv().attention.cuda_fa2_q_warp_groups)
        {
        }

        ~ScopedFA2QueryWarpGroupPolicy()
        {
            mutableDebugEnv().attention.cuda_fa2_q_warp_groups = original_;
        }

        ScopedFA2QueryWarpGroupPolicy(
            const ScopedFA2QueryWarpGroupPolicy &) = delete;
        ScopedFA2QueryWarpGroupPolicy &operator=(
            const ScopedFA2QueryWarpGroupPolicy &) = delete;

        /**
         * @brief Select the compiled grouping consumed by the next launch.
         * @param query_warp_groups Exact positive query-group count.
         */
        void select(int query_warp_groups)
        {
            mutableDebugEnv().attention.cuda_fa2_q_warp_groups =
                query_warp_groups;
        }

    private:
        int original_ = 0;
    };

    /**
     * @brief Temporarily select one exact CUDA FA2 physical K/V load tile.
     *
     * A physical tile controls cooperative global-to-shared-memory traffic and
     * CTA barrier frequency.  It must not control the online-softmax reduction
     * tree: production consumes every physical tile as ordered 16-key
     * arithmetic microtiles.  The parity sweep therefore changes this
     * capture-time setting independently of query partitioning and restores
     * the process configuration on every exit path.
     */
    class ScopedFA2TileKVPolicy final
    {
    public:
        ScopedFA2TileKVPolicy()
            : original_(mutableDebugEnv().attention.cuda_fa2_tile_kv)
        {
        }

        ~ScopedFA2TileKVPolicy()
        {
            mutableDebugEnv().attention.cuda_fa2_tile_kv = original_;
        }

        ScopedFA2TileKVPolicy(const ScopedFA2TileKVPolicy &) = delete;
        ScopedFA2TileKVPolicy &operator=(const ScopedFA2TileKVPolicy &) = delete;

        /**
         * @brief Select the physical K/V tile consumed by the next launch.
         * @param tile_kv Supported positive K/V tile width in cache rows.
         */
        void select(int tile_kv)
        {
            mutableDebugEnv().attention.cuda_fa2_tile_kv = tile_kv;
        }

    private:
        int original_ = 0;
    };

#ifdef HAVE_CUDA
    /**
     * @brief RAII owner for setup-only CUDA memory used by focused parity cases.
     *
     * Production graph execution never allocates dynamically.  This small test
     * owner keeps fixture setup exception-safe without obscuring that all
     * candidate launches reuse the same stable device pointers.
     */
    class ScopedCUDAAllocation final
    {
    public:
        ScopedCUDAAllocation() = default;
        ~ScopedCUDAAllocation()
        {
            if (pointer_)
                (void)cudaFree(pointer_);
        }

        ScopedCUDAAllocation(const ScopedCUDAAllocation &) = delete;
        ScopedCUDAAllocation &operator=(const ScopedCUDAAllocation &) = delete;

        /**
         * @brief Allocate the persistent test buffer once before any launch.
         * @param bytes Required capacity in bytes.
         * @return True when CUDA returned a stable allocation.
         */
        bool allocate(size_t bytes)
        {
            return !pointer_ && bytes > 0 &&
                   cudaMalloc(&pointer_, bytes) == cudaSuccess;
        }

        /** @brief Return the untyped device pointer accepted by CUDA APIs. */
        [[nodiscard]] void *get() const { return pointer_; }

        /** @brief Return the allocation interpreted as a typed device pointer. */
        template <typename T>
        [[nodiscard]] T *as() const
        {
            return static_cast<T *>(pointer_);
        }

    private:
        void *pointer_ = nullptr;
    };
#endif

    /**
     * @brief Temporarily select an explicit HD256 CUDA FA2 P@V geometry.
     *
     * Production captures the stable default once while constructing a graph.
     * The parity tournament deliberately changes the same typed configuration
     * between launches so every compiled geometry can be compared against the
     * historical one-warp arithmetic without adding a test-only kernel entry
     * point.  Destruction restores the process configuration even when a
     * fatal GoogleTest assertion returns early from the test body.
     */
    class ScopedFA2HD256PVWarpPolicy final
    {
    public:
        ScopedFA2HD256PVWarpPolicy()
            : original_(mutableDebugEnv().attention.cuda_fa2_hd256_pv_warps)
        {
        }

        ~ScopedFA2HD256PVWarpPolicy()
        {
            mutableDebugEnv().attention.cuda_fa2_hd256_pv_warps = original_;
        }

        ScopedFA2HD256PVWarpPolicy(const ScopedFA2HD256PVWarpPolicy &) = delete;
        ScopedFA2HD256PVWarpPolicy &operator=(const ScopedFA2HD256PVWarpPolicy &) = delete;

        /**
         * @brief Select the geometry consumed by the next production launch.
         * @param pv_warps Number of P@V stripe warps per 16-row Q group.
         */
        void select(int pv_warps)
        {
            mutableDebugEnv().attention.cuda_fa2_hd256_pv_warps = pv_warps;
        }

    private:
        int original_;
    };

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
     * @brief Assert that grouped verifier output is byte-identical to serial decode.
     *
     * MTP verifier rows are not ordinary approximate attention outputs: every
     * row is eligible to be published into live speculative state.  For those
     * rows, "close enough" would let grouped decode drift from the canonical
     * serial M=1 path and eventually poison KV publication, logits, and token
     * acceptance.  This helper therefore compares the raw FP32 bytes and only
     * uses cosine/L2/max-error numbers as diagnostics when equality fails.
     *
     * @param actual Grouped verifier row produced by the production CUDA path.
     * @param expected Serial M=1 decode row produced by the same CUDA kernel.
     * @param count Number of FP32 elements in the row.
     * @param label Human-readable context included in the assertion failure.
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
        for (; first < count; ++first)
        {
            if (std::memcmp(actual + first, expected + first, sizeof(float)) != 0)
                break;
        }

        double max_abs = 0.0;
        size_t max_index = 0;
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
               << " max_abs=" << max_abs
               << " max_index=" << max_index;
    }

    /**
     * @brief Load a float32 or float64 NumPy snapshot into a flat FP32 vector.
     *
     * The Qwen3.6 MoE classic parity suite writes stage snapshots as `.npy`
     * files. Loading them here lets the CUDA attention kernel replay the exact
     * Q/K/V tensors from the first full-attention layer, so a large-model math
     * failure has a small kernel-level reproducer.
     */
    std::vector<float> loadNpyFloatSnapshot(const std::filesystem::path &path)
    {
#if LLAMINAR_CUDA_ATTENTION_PARITY_HAS_CNPY
        const cnpy::NpyArray arr = cnpy::npy_load(path.string());
        std::vector<float> data;
        if (arr.word_size == sizeof(float))
        {
            const float *ptr = arr.data<float>();
            data.assign(ptr, ptr + arr.num_vals);
        }
        else if (arr.word_size == sizeof(double))
        {
            const double *ptr = arr.data<double>();
            data.resize(arr.num_vals);
            for (size_t i = 0; i < arr.num_vals; ++i)
            {
                data[i] = static_cast<float>(ptr[i]);
            }
        }
        return data;
#else
        (void)path;
        return {};
#endif
    }

#ifdef HAVE_CUDA
    /**
     * @brief Diagnostic facade that forbids legacy scalar cache reads on GPU.
     *
     * Production GPU attention must consume the cache's stable request-batched
     * device view and canonical device sequence count.  It must never recover
     * by querying a synchronous scalar count or by asking for a host-sized
     * tensor wrapper.  This facade delegates every graph-native operation to a
     * real CUDA ring cache while poisoning the retired scalar interfaces.  A
     * focused integration test can therefore prove that the real production
     * path remains fully device-owned without reaching into cache internals.
     */
    class DeviceOwnedCacheHostReadTrap final : public IKVCache
    {
    public:
        explicit DeviceOwnedCacheHostReadTrap(IKVCache &delegate)
            : delegate_(delegate)
        {
        }

        ActivationPrecision k_precision() const override
        {
            return delegate_.k_precision();
        }

        ActivationPrecision v_precision() const override
        {
            return delegate_.v_precision();
        }

        int get_cached_tokens(int, int = 0) const override
        {
            ++forbidden_scalar_read_count_;
            return 1;
        }

        int max_seq_len() const override
        {
            return delegate_.max_seq_len();
        }

        int n_layers() const override
        {
            return delegate_.n_layers();
        }

        int first_layer_index() const override
        {
            return delegate_.first_layer_index();
        }

        TensorLayout kv_layout() const override
        {
            return delegate_.kv_layout();
        }

        const int *deviceCachedTokenCountPtr(int layer, int seq_idx = 0) const override
        {
            return delegate_.deviceCachedTokenCountPtr(layer, seq_idx);
        }

        const int *deviceRingHeadPtr(int layer, int seq_idx = 0) const override
        {
            return delegate_.deviceRingHeadPtr(layer, seq_idx);
        }

        bool get_kv(int, int, ITensor **out_k, ITensor **out_v,
                    int *out_kv_len = nullptr) override
        {
            ++forbidden_scalar_read_count_;
            if (out_k)
                *out_k = nullptr;
            if (out_v)
                *out_v = nullptr;
            if (out_kv_len)
                *out_kv_len = 0;
            return false;
        }

        bool get_kv(int, int, const ITensor **out_k, const ITensor **out_v,
                    int *out_kv_len = nullptr) const override
        {
            ++forbidden_scalar_read_count_;
            if (out_k)
                *out_k = nullptr;
            if (out_v)
                *out_v = nullptr;
            if (out_kv_len)
                *out_kv_len = 0;
            return false;
        }

        bool append(int layer, int seq_idx,
                    const ITensor *K, const ITensor *V,
                    int num_tokens) override
        {
            return delegate_.append(layer, seq_idx, K, V, num_tokens);
        }

        bool appendWithStream(int layer, int seq_idx,
                              const ITensor *K, const ITensor *V,
                              int num_tokens, void *gpu_stream) override
        {
            return delegate_.appendWithStream(
                layer, seq_idx, K, V, num_tokens, gpu_stream);
        }

        bool isGraphCaptureReady() const override
        {
            return delegate_.isGraphCaptureReady();
        }

        bool bindGraphAppendCountSource(
            int layer,
            int seq_idx,
            const int32_t *append_tokens_device,
            int captured_max_tokens,
            void *gpu_stream) override
        {
            return delegate_.bindGraphAppendCountSource(
                layer,
                seq_idx,
                append_tokens_device,
                captured_max_tokens,
                gpu_stream);
        }

        /** @copydoc IKVCache::get_kv_device_ring_view */
        bool get_kv_device_ring_view(
            int layer, int seq_idx, ITensor **out_k, ITensor **out_v,
            const int **device_head, const int **device_count,
            int *physical_capacity, void *gpu_stream) override
        {
            // This zero-copy production view is device-owned, not a forbidden
            // host scalar read. Keep the trap transparent to native ring reads.
            return delegate_.get_kv_device_ring_view(
                layer, seq_idx, out_k, out_v, device_head, device_count,
                physical_capacity, gpu_stream);
        }

        bool get_kv_batched_device_view(
            int layer,
            int first_seq_idx,
            int request_count,
            ITensor **out_k,
            ITensor **out_v,
            void *gpu_stream) override
        {
            return delegate_.get_kv_batched_device_view(
                layer,
                first_seq_idx,
                request_count,
                out_k,
                out_v,
                gpu_stream);
        }

        bool get_kv_batched_converted_device_view(
            int layer,
            int first_seq_idx,
            int request_count,
            ActivationPrecision target,
            ITensor **out_k,
            ITensor **out_v,
            const KVReadParams &read) override
        {
            return delegate_.get_kv_batched_converted_device_view(
                layer,
                first_seq_idx,
                request_count,
                target,
                out_k,
                out_v,
                read);
        }

        bool resetRequestState(const StateResetContext &context) override
        {
            return delegate_.resetRequestState(context);
        }

        bool resetSequenceState(
            int seq_idx,
            const StateResetContext &context) override
        {
            return delegate_.resetSequenceState(seq_idx, context);
        }

        bool resetLayerSequenceState(
            int layer,
            int seq_idx,
            const StateResetContext &context) override
        {
            return delegate_.resetLayerSequenceState(layer, seq_idx, context);
        }

        bool resetLayerState(
            int layer,
            const StateResetContext &context) override
        {
            return delegate_.resetLayerState(layer, context);
        }

        bool is_sharded() const override
        {
            return delegate_.is_sharded();
        }

        int local_n_kv_heads() const override
        {
            return delegate_.local_n_kv_heads();
        }

        int n_kv_heads() const override
        {
            return delegate_.n_kv_heads();
        }

        int local_kv_dim() const override
        {
            return delegate_.local_kv_dim();
        }

        int kv_head_start() const override
        {
            return delegate_.kv_head_start();
        }

        int forbiddenScalarReadCount() const
        {
            return forbidden_scalar_read_count_;
        }

    private:
        IKVCache &delegate_;
        mutable int forbidden_scalar_read_count_ = 0;
    };
#endif

    // ============================================================================
    // CPU Reference for Decode Attention (single query attending to KV cache)
    // ============================================================================

    /**
     * @brief CPU reference implementation for decode attention
     *
     * Computes attention for a single query token (seq_len=1) attending to
     * a KV cache of length kv_len. This is the ground truth for Flash Decoding.
     *
     * Layout:
     *   Q: [n_heads, head_dim]
     *   K: [kv_len, n_kv_heads, head_dim]
     *   V: [kv_len, n_kv_heads, head_dim]
     *   O: [n_heads, head_dim]
     *
     * @param causal If true, Q at position (kv_len-1+position_offset) attends to K[0..kv_len-1].
     *               For standard decode, position_offset=0 means Q can see all of KV cache.
     */
    void cpuDecodeAttentionReference(
        const float *Q, // [n_heads, head_dim]
        const float *K, // [kv_len, n_kv_heads, head_dim]
        const float *V, // [kv_len, n_kv_heads, head_dim]
        float *O,       // [n_heads, head_dim]
        int kv_len,
        int n_heads,
        int n_kv_heads,
        int head_dim,
        bool causal,
        int position_offset) // Q's logical position = kv_len - 1 + position_offset
    {
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const int gqa_ratio = n_heads / n_kv_heads;

        // For each query head
        for (int h = 0; h < n_heads; h++)
        {
            const int kv_h = h / gqa_ratio; // GQA: which KV head to use

            const float *Q_head = Q + h * head_dim;
            float *O_head = O + h * head_dim;

            // Q's logical position for causal masking
            // In decode, Q is the "next" token, so it's at position (kv_len - 1 + position_offset)
            // If position_offset = 0, Q is at position kv_len-1 and can attend to all KV[0..kv_len-1]
            const int q_pos = kv_len - 1 + position_offset;

            // Step 1: Compute attention scores and find max for numerical stability
            std::vector<float> scores(kv_len);
            float max_score = -std::numeric_limits<float>::infinity();

            for (int kv_pos = 0; kv_pos < kv_len; kv_pos++)
            {
                // Causal mask: Q at q_pos can only attend to K at kv_pos if kv_pos <= q_pos
                bool masked = causal && (kv_pos > q_pos);

                if (masked)
                {
                    scores[kv_pos] = -std::numeric_limits<float>::infinity();
                }
                else
                {
                    const float *K_vec = K + kv_pos * n_kv_heads * head_dim + kv_h * head_dim;
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; d++)
                    {
                        dot += Q_head[d] * K_vec[d];
                    }
                    scores[kv_pos] = dot * scale;
                    max_score = std::max(max_score, scores[kv_pos]);
                }
            }

            // Step 2: Compute softmax(scores) and weighted sum of V
            float sum_exp = 0.0f;
            for (int kv_pos = 0; kv_pos < kv_len; kv_pos++)
            {
                if (scores[kv_pos] > -std::numeric_limits<float>::infinity() / 2)
                {
                    scores[kv_pos] = std::exp(scores[kv_pos] - max_score);
                    sum_exp += scores[kv_pos];
                }
                else
                {
                    scores[kv_pos] = 0.0f;
                }
            }

            // Step 3: Compute output = sum(softmax_scores * V)
            for (int d = 0; d < head_dim; d++)
            {
                O_head[d] = 0.0f;
            }

            for (int kv_pos = 0; kv_pos < kv_len; kv_pos++)
            {
                if (scores[kv_pos] > 0.0f)
                {
                    float weight = scores[kv_pos] / sum_exp;
                    const float *V_vec = V + kv_pos * n_kv_heads * head_dim + kv_h * head_dim;
                    for (int d = 0; d < head_dim; d++)
                    {
                        O_head[d] += weight * V_vec[d];
                    }
                }
            }
        }
    }

    void cpuSmallCausalAttentionReference(
        const float *Q, // [seq_len, n_heads, head_dim]
        const float *K, // [kv_len, n_kv_heads, head_dim]
        const float *V, // [kv_len, n_kv_heads, head_dim]
        float *O,       // [seq_len, n_heads, head_dim]
        int seq_len,
        int kv_len,
        int n_heads,
        int n_kv_heads,
        int head_dim)
    {
        const size_t q_stride =
            static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim);
        for (int row = 0; row < seq_len; ++row)
        {
            const int row_kv_len = std::max(1, kv_len - (seq_len - 1 - row));
            cpuDecodeAttentionReference(
                Q + static_cast<size_t>(row) * q_stride,
                K,
                V,
                O + static_cast<size_t>(row) * q_stride,
                row_kv_len,
                n_heads,
                n_kv_heads,
                head_dim,
                false,
                0);
        }
    }

} // namespace

// ============================================================================
// Test Fixture
// ============================================================================

class Test__CUDAFlashAttentionParity : public CUDATestBase
{
protected:
    std::mt19937 rng_{42};
    std::uniform_real_distribution<float> dist_{-0.5f, 0.5f};
    MPIContext mpi_ctx_{0, 1, MPI_COMM_WORLD};
#ifdef HAVE_CUDA
    cudaStream_t attention_stream_ = nullptr;
    cudaStream_t bound_attention_stream_ = nullptr;
#endif

    void TearDown() override
    {
#ifdef HAVE_CUDA
        if (attention_stream_)
        {
            EXPECT_EQ(cudaStreamDestroy(attention_stream_), cudaSuccess)
                << "Failed to destroy the fixture-owned CUDA attention stream";
            attention_stream_ = nullptr;
        }
        bound_attention_stream_ = nullptr;
#endif
        CUDATestBase::TearDown();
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

    /**
     * @brief Print numerical diagnostics for a CUDA/reference comparison.
     * @param test_name Human-readable shape or path label.
     * @param cosine Cosine similarity between the two result tensors.
     * @param l2_error Relative L2 error between the result tensors.
     * @param max_error Largest absolute element error.
     * @param count Number of compared FP32 elements.
     */
    void printComparisonStats(
        const std::string &test_name,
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

#ifdef HAVE_CUDA
    std::unique_ptr<DeviceWorkspaceManager> bindAttentionWorkspace(
        llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> &kernel,
        int n_heads,
        int head_dim,
        cudaStream_t producer_stream = nullptr)
    {
#ifdef HAVE_CUDA
        /*
         * Older raw-pointer parity cases do not own a stage or executor that
         * can supply the production stream binding. Give those cases one
         * durable, fixture-owned nonblocking stream before any kernel launch.
         *
         * Tests that model a richer producer/consumer chain pass their exact
         * stream explicitly. This helper is therefore the single binding
         * boundary for both styles, and no caller needs to inspect or infer a
         * kernel's internal stream state.
         */
        if (!producer_stream)
        {
            if (!attention_stream_)
            {
                const cudaError_t status =
                    cudaStreamCreateWithFlags(
                        &attention_stream_,
                        cudaStreamNonBlocking);
                if (status != cudaSuccess)
                {
                    ADD_FAILURE()
                        << "Failed to create the fixture-owned CUDA attention "
                           "stream: "
                        << cudaGetErrorString(status);
                    return nullptr;
                }
            }
            producer_stream = attention_stream_;
        }
        bound_attention_stream_ = producer_stream;
        kernel.setGPUStream(producer_stream);
#endif
        auto requirements = kernel.getWorkspaceRequirements(1, n_heads, head_dim);
        auto workspace = std::make_unique<DeviceWorkspaceManager>(
            gpu_device_, requirements.total_bytes_with_alignment() + 4096);
        if (!workspace->allocate(requirements))
        {
            ADD_FAILURE() << "Failed to allocate CUDA attention workspace";
            return nullptr;
        }
        kernel.bindWorkspace(workspace.get());
        return workspace;
    }
#endif // HAVE_CUDA

    /**
     * @brief Publish raw-pointer attention inputs on the bound kernel stream.
     *
     * The raw-pointer parity cases predate tensor coherence and therefore own
     * their device allocations directly. Their H2D copies must nevertheless
     * obey the same producer-stream rule as production tensor publication.
     * Centralizing the three copies here prevents a test from accidentally
     * publishing through the legacy default stream while the kernel consumes
     * through an unrelated nonblocking stream.
     */
    bool uploadAttentionInputs(
        float *device_q,
        const float *host_q,
        size_t q_elements,
        float *device_k,
        const float *host_k,
        size_t k_elements,
        float *device_v,
        const float *host_v,
        size_t v_elements)
    {
#ifdef HAVE_CUDA
        if (!bound_attention_stream_)
        {
            ADD_FAILURE()
                << "Attention input publication requires a bound CUDA stream";
            return false;
        }
        return cudaMemcpyAsync(
                   device_q,
                   host_q,
                   q_elements * sizeof(float),
                   cudaMemcpyHostToDevice,
                   bound_attention_stream_) == cudaSuccess &&
               cudaMemcpyAsync(
                   device_k,
                   host_k,
                   k_elements * sizeof(float),
                   cudaMemcpyHostToDevice,
                   bound_attention_stream_) == cudaSuccess &&
               cudaMemcpyAsync(
                   device_v,
                   host_v,
                   v_elements * sizeof(float),
                   cudaMemcpyHostToDevice,
                   bound_attention_stream_) == cudaSuccess;
#else
        (void)device_q;
        (void)host_q;
        (void)q_elements;
        (void)device_k;
        (void)host_k;
        (void)k_elements;
        (void)device_v;
        (void)host_v;
        (void)v_elements;
        return false;
#endif
    }

    /**
     * @brief Bind graph-declared scratch for a production grouped KV read.
     *
     * Every cache format now enters the device-owned batched gather API. Native
     * FP16 therefore needs the same bound cache workspace as quantized formats,
     * especially when RoPE-on-read writes an isolated converted view. Binding
     * also publishes the immutable device entry-pointer tables used in capture.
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
            ADD_FAILURE() << "CUDA KV cache does not implement IWorkspaceConsumer";
            return nullptr;
        }

        const WorkspaceRequirements requirements =
            consumer->getWorkspaceRequirements(max_tokens, batch_size, head_dim);
        auto workspace = std::make_unique<DeviceWorkspaceManager>(
            gpu_device_, requirements.total_bytes_with_alignment() + 4096);
        if (!workspace->allocate(requirements))
        {
            ADD_FAILURE() << "Failed to allocate CUDA grouped KV-cache workspace";
            return nullptr;
        }
        consumer->bindWorkspace(workspace.get());
        return workspace;
    }

#ifdef HAVE_CUDA
    /**
     * @brief Certify captured KV publication and grouped attention against serial rows.
     * @param seq_len Number of verifier rows.
     * @param history_len Existing cache prefix before the captured append.
     * @param n_heads Local query heads.
     * @param n_kv_heads Local KV heads.
     * @param head_dim Per-head width.
     * @param label Diagnostic geometry identity.
     * @param cache_precision Native cache storage/quantizer format.
     * @param head_start Global query-head offset of this participant.
     * @param gqa_n_rep Global replication factor, or zero for unsharded inference.
     *
     * Before recording, join external producer events and prepare the same
     * device-owned append metadata as the production executor. A stream sync
     * alone is not that dependency proof. The shared capture scope closes the
     * native recording interval before tensor destruction if a stage throws.
     */
    void runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        int seq_len,
        int history_len,
        int n_heads,
        int n_kv_heads,
        int head_dim,
        const char *label,
        ActivationPrecision cache_precision = ActivationPrecision::FP16,
        int head_start = 0,
        int gqa_n_rep = 0)
    {
        const int kv_len = history_len + seq_len;
        constexpr float rope_theta = 10000000.0f;
        constexpr float partial_rotary_factor = 0.25f;
        const size_t q_cols = static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim);
        const size_t kv_cols = static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim);
        const size_t q_size = static_cast<size_t>(seq_len) * q_cols;
        const size_t kv_size = static_cast<size_t>(kv_len) * kv_cols;
        const size_t history_size = static_cast<size_t>(history_len) * kv_cols;

        auto Q_data = randomFP32(q_size);
        auto K_data = randomFP32(kv_size);
        auto V_data = randomFP32(kv_size);

        std::vector<uint16_t> K_fp16(kv_size);
        std::vector<uint16_t> V_fp16(kv_size);
        for (size_t i = 0; i < kv_size; ++i)
        {
            K_fp16[i] = fp32_to_fp16(K_data[i]);
            V_fp16[i] = fp32_to_fp16(V_data[i]);
        }

        /**
         * @brief Build any production CUDA cache format from one logical source.
         *
         * The verifier regression is about row-local attention semantics, not
         * about quantizer error.  Both grouped and serial-reference caches are
         * filled from tensors produced by this one format-specific constructor.
         * A failure therefore means the captured verifier path is not
         * decode-equivalent; it cannot be explained by independently rounded
         * reference data.
         */
        auto make_kv_tensor =
            [&](const std::vector<float> &fp32_source,
                const std::vector<uint16_t> &fp16_source,
                size_t offset,
                size_t count,
                const std::vector<size_t> &shape) -> std::shared_ptr<TensorBase>
        {
            switch (cache_precision)
            {
            case ActivationPrecision::FP32:
            {
                std::vector<float> fp32_slice(
                    fp32_source.begin() + static_cast<std::ptrdiff_t>(offset),
                    fp32_source.begin() + static_cast<std::ptrdiff_t>(offset + count));
                auto tensor = std::make_shared<FP32Tensor>(shape);
                std::copy(
                    fp32_slice.begin(),
                    fp32_slice.end(),
                    tensor->mutable_data());
                return tensor;
            }
            case ActivationPrecision::FP16:
            {
                std::vector<uint16_t> fp16_slice(
                    fp16_source.begin() + static_cast<std::ptrdiff_t>(offset),
                    fp16_source.begin() + static_cast<std::ptrdiff_t>(offset + count));
                return std::make_shared<FP16Tensor>(shape, fp16_slice);
            }
            case ActivationPrecision::BF16:
            {
                std::vector<float> fp32_slice(
                    fp32_source.begin() + static_cast<std::ptrdiff_t>(offset),
                    fp32_source.begin() + static_cast<std::ptrdiff_t>(offset + count));
                auto tensor = std::make_shared<BF16Tensor>(shape);
                tensor->from_fp32(fp32_slice.data(), fp32_slice.size());
                return tensor;
            }
            case ActivationPrecision::Q8_1:
            case ActivationPrecision::TQ4:
            case ActivationPrecision::TQ8:
            {
                /*
                 * Quantized cache publication owns quantization on device.
                 * Q8_1 selects the canonical int8 cache's FP32-input publisher,
                 * not a prequantized activation tensor.
                 * Supplying FP32 here exercises the same captured fused K/V
                 * quantizer used by production decode and grouped verification.
                 */
                auto tensor = std::make_shared<FP32Tensor>(shape);
                std::copy(
                    fp32_source.begin() + static_cast<std::ptrdiff_t>(offset),
                    fp32_source.begin() + static_cast<std::ptrdiff_t>(offset + count),
                    tensor->mutable_data());
                return tensor;
            }
            default:
                return nullptr;
            }
        };

        auto q_grouped_tensor = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(seq_len), q_cols},
            DeviceId::cpu());
        auto history_k_tensor = make_kv_tensor(
            K_data,
            K_fp16,
            0,
            history_size,
            std::vector<size_t>{static_cast<size_t>(history_len), kv_cols});
        auto history_v_tensor = make_kv_tensor(
            V_data,
            V_fp16,
            0,
            history_size,
            std::vector<size_t>{static_cast<size_t>(history_len), kv_cols});
        auto current_k_tensor = make_kv_tensor(
            K_data,
            K_fp16,
            history_size,
            static_cast<size_t>(seq_len) * kv_cols,
            std::vector<size_t>{static_cast<size_t>(seq_len), kv_cols});
        auto current_v_tensor = make_kv_tensor(
            V_data,
            V_fp16,
            history_size,
            static_cast<size_t>(seq_len) * kv_cols,
            std::vector<size_t>{static_cast<size_t>(seq_len), kv_cols});
        auto out_grouped_tensor = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(seq_len), q_cols},
            DeviceId::cpu());
        std::copy(Q_data.begin(), Q_data.end(), q_grouped_tensor->mutable_data());

        cudaStream_t stream = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);

        auto &transfer = TransferEngine::instance();
        ASSERT_TRUE(transfer.uploadFull(q_grouped_tensor.get(), gpu_device_, stream).success);
        ASSERT_TRUE(transfer.uploadFull(history_k_tensor.get(), gpu_device_, stream).success);
        ASSERT_TRUE(transfer.uploadFull(history_v_tensor.get(), gpu_device_, stream).success);
        ASSERT_TRUE(transfer.uploadFull(current_k_tensor.get(), gpu_device_, stream).success);
        ASSERT_TRUE(transfer.uploadFull(current_v_tensor.get(), gpu_device_, stream).success);
        ASSERT_TRUE(transfer.uploadFull(out_grouped_tensor.get(), gpu_device_, stream).success);

        llaminar::v2::kernels::KVCacheConfig config;
        config.precision = cache_precision;
        config.device = gpu_device_;
        config.num_layers = 1;
        config.batch_size = 1;
        config.max_seq_len = kv_len + 8;
        config.n_kv_heads = n_kv_heads;
        config.head_dim = head_dim;
        std::unique_ptr<TurboQuantContext> turboquant_context;
        if (cache_precision == ActivationPrecision::TQ4 ||
            cache_precision == ActivationPrecision::TQ8)
        {
            turboquant_context =
                std::make_unique<TurboQuantContext>(head_dim, 42, 42);
            config.turboquant_ctx = turboquant_context.get();
        }

        auto kv_cache = llaminar::v2::kernels::KernelFactory::createKVCache(config);
        ASSERT_NE(kv_cache, nullptr);
        auto kv_workspace =
            bindKVCacheWorkspace(*kv_cache, kv_len, /*batch_size=*/1, head_dim);
        ASSERT_NE(kv_workspace, nullptr);
        ASSERT_TRUE(kv_cache->appendWithStream(
            0, 0, history_k_tensor.get(), history_v_tensor.get(), history_len, stream));
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_EQ(kv_cache->get_cached_tokens(0, 0), history_len);

        IKVCache::KVReadParams warm_read_params;
        warm_read_params.rope_theta = rope_theta;
        warm_read_params.position_start = 0;
        warm_read_params.n_kv_heads = n_kv_heads;
        warm_read_params.head_dim = head_dim;
        warm_read_params.rope_dim = static_cast<int>(partial_rotary_factor * head_dim);
        warm_read_params.turboquant_ctx = turboquant_context.get();
        warm_read_params.gpu_stream = stream;
        ITensor *warm_k = nullptr;
        ITensor *warm_v = nullptr;
        // Both grouped and serial oracles consume the production device-owned
        // view. The scalar diagnostic shadow has a different quantized-cache
        // conversion contract and cannot certify today's attention stage.
        ASSERT_TRUE(kv_cache->get_kv_batched_converted_device_view(
            0, 0, 1, ActivationPrecision::FP16, &warm_k, &warm_v, warm_read_params));
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        AttentionComputeStage::Params attn_params;
        attn_params.device_id = gpu_device_;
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
        attn_params.head_start = head_start;
        attn_params.gqa_n_rep = gqa_n_rep;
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
        attn_params.mpi_ctx = &mpi_ctx_;

        KVCacheAppendStage::Params append_params;
        append_params.device_id = gpu_device_;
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
        DeviceWorkspaceManager attn_workspace(
            gpu_device_,
            attn_reqs.total_bytes_with_alignment() + 4096);
        ASSERT_TRUE(attn_workspace.allocate(attn_reqs));
        attn_stage.bindWorkspace(&attn_workspace);

        append_stage.updateDynamicParams(/*pos_offset=*/0, seq_len);
        attn_stage.updateDynamicParams(history_len, seq_len);
        ASSERT_TRUE(append_stage.prepareGraphLaunch(nullptr, stream));
        ASSERT_TRUE(attn_stage.prepareGraphLaunch(nullptr, stream));
        TransferEngine::requireDeviceInput(current_k_tensor.get(), gpu_device_, stream);
        TransferEngine::requireDeviceInput(current_v_tensor.get(), gpu_device_, stream);
        TransferEngine::requireDeviceInput(q_grouped_tensor.get(), gpu_device_, stream);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        {
            CUDAGraphCapture graph(stream, cuda_ordinal_);
            ScopedBackendGraphCapture capture(graph, label);
            ASSERT_TRUE(capture.begin());
            const bool capture_ok = append_stage.execute(nullptr) && attn_stage.execute(nullptr);
            capture.finish();
            ASSERT_TRUE(capture_ok);
            if (kv_len >= 256 && n_heads <= 24)
            {
                if (head_dim == 64 || head_dim == 128 || head_dim == 256)
                {
                    std::vector<GPUGraphKernelNodeInfo> nodes;
                    std::string err;
                    ASSERT_TRUE(graph.inspectKernelNodes(nodes, &err)) << err;
                    size_t producers = 0;
                    for (const auto &node : nodes)
                    {
                        if (node.name.find("flash_decoding_nativekv_gqa_kernel") == std::string::npos)
                            continue;
                        ++producers;
                        const int captured_splits = static_cast<int>(seq_len >= 2 ? node.grid_z : node.grid_y);
                        const int expected_sub =
                            llaminar2::cuda::fa2_policy::selectGQADecodeSubgroupForSplits(
                                n_heads, n_kv_heads, captured_splits, head_start, gqa_n_rep);
                        EXPECT_EQ(node.grid_x, static_cast<uint32_t>(n_heads / expected_sub));
                        EXPECT_EQ(node.local_memory_bytes_per_thread, 0u);
                        if (seq_len >= 2)
                        {
                            EXPECT_EQ(node.grid_y, static_cast<uint32_t>(seq_len));
                            EXPECT_GT(node.grid_z, 1u)
                                << "SharedKVVerifier must retain ordered KV-split parallelism: " << node.name;
                        }
                        else
                        {
                            EXPECT_GT(node.grid_y, 1u)
                                << "Decode must retain ordered KV-split parallelism: " << node.name;
                            EXPECT_EQ(node.grid_z, static_cast<uint32_t>(seq_len));
                        }
                    }
                    EXPECT_EQ(producers, 1u) << "Missing or duplicated GQA decode producer";
                }
                else
                {
                    expectParallelDecodeProducer(
                        graph, "flash_decoding_nativekv_kernel", n_heads, seq_len);
                }
            }
            ASSERT_TRUE(graph.instantiate());
            ASSERT_TRUE(graph.launch());
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        }
        ASSERT_EQ(kv_cache->get_cached_tokens(0, 0), kv_len);

        std::vector<float> grouped_output(q_size, 0.0f);
        ASSERT_EQ(cudaMemcpyAsync(grouped_output.data(), out_grouped_tensor->gpu_data_ptr(),
                                  q_size * sizeof(float), cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        auto ref_cache = llaminar::v2::kernels::KernelFactory::createKVCache(config);
        ASSERT_NE(ref_cache, nullptr);
        auto ref_kv_workspace =
            bindKVCacheWorkspace(*ref_cache, kv_len, /*batch_size=*/1, head_dim);
        ASSERT_NE(ref_kv_workspace, nullptr);
        // Quantized keys retain an anchor derived from the initial prefix.
        // Seeding this cache with prefix+future rows would pick a different
        // anchor and compare two different numerical inputs. Start with the
        // exact same history, then publish one real serial row at a time.
        ASSERT_TRUE(ref_cache->appendWithStream(
            0, 0, history_k_tensor.get(), history_v_tensor.get(), history_len, stream));
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        ITensor *cache_k = nullptr;
        ITensor *cache_v = nullptr;

        // The production scalar oracle also proves cross-policy identity:
        // deterministic mode cannot conceal a different, serial-only reducer.
        ScopedDeterministicKernelPolicy serial_policy(false);
        llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> serial_kernel(cuda_ordinal_);
        serial_kernel.setGPUStream(stream);
        const auto serial_reqs = serial_kernel.getWorkspaceRequirements(1, n_heads, head_dim);
        DeviceWorkspaceManager serial_workspace(
            gpu_device_, serial_reqs.total_bytes_with_alignment() + 4096);
        ASSERT_TRUE(serial_workspace.allocate(serial_reqs));
        serial_kernel.bindWorkspace(&serial_workspace);

        for (int row = 0; row < seq_len; ++row)
        {
            const std::vector<size_t> kv_row_shape{1, kv_cols};
            const size_t source_offset = static_cast<size_t>(history_len + row) * kv_cols;
            auto row_k = make_kv_tensor(K_data, K_fp16, source_offset, kv_cols, kv_row_shape);
            auto row_v = make_kv_tensor(V_data, V_fp16, source_offset, kv_cols, kv_row_shape);
            ASSERT_TRUE(transfer.uploadFull(row_k.get(), gpu_device_, stream).success);
            ASSERT_TRUE(transfer.uploadFull(row_v.get(), gpu_device_, stream).success);
            ASSERT_TRUE(ref_cache->appendVerifierRowsDecodeEquivalent(
                0, 0, row_k.get(), row_v.get(), 1, stream));
            ASSERT_TRUE(ref_cache->get_kv_batched_converted_device_view(
                0, 0, 1, ActivationPrecision::FP16, &cache_k, &cache_v, warm_read_params));
            auto q_m1_tensor = std::make_unique<FP32Tensor>(
                std::vector<size_t>{size_t{1}, q_cols},
                DeviceId::cpu());
            auto out_m1_tensor = std::make_unique<FP32Tensor>(
                std::vector<size_t>{size_t{1}, q_cols},
                DeviceId::cpu());
            std::memcpy(q_m1_tensor->mutable_data(),
                        Q_data.data() + static_cast<size_t>(row) * q_cols,
                        q_cols * sizeof(float));
            ASSERT_TRUE(transfer.uploadFull(q_m1_tensor.get(), gpu_device_, stream).success);
            ASSERT_TRUE(transfer.uploadFull(out_m1_tensor.get(), gpu_device_, stream).success);

            const int row_kv_len = std::max(1, kv_len - (seq_len - 1 - row));
            ASSERT_TRUE(serial_kernel.prepareDynamicAttnParams(row_kv_len, row_kv_len - 1, 1, stream));
            ASSERT_TRUE(serial_kernel.compute_tensor(
                q_m1_tensor.get(), cache_k, cache_v, out_m1_tensor.get(),
                1, 1, row_kv_len,
                n_heads, n_kv_heads, head_dim,
                true, -1,
                nullptr, nullptr,
                &mpi_ctx_, cuda_ordinal_,
                head_start, n_heads, n_kv_heads,
                gqa_n_rep > 0 ? gqa_n_rep : n_heads / n_kv_heads));
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

            std::vector<float> serial_output(q_cols, 0.0f);
            ASSERT_EQ(cudaMemcpyAsync(serial_output.data(), out_m1_tensor->gpu_data_ptr(),
                                      q_cols * sizeof(float), cudaMemcpyDeviceToHost, stream),
                      cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

            const float *grouped_row = grouped_output.data() + static_cast<size_t>(row) * q_cols;
            EXPECT_TRUE(expectBitwiseEqualFP32Rows(
                grouped_row,
                serial_output.data(),
                q_cols,
                std::string(label) + " row " + std::to_string(row)));
        }

        cudaStreamDestroy(stream);
    }
#endif
};

#ifdef HAVE_CUDA

/**
 * @brief Empty live prefixes publish zero without reading any native K/V payload.
 *
 * The fixed graph owns 32 physical split planes, but its device count exposes
 * no cache rows. Poisoned payloads and output guards prove that the ordinary
 * initialized reduction is sufficient for this boundary, including TQ's final
 * rotation. Twenty replays per width/format stress stale inactive partials.
 */
TEST_F(Test__CUDAFlashAttentionParity, CapturedEmptyDecodePrefixAllNativeKVFormats)
{
    ASSERT_EQ(cudaStreamCreateWithFlags(&attention_stream_, cudaStreamNonBlocking), cudaSuccess);
    const auto stream = attention_stream_;
    constexpr int heads = 4, kv_heads = 2, capacity = 16, splits = 32;
    constexpr size_t guards = 16;
    /** @brief Native K/V block strides for each supported rotation width. */
    struct Geometry { int width; int k_block_bytes; int v_block_bytes; };
    const std::array<Geometry, 3> geometries{{
        {64, sizeof(TQ8Block_64), sizeof(TQ4Block_64)},
        {128, sizeof(TQ8Block_128), sizeof(TQ4Block_128)},
        {256, sizeof(TQ8Block_256), sizeof(TQ4Block_256)},
    }};
    /** @brief The four native split-KV producers sharing the terminal reducer. */
    enum class KVKernel { FP32, FP16, Q8_1, TurboQuant };
    for (const auto geometry : geometries)
    {
        const int width = geometry.width;
        SCOPED_TRACE("head_dim=" + std::to_string(width));
        const size_t output_count = static_cast<size_t>(heads) * width;
        FP32Tensor q({output_count}, DeviceId::cpu());
        FP32Tensor payload({static_cast<size_t>(capacity * kv_heads * width)}, DeviceId::cpu());
        FP32Tensor output({output_count + guards}, DeviceId::cpu());
        FP32Tensor partial({output_count * splits + guards}, DeviceId::cpu());
        FP32Tensor maximum({heads * splits + guards}, DeviceId::cpu());
        FP32Tensor denominator({heads * splits + guards}, DeviceId::cpu());
        FP32Tensor rotation({static_cast<size_t>(kv_heads * width * width)}, DeviceId::cpu());
        INT32Tensor params({sizeof(attention::AttentionDeviceParams) / sizeof(int32_t)});
        std::fill_n(q.mutable_data(), output_count, std::numeric_limits<float>::quiet_NaN());
        std::fill_n(payload.mutable_data(), payload.numel(), std::numeric_limits<float>::quiet_NaN());
        std::fill_n(rotation.mutable_data(), rotation.numel(), 0.0f);
        for (int h = 0; h < kv_heads; ++h)
            for (int d = 0; d < width; ++d)
                rotation.mutable_data()[(h * width + d) * width + d] = 1.0f;
        const attention::AttentionDeviceParams empty{
            .kv_len = 0, .kv_stride = capacity, .position_offset = 0,
            .mask_stride = capacity, .ring_row_origin = 0, .ring_row_capacity = capacity};
        std::memcpy(params.mutable_typed_data(), &empty, sizeof(empty));
        TransferEngine transfer;
        for (TensorBase *tensor : std::array<TensorBase *, 8>{
                 &q, &payload, &output, &partial, &maximum, &denominator, &rotation, &params})
            ASSERT_TRUE(transfer.uploadFull(tensor, gpu_device_, stream).success);
        const auto ptr = [](TensorBase &tensor) { return static_cast<float *>(tensor.gpu_data_ptr()); };
        const auto *device_params = static_cast<const attention::AttentionDeviceParams *>(params.gpu_data_ptr());
        for (const auto format : {KVKernel::FP32, KVKernel::FP16, KVKernel::Q8_1, KVKernel::TurboQuant})
        {
            SCOPED_TRACE("kernel=" + std::to_string(static_cast<int>(format)));
            const auto launch = [&]() -> int
            {
                if (format == KVKernel::FP32)
                    return cudaFlashAttn_decode_fp32(ptr(q), ptr(payload), ptr(payload), ptr(output),
                        ptr(partial), ptr(maximum), ptr(denominator), 1, capacity, heads, kv_heads, width,
                        splits, device_params, stream, cuda_ordinal_, 0, 0);
                if (format == KVKernel::FP16)
                    return cudaFlashAttn_decode_fp16kv(ptr(q), ptr(payload), ptr(payload), ptr(output),
                        ptr(partial), ptr(maximum), ptr(denominator), 1, capacity, heads, kv_heads, width,
                        splits, device_params, stream, cuda_ordinal_, 0, 0);
                if (format == KVKernel::Q8_1)
                    return cudaFlashAttn_decode_q8_1(ptr(q), ptr(payload), ptr(payload), ptr(output),
                        ptr(partial), ptr(maximum), ptr(denominator), 1, capacity, heads, kv_heads, width,
                        splits, device_params, stream, cuda_ordinal_, 0, 0);
                return cudaFlashAttn_decode_tqkv(ptr(q), ptr(output), ptr(partial), ptr(maximum),
                    ptr(denominator), ptr(payload), ptr(payload), ptr(rotation), ptr(rotation),
                    1, capacity, heads, kv_heads, width, splits, capacity, 0,
                    geometry.k_block_bytes, geometry.v_block_bytes, device_params, stream, cuda_ordinal_, 0, 0);
            };
            // TQ installs immutable codebooks in setup, before the retained graph.
            ASSERT_EQ(launch(), 0);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            CUDAGraphCapture graph(stream, cuda_ordinal_);
            ScopedBackendGraphCapture capture(graph, "empty_decode_prefix");
            ASSERT_TRUE(capture.begin());
            const int recorded = launch();
            capture.finish();
            ASSERT_EQ(recorded, 0);
            ASSERT_TRUE(graph.instantiate());
            std::vector<uint32_t> observed(output_count + guards);
            for (int replay = 0; replay < 20; ++replay)
            {
                ASSERT_EQ(cudaMemsetAsync(ptr(output), 0x3a, observed.size() * sizeof(uint32_t), stream), cudaSuccess);
                ASSERT_EQ(cudaMemsetAsync(ptr(partial), 0xcd, partial.size_bytes(), stream), cudaSuccess);
                ASSERT_EQ(cudaMemsetAsync(ptr(maximum), 0xcd, maximum.size_bytes(), stream), cudaSuccess);
                ASSERT_EQ(cudaMemsetAsync(ptr(denominator), 0xcd, denominator.size_bytes(), stream), cudaSuccess);
                ASSERT_TRUE(graph.launch());
                ASSERT_EQ(cudaMemcpyAsync(observed.data(), ptr(output), observed.size() * sizeof(uint32_t),
                    cudaMemcpyDeviceToHost, stream), cudaSuccess);
                ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
                for (size_t i = 0; i < output_count; ++i) ASSERT_EQ(observed[i], 0u) << i;
                for (size_t i = output_count; i < observed.size(); ++i) ASSERT_EQ(observed[i], 0x3a3a3a3au) << i;
            }
        }
    }
}

TEST_F(Test__CUDAFlashAttentionParity, WorkspaceDeviceParamsSupportsSmallMVerifierRows)
{
    SKIP_IF_NO_CUDA();

    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> cuda_kernel(cuda_ordinal_);
    const auto reqs = cuda_kernel.getWorkspaceRequirements(1, 14, 64);
    const auto *device_params =
        reqs.find(llaminar2::cuda::AttentionWorkspaceBuffers::DEVICE_PARAMS);
    ASSERT_NE(device_params, nullptr);
    EXPECT_GE(device_params->size_bytes,
              sizeof(llaminar2::attention::AttentionDeviceParams) * 4u)
        << "CUDA verifier attention needs one graph-replay param row per MTP verifier row";
}

/**
 * @brief Prove CUDA device-count publication distinguishes shared and row-local records.
 *
 * `AttentionDeviceParams` has two deliberately different consumers. Ordinary
 * prefill and M=1 decode use one shared record whose KV length covers the full
 * resident cache; grouped verification uses one record per query row whose KV
 * prefixes grow exactly as serial decode would. Confusing the one-record count
 * with the logical prefill span made only prefill row zero correct.
 *
 * This test drives the production device writer directly and validates initial
 * prefill, continuation prefill, padded-prefill activity, M=1 decode, and an M=4
 * grouped verifier. The host copies below are integration-test observation only;
 * production publication and consumption remain stream-ordered on device.
 */
TEST_F(Test__CUDAFlashAttentionParity, DeviceCountParamsCoverPrefillDecodeAndGroupedRows)
{
    SKIP_IF_NO_CUDA();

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

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    int *device_cached_tokens = nullptr;
    int *device_active_rows = nullptr;
    ASSERT_EQ(cudaMalloc(&device_cached_tokens, sizeof(int)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&device_active_rows, sizeof(int)), cudaSuccess);

    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> kernel(
        cuda_ordinal_);
    kernel.setGPUStream(stream);
    const WorkspaceRequirements requirements =
        kernel.getWorkspaceRequirements(/*m=*/4, /*n=*/4, /*k=*/64);
    DeviceWorkspaceManager workspace(
        gpu_device_, requirements.total_bytes_with_alignment() + 4096);
    ASSERT_TRUE(workspace.allocate(requirements));
    kernel.bindWorkspace(&workspace);
    auto *device_params = static_cast<Params *>(
        workspace.getBuffer(
            llaminar2::cuda::AttentionWorkspaceBuffers::DEVICE_PARAMS));
    ASSERT_NE(device_params, nullptr);

    for (const ParamCase &test_case : cases)
    {
        SCOPED_TRACE(test_case.label);
        ASSERT_EQ(
            cudaMemcpyAsync(
                device_cached_tokens,
                &test_case.cached_tokens,
                sizeof(int),
                cudaMemcpyHostToDevice,
                stream),
            cudaSuccess);
        const int *active_rows = nullptr;
        if (test_case.active_query_rows > 0)
        {
            ASSERT_EQ(
                cudaMemcpyAsync(
                    device_active_rows,
                    &test_case.active_query_rows,
                    sizeof(int),
                    cudaMemcpyHostToDevice,
                    stream),
                cudaSuccess);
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
            cudaMemcpyAsync(
                actual.data(),
                device_params,
                actual.size() * sizeof(Params),
                cudaMemcpyDeviceToHost,
                stream),
            cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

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

    EXPECT_EQ(cudaFree(device_active_rows), cudaSuccess);
    EXPECT_EQ(cudaFree(device_cached_tokens), cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

/**
 * @brief Prove a captured CUDA decode consumes a later device-parameter update.
 *
 * The graph is captured once with a cache-capacity-sized physical split
 * envelope, then replayed across every former short/long launch boundary.
 * Each replay must match a direct same-backend decode byte for byte. This
 * proves both that live geometry is device-owned and that the kernel can
 * activate more sequence-parallel split planes without changing graph
 * topology.
 */
TEST_F(Test__CUDAFlashAttentionParity, FlashDecode_FP32_GraphReplayUsesUpdatedDeviceKVLenByteExact)
{
    SKIP_IF_NO_CUDA();

    constexpr int capture_kv_len = 32;
    constexpr int max_kv_len = 640;
    constexpr std::array<int, 8> replay_kv_lengths{
        33, 63, 65, 127, 129, 257, 513, 639};
    constexpr int n_heads = 4;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 64;
    constexpr int seq_len = 1;

    const size_t q_size = static_cast<size_t>(n_heads) * head_dim;
    const size_t kv_size =
        static_cast<size_t>(max_kv_len) * n_kv_heads * head_dim;
    auto q_data = randomFP32(q_size);
    auto k_data = randomFP32(kv_size);
    auto v_data = randomFP32(kv_size);

    FP32Tensor q_tensor({size_t{1}, q_size}, DeviceId::cpu());
    FP32Tensor k_tensor(
        {static_cast<size_t>(max_kv_len),
         static_cast<size_t>(n_kv_heads * head_dim)},
        DeviceId::cpu());
    FP32Tensor v_tensor(
        {static_cast<size_t>(max_kv_len),
         static_cast<size_t>(n_kv_heads * head_dim)},
        DeviceId::cpu());
    FP32Tensor captured_output({size_t{1}, q_size}, DeviceId::cpu());
    FP32Tensor direct_output({size_t{1}, q_size}, DeviceId::cpu());
    std::copy(q_data.begin(), q_data.end(), q_tensor.mutable_data());
    std::copy(k_data.begin(), k_data.end(), k_tensor.mutable_data());
    std::copy(v_data.begin(), v_data.end(), v_tensor.mutable_data());

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);

    auto &transfer = TransferEngine::instance();
    ASSERT_TRUE(transfer.uploadFull(&q_tensor, gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(&k_tensor, gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(&v_tensor, gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(&captured_output, gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(&direct_output, gpu_device_, stream).success);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> cuda_kernel(
        cuda_ordinal_);
    auto workspace = bindAttentionWorkspace(cuda_kernel, n_heads, head_dim, stream);
    ASSERT_NE(workspace, nullptr);

    ASSERT_TRUE(cuda_kernel.prepareDynamicAttnParams(
        capture_kv_len, capture_kv_len - 1, 1, stream, max_kv_len));
    ASSERT_TRUE(cuda_kernel.compute_tensor(
        &q_tensor, &k_tensor, &v_tensor, &captured_output,
        1, seq_len, capture_kv_len,
        n_heads, n_kv_heads, head_dim,
        false, -1,
        nullptr, nullptr,
        &mpi_ctx_, cuda_ordinal_));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    {
        GraphCaptureGuard guard;
        ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), cudaSuccess);
        ASSERT_TRUE(cuda_kernel.compute_tensor(
            &q_tensor, &k_tensor, &v_tensor, &captured_output,
            1, seq_len, capture_kv_len,
            n_heads, n_kv_heads, head_dim,
            false, -1,
            nullptr, nullptr,
            &mpi_ctx_, cuda_ordinal_));
        ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    }
    ASSERT_NE(graph, nullptr);
    ASSERT_EQ(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), cudaSuccess);

    for (const int replay_kv_len : replay_kv_lengths)
    {
        ASSERT_TRUE(cuda_kernel.prepareDynamicAttnParams(
            replay_kv_len,
            replay_kv_len - 1,
            1,
            stream,
            max_kv_len));
        ASSERT_EQ(cudaGraphLaunch(graph_exec, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        std::vector<float> captured(q_size, 0.0f);
        ASSERT_EQ(cudaMemcpyAsync(
                      captured.data(),
                      captured_output.gpu_data_ptr(),
                      q_size * sizeof(float),
                      cudaMemcpyDeviceToHost,
                      stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        ASSERT_TRUE(cuda_kernel.compute_tensor(
            &q_tensor, &k_tensor, &v_tensor, &direct_output,
            1, seq_len, replay_kv_len,
            n_heads, n_kv_heads, head_dim,
            false, -1,
            nullptr, nullptr,
            &mpi_ctx_, cuda_ordinal_));
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        std::vector<float> direct(q_size, 0.0f);
        ASSERT_EQ(cudaMemcpyAsync(
                      direct.data(),
                      direct_output.gpu_data_ptr(),
                      q_size * sizeof(float),
                      cudaMemcpyDeviceToHost,
                      stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        EXPECT_TRUE(expectBitwiseEqualFP32Rows(
            captured.data(),
            direct.data(),
            q_size,
            "CUDA captured replay at KV length " +
                std::to_string(replay_kv_len)));
    }

    ASSERT_EQ(cudaGraphExecDestroy(graph_exec), cudaSuccess);
    ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

/**
 * @brief Prove one production graph adapts to live K/V length on device.
 *
 * The low-level context transaction tests establish that its phase and reducer
 * kernels use
 * the same arithmetic as query-sequence FA2. This regression closes the more
 * important production boundary: `compute_tensor()` must resolve a geometry-
 * selected device-adaptive policy, consume the persistent workspace and device
 * parameter block, capture one fused parameter/branch producer, one guarded
 * query-sequence root, and one native IF-only context body, then reuse that graph
 * across both physical regimes. The query root retires before writing whenever
 * the IF body owns output, and both parent tails rejoin before downstream work;
 * root topology therefore stays fixed while live device state changes.
 * FP32 and native FP16 K/V are both exercised because they enter distinct
 * compiled phase-one specializations in production.
 *
 * Cache capacity is deliberately larger than every live prefix. Persistent
 * slots visit only the live partition prefix. At one partition, slot zero
 * writes normalized output directly and the captured reducer is a no-op; at
 * two and three partitions, the same graph publishes summaries and reduces
 * them. The replay order deliberately returns to a short prefix after several
 * long prefixes, proving CUDA's replay-local zero default cannot retain a stale
 * non-zero branch condition. Graph topology and output bytes may not depend on
 * host-visible state.
 */
TEST_F(
    Test__CUDAFlashAttentionParity,
    ComputeTensor_DeviceAdaptiveCapturedReplayCrossesRegimesByteExact)
{
    SKIP_IF_NO_CUDA();

    ScopedEnvironmentVariable perf_stats(
        "LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();

    constexpr int batch_size = 1;
    constexpr int seq_len = 17;
    constexpr int kv_capacity = 769;
    constexpr std::array<int, 5> live_kv_lengths{256, 513, 257, 769, 256};
    constexpr int n_heads = 2;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 64;
    constexpr int gqa_n_rep = 1;
    constexpr int capture_kv_len = live_kv_lengths.front();

    const size_t q_elements =
        static_cast<size_t>(seq_len) * n_heads * head_dim;
    const size_t kv_elements =
        static_cast<size_t>(kv_capacity) * n_kv_heads * head_dim;
    const std::vector<float> q_host = randomFP32(q_elements);
    const std::vector<float> k_host = randomFP32(kv_elements);
    const std::vector<float> v_host = randomFP32(kv_elements);

    cudaDeviceProp properties{};
    ASSERT_EQ(
        cudaGetDeviceProperties(&properties, cuda_ordinal_),
        cudaSuccess);

    const attention::AttentionExecutionPolicy query_policy{
        .prefill_parallel_axis =
            attention::AttentionPrefillParallelAxis::QuerySequence,
    };
    const attention::AttentionExecutionPolicy adaptive_policy{
        .prefill_parallel_axis =
            attention::AttentionPrefillParallelAxis::GeometrySelected,
    };
    const attention::AttentionPrefillCaptureGeometry adaptive_capture_geometry{
        .batch_size = batch_size,
        .query_rows = seq_len,
        .local_query_heads = n_heads,
        .head_dim = head_dim,
        .kv_capacity = kv_capacity,
        .execution_policy = adaptive_policy,
    };
    const llaminar2::cuda::fa2_policy::FA2PrefillParallelPlan adaptive_plan =
        llaminar2::cuda::fa2_policy::selectFA2PrefillParallelPlan({
            .batch_size = batch_size,
            .query_rows = seq_len,
            .local_query_heads = n_heads,
            .head_dim = head_dim,
            .kv_capacity = kv_capacity,
            .sm_count = properties.multiProcessorCount,
            .requested_axis =
                adaptive_policy.prefill_parallel_axis,
        });
    ASSERT_TRUE(adaptive_plan.valid);
    ASSERT_TRUE(adaptive_plan.usesContextParallelism());
    ASSERT_TRUE(adaptive_plan.usesDeviceAdaptiveParallelism());
    ASSERT_EQ(adaptive_plan.device_direct_partition_limit, 1);
    ASSERT_EQ(adaptive_plan.max_context_partitions, 4);

    const auto enlarge_adaptive_workspace =
        [&adaptive_plan](WorkspaceRequirements *requirements)
    {
        ASSERT_NE(requirements, nullptr);
        const auto require_capacity =
            [requirements](const char *name, size_t required_bytes)
        {
            for (auto &buffer : requirements->buffers)
            {
                if (buffer.name == name)
                {
                    buffer.size_bytes =
                        std::max(buffer.size_bytes, required_bytes);
                    return;
                }
            }
            requirements->buffers.push_back(
                {name, required_bytes, 256, true});
        };
        require_capacity(
            llaminar2::cuda::AttentionWorkspaceBuffers::PARTIAL_OUTPUT,
            adaptive_plan.partial_output_bytes);
        require_capacity(
            llaminar2::cuda::AttentionWorkspaceBuffers::PARTIAL_M,
            adaptive_plan.partial_m_bytes);
        require_capacity(
            llaminar2::cuda::AttentionWorkspaceBuffers::PARTIAL_L,
            adaptive_plan.partial_l_bytes);
    };

    for (const bool use_fp16_kv : {false, true})
    {
        SCOPED_TRACE(use_fp16_kv ? "native FP16 KV" : "native FP32 KV");

        FP32Tensor q_tensor(
            {static_cast<size_t>(seq_len),
             static_cast<size_t>(n_heads * head_dim)},
            DeviceId::cpu());
        FP32Tensor query_output(
            {static_cast<size_t>(seq_len),
             static_cast<size_t>(n_heads * head_dim)},
            DeviceId::cpu());
        FP32Tensor adaptive_output(
            {static_cast<size_t>(seq_len),
             static_cast<size_t>(n_heads * head_dim)},
            DeviceId::cpu());
        std::copy(q_host.begin(), q_host.end(), q_tensor.mutable_data());

        std::shared_ptr<TensorBase> k_tensor;
        std::shared_ptr<TensorBase> v_tensor;
        const std::vector<size_t> kv_shape{
            static_cast<size_t>(kv_capacity),
            static_cast<size_t>(n_kv_heads * head_dim)};
        if (use_fp16_kv)
        {
            std::vector<uint16_t> k_fp16(kv_elements);
            std::vector<uint16_t> v_fp16(kv_elements);
            for (size_t element = 0; element < kv_elements; ++element)
            {
                k_fp16[element] = fp32_to_fp16(k_host[element]);
                v_fp16[element] = fp32_to_fp16(v_host[element]);
            }
            k_tensor = std::make_shared<FP16Tensor>(kv_shape, k_fp16);
            v_tensor = std::make_shared<FP16Tensor>(kv_shape, v_fp16);
        }
        else
        {
            auto k_fp32 = std::make_shared<FP32Tensor>(kv_shape, DeviceId::cpu());
            auto v_fp32 = std::make_shared<FP32Tensor>(kv_shape, DeviceId::cpu());
            std::copy(k_host.begin(), k_host.end(), k_fp32->mutable_data());
            std::copy(v_host.begin(), v_host.end(), v_fp32->mutable_data());
            k_tensor = std::move(k_fp32);
            v_tensor = std::move(v_fp32);
        }

        cudaStream_t stream = nullptr;
        ASSERT_EQ(
            cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
        int *device_live_kv_len = nullptr;
        ASSERT_EQ(
            cudaMalloc(
                reinterpret_cast<void **>(&device_live_kv_len),
                sizeof(*device_live_kv_len)),
            cudaSuccess);

        auto &transfer = TransferEngine::instance();
        ASSERT_TRUE(transfer.uploadFull(&q_tensor, gpu_device_, stream).success);
        ASSERT_TRUE(transfer.uploadFull(k_tensor.get(), gpu_device_, stream).success);
        ASSERT_TRUE(transfer.uploadFull(v_tensor.get(), gpu_device_, stream).success);
        ASSERT_TRUE(transfer.uploadFull(&query_output, gpu_device_, stream).success);
        ASSERT_TRUE(transfer.uploadFull(&adaptive_output, gpu_device_, stream).success);
        ASSERT_EQ(
            cudaMemcpyAsync(
                device_live_kv_len,
                &capture_kv_len,
                sizeof(capture_kv_len),
                cudaMemcpyHostToDevice,
                stream),
            cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32>
            query_kernel(cuda_ordinal_);
        llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32>
            adaptive_kernel(cuda_ordinal_);
        query_kernel.setGPUStream(stream);
        adaptive_kernel.setGPUStream(stream);

        WorkspaceRequirements query_requirements =
            query_kernel.getWorkspaceRequirements(
                seq_len, n_heads, head_dim);
        WorkspaceRequirements adaptive_requirements =
            adaptive_kernel.getWorkspaceRequirements(
                seq_len, n_heads, head_dim);
        enlarge_adaptive_workspace(&adaptive_requirements);

        DeviceWorkspaceManager query_workspace(
            gpu_device_,
            query_requirements.total_bytes_with_alignment() + 4096);
        DeviceWorkspaceManager adaptive_workspace(
            gpu_device_,
            adaptive_requirements.total_bytes_with_alignment() + 4096);
        ASSERT_TRUE(query_workspace.allocate(query_requirements));
        ASSERT_TRUE(adaptive_workspace.allocate(adaptive_requirements));
        query_kernel.bindWorkspace(&query_workspace);
        adaptive_kernel.bindWorkspace(&adaptive_workspace);

        const auto prepare_live_geometry =
            [&](llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> &kernel,
                int live_kv_len)
        {
            return kernel.prepareDynamicAttnParams(
                live_kv_len,
                live_kv_len - seq_len,
                /*query_rows=*/1,
                stream,
                kv_capacity);
        };
        const auto capture_device_owned_geometry =
            [&](llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> &kernel)
        {
            return kernel.prepareDynamicAttnParamsFromDeviceSequenceState(
                device_live_kv_len,
                seq_len,
                /*query_rows=*/1,
                stream,
                kv_capacity,
                /*active_query_rows_device=*/nullptr,
                adaptive_capture_geometry);
        };
        const auto compute_with_policy =
            [&](llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> &kernel,
                FP32Tensor *output,
                int live_kv_len,
                const attention::AttentionExecutionPolicy &policy)
        {
            return kernel.compute_tensor(
                &q_tensor,
                k_tensor.get(),
                v_tensor.get(),
                output,
                batch_size,
                seq_len,
                live_kv_len,
                n_heads,
                n_kv_heads,
                head_dim,
                /*causal=*/true,
                /*window_size=*/-1,
                /*workspace_scores=*/nullptr,
                /*workspace_mask=*/nullptr,
                &mpi_ctx_,
                cuda_ordinal_,
                /*head_start=*/0,
                n_heads,
                n_kv_heads,
                gqa_n_rep,
                policy);
        };

        {
            /*
             * Geometry-selected adaptive execution is a contract, not a
             * preference. A one-float-short summary arena must reject the
             * transaction before either graph node is submitted; replacing it
             * with the one-node query graph would be an architectural fallback.
             */
            WorkspaceRequirements undersized_requirements =
                adaptive_requirements;
            bool partial_output_shrunk = false;
            for (auto &buffer : undersized_requirements.buffers)
            {
                if (buffer.name ==
                    llaminar2::cuda::AttentionWorkspaceBuffers::PARTIAL_OUTPUT)
                {
                    ASSERT_GT(
                        adaptive_plan.partial_output_bytes,
                        sizeof(float));
                    buffer.size_bytes =
                        adaptive_plan.partial_output_bytes - sizeof(float);
                    partial_output_shrunk = true;
                }
            }
            ASSERT_TRUE(partial_output_shrunk);

            DeviceWorkspaceManager undersized_workspace(
                gpu_device_,
                undersized_requirements.total_bytes_with_alignment() + 4096);
            ASSERT_TRUE(
                undersized_workspace.allocate(undersized_requirements));
            llaminar2::cuda::CUDAFlashAttentionKernelT<
                ActivationPrecision::FP32>
                undersized_kernel(cuda_ordinal_);
            undersized_kernel.setGPUStream(stream);
            undersized_kernel.bindWorkspace(&undersized_workspace);
            ASSERT_TRUE(prepare_live_geometry(
                undersized_kernel,
                live_kv_lengths.front()));
            EXPECT_FALSE(compute_with_policy(
                undersized_kernel,
                &adaptive_output,
                live_kv_lengths.front(),
                adaptive_policy));
        }

        ASSERT_TRUE(prepare_live_geometry(adaptive_kernel, capture_kv_len));
        ASSERT_TRUE(compute_with_policy(
            adaptive_kernel,
            &adaptive_output,
            capture_kv_len,
            adaptive_policy));
        ASSERT_TRUE(prepare_live_geometry(query_kernel, capture_kv_len));
        ASSERT_TRUE(compute_with_policy(
            query_kernel,
            &query_output,
            capture_kv_len,
            query_policy));
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        {
            GraphCaptureGuard guard;
            ASSERT_EQ(
                cudaStreamBeginCapture(
                    stream, cudaStreamCaptureModeGlobal),
                cudaSuccess);
            ASSERT_TRUE(capture_device_owned_geometry(adaptive_kernel));
            ASSERT_TRUE(compute_with_policy(
                adaptive_kernel,
                &adaptive_output,
                capture_kv_len,
                adaptive_policy));
            ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
        }
        ASSERT_NE(graph, nullptr);
        ASSERT_EQ(
            cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0),
            cudaSuccess);

        size_t graph_node_count = 0;
        ASSERT_EQ(
            cudaGraphGetNodes(graph, nullptr, &graph_node_count),
            cudaSuccess);
        EXPECT_EQ(graph_node_count, 3u)
            << "Device-adaptive prefill must expose one fused device-state "
               "producer, one guarded root query kernel, and one native "
               "context conditional at the root";

        std::vector<float> query_host(q_elements);
        std::vector<float> adaptive_host(q_elements);
        for (const int live_kv_len : live_kv_lengths)
        {
            SCOPED_TRACE("live_kv_len=" + std::to_string(live_kv_len));
            ASSERT_EQ(
                cudaMemcpyAsync(
                    device_live_kv_len,
                    &live_kv_len,
                    sizeof(live_kv_len),
                    cudaMemcpyHostToDevice,
                    stream),
                cudaSuccess);
            ASSERT_TRUE(prepare_live_geometry(query_kernel, live_kv_len));

            ASSERT_EQ(cudaGraphLaunch(graph_exec, stream), cudaSuccess);
            ASSERT_TRUE(compute_with_policy(
                query_kernel,
                &query_output,
                live_kv_len,
                query_policy));
            ASSERT_EQ(
                cudaMemcpyAsync(
                    adaptive_host.data(),
                    adaptive_output.gpu_data_ptr(),
                    q_elements * sizeof(float),
                    cudaMemcpyDeviceToHost,
                    stream),
                cudaSuccess);
            ASSERT_EQ(
                cudaMemcpyAsync(
                    query_host.data(),
                    query_output.gpu_data_ptr(),
                    q_elements * sizeof(float),
                    cudaMemcpyDeviceToHost,
                    stream),
                cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

            EXPECT_TRUE(expectBitwiseEqualFP32Rows(
                adaptive_host.data(),
                query_host.data(),
                q_elements,
                std::string(use_fp16_kv ? "FP16" : "FP32") +
                    " production adaptive/query live KV " +
                    std::to_string(live_kv_len)));
        }

        ASSERT_EQ(cudaGraphExecDestroy(graph_exec), cudaSuccess);
        ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
        ASSERT_EQ(cudaFree(device_live_kv_len), cudaSuccess);
        ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    }

    const std::vector<PerfStatRecord> records =
        PerfStatsCollector::snapshot({"gpu_graph_inventory"});
    const auto recorded =
        [&records](const char *selected_axis, const char *kv_storage)
    {
        return std::any_of(
            records.begin(),
            records.end(),
            [&](const PerfStatRecord &record)
            {
                const auto selected = record.tags.find("selected_axis");
                const auto storage = record.tags.find("kv_storage");
                return record.name ==
                           "cuda_fa2_parallel_plan_selections" &&
                       selected != record.tags.end() &&
                       selected->second == selected_axis &&
                       storage != record.tags.end() &&
                       storage->second == kv_storage;
            });
    };
    EXPECT_TRUE(recorded("query_sequence", "fp32"));
    EXPECT_TRUE(recorded("device_adaptive", "fp32"));
    EXPECT_TRUE(recorded("query_sequence", "fp16"));
    EXPECT_TRUE(recorded("device_adaptive", "fp16"));
    PerfStatsCollector::reset();
}

TEST_F(Test__CUDAFlashAttentionParity, ComputeTensor_FP16KV_SmallM2_CausalGraphCapture)
{
    SKIP_IF_NO_CUDA();

    constexpr int seq_len = 2;
    constexpr int kv_len = 17;
    constexpr int n_heads = 14;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 64;
    const size_t q_size =
        static_cast<size_t>(seq_len) * n_heads * head_dim;
    const size_t kv_size =
        static_cast<size_t>(kv_len) * n_kv_heads * head_dim;
    const size_t out_size = q_size;

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);

    std::vector<uint16_t> K_fp16(kv_size);
    std::vector<uint16_t> V_fp16(kv_size);
    std::vector<float> K_ref(kv_size);
    std::vector<float> V_ref(kv_size);
    for (size_t i = 0; i < kv_size; ++i)
    {
        K_fp16[i] = fp32_to_fp16(K_data[i]);
        V_fp16[i] = fp32_to_fp16(V_data[i]);
        K_ref[i] = fp16_to_fp32(K_fp16[i]);
        V_ref[i] = fp16_to_fp32(V_fp16[i]);
    }

    std::vector<float> cpu_output(out_size, 0.0f);
    cpuSmallCausalAttentionReference(
        Q_data.data(), K_ref.data(), V_ref.data(), cpu_output.data(),
        seq_len, kv_len, n_heads, n_kv_heads, head_dim);

    auto q_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len),
                            static_cast<size_t>(n_heads * head_dim)},
        DeviceId::cpu());
    auto k_tensor = std::make_unique<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(kv_len),
                            static_cast<size_t>(n_kv_heads * head_dim)},
        K_fp16);
    auto v_tensor = std::make_unique<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(kv_len),
                            static_cast<size_t>(n_kv_heads * head_dim)},
        V_fp16);
    auto out_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len),
                            static_cast<size_t>(n_heads * head_dim)},
        DeviceId::cpu());

    std::copy(Q_data.begin(), Q_data.end(), q_tensor->mutable_data());

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

    ASSERT_TRUE(q_tensor->ensureOnDevice(gpu_device_, stream));
    ASSERT_TRUE(k_tensor->ensureOnDevice(gpu_device_, stream));
    ASSERT_TRUE(v_tensor->ensureOnDevice(gpu_device_, stream));
    ASSERT_TRUE(out_tensor->ensureOnDevice(gpu_device_, stream));

    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> cuda_kernel(cuda_ordinal_);
    cuda_kernel.setGPUStream(stream);
    const WorkspaceRequirements grouped_requirements =
        cuda_kernel.getWorkspaceRequirements(seq_len, n_heads, head_dim);
    DeviceWorkspaceManager workspace(
        gpu_device_,
        grouped_requirements.total_bytes_with_alignment() + 4096);
    ASSERT_TRUE(workspace.allocate(grouped_requirements));
    cuda_kernel.bindWorkspace(&workspace);

    const int position_offset = kv_len - seq_len;
    ASSERT_TRUE(cuda_kernel.prepareDynamicAttnParams(kv_len, position_offset, seq_len, stream));
    ASSERT_TRUE(cuda_kernel.compute_tensor(
        q_tensor.get(), k_tensor.get(), v_tensor.get(), out_tensor.get(),
        1, seq_len, kv_len,
        n_heads, n_kv_heads, head_dim,
        true, -1,
        nullptr, nullptr,
        &mpi_ctx_, cuda_ordinal_,
        0, n_heads, n_kv_heads, n_heads / n_kv_heads));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::vector<float> cuda_output(out_size, 0.0f);
    ASSERT_EQ(cudaMemcpyAsync(cuda_output.data(), out_tensor->gpu_data_ptr(),
                              out_size * sizeof(float), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    double cosine = cosineSimilarity(cuda_output.data(), cpu_output.data(), out_size);
    double l2_error = relativeL2Error(cuda_output.data(), cpu_output.data(), out_size);
    double max_error = maxAbsError(cuda_output.data(), cpu_output.data(), out_size);
    printComparisonStats("ComputeTensor FP16KV Small-M2", cosine, l2_error, max_error, out_size);
    ASSERT_GE(cosine, 0.99);
    ASSERT_LE(l2_error, 0.05);

    ASSERT_EQ(cudaMemsetAsync(out_tensor->gpu_data_ptr(), 0, out_size * sizeof(float), stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_TRUE(cuda_kernel.prepareDynamicAttnParams(kv_len, position_offset, seq_len, stream));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    {
        GraphCaptureGuard guard;
        ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), cudaSuccess);
        ASSERT_TRUE(cuda_kernel.compute_tensor(
            q_tensor.get(), k_tensor.get(), v_tensor.get(), out_tensor.get(),
            1, seq_len, kv_len,
            n_heads, n_kv_heads, head_dim,
            true, -1,
            nullptr, nullptr,
            &mpi_ctx_, cuda_ordinal_,
            0, n_heads, n_kv_heads, n_heads / n_kv_heads));
        ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    }
    ASSERT_NE(graph, nullptr);
    ASSERT_EQ(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), cudaSuccess);
    ASSERT_EQ(cudaGraphLaunch(graph_exec, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::fill(cuda_output.begin(), cuda_output.end(), 0.0f);
    ASSERT_EQ(cudaMemcpyAsync(cuda_output.data(), out_tensor->gpu_data_ptr(),
                              out_size * sizeof(float), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    cosine = cosineSimilarity(cuda_output.data(), cpu_output.data(), out_size);
    l2_error = relativeL2Error(cuda_output.data(), cpu_output.data(), out_size);
    max_error = maxAbsError(cuda_output.data(), cpu_output.data(), out_size);
    printComparisonStats("ComputeTensor FP16KV Small-M2 Captured", cosine, l2_error, max_error, out_size);
    EXPECT_GE(cosine, 0.99);
    EXPECT_LE(l2_error, 0.05);

    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
}

/**
 * @brief Prove long CUDA FA2 prefill is invariant to a restored-prefix split.
 *
 * Qwen3.6 phase-split serving can prefill 1024 rows in one request, or restore
 * the first 256 rows and evaluate the remaining 768 rows against the same
 * 1024-row FP16 KV history.  The latter is still a prefill operation even
 * though `query_rows < kv_rows`.  Every suffix output must be byte-identical
 * to the corresponding row from monolithic prefill; otherwise later GDN and KV
 * layers amplify a shape-dependent attention result into different tokens.
 *
 * This test enters the production FP32-Q/FP16-KV FA2 dispatch twice.  It does
 * not use a CPU oracle or deterministic debug mode: the monolithic CUDA launch
 * is the oracle for the suffix CUDA launch, and raw FP32 bytes are the gate.
 */
TEST_F(Test__CUDAFlashAttentionParity, FP16KV_LongSuffixPrefillMatchesMonolithicBytes)
{
    SKIP_IF_NO_CUDA();

    constexpr int full_seq_len = 1024;
    constexpr int prefix_len = 256;
    constexpr int suffix_seq_len = full_seq_len - prefix_len;
    constexpr int n_heads = 14;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 256;
    constexpr int gqa_n_rep = n_heads / n_kv_heads;

    const size_t q_cols = static_cast<size_t>(n_heads) * head_dim;
    const size_t kv_cols = static_cast<size_t>(n_kv_heads) * head_dim;
    const size_t full_q_size = static_cast<size_t>(full_seq_len) * q_cols;
    const size_t suffix_q_size = static_cast<size_t>(suffix_seq_len) * q_cols;
    const size_t kv_size = static_cast<size_t>(full_seq_len) * kv_cols;

    const std::vector<float> q_host = randomFP32(full_q_size);
    const std::vector<float> k_source = randomFP32(kv_size);
    const std::vector<float> v_source = randomFP32(kv_size);
    std::vector<uint16_t> k_fp16(kv_size);
    std::vector<uint16_t> v_fp16(kv_size);
    for (size_t element = 0; element < kv_size; ++element)
    {
        k_fp16[element] = fp32_to_fp16(k_source[element]);
        v_fp16[element] = fp32_to_fp16(v_source[element]);
    }

    FP32Tensor q_full(
        {static_cast<size_t>(full_seq_len), q_cols},
        DeviceId::cpu());
    FP32Tensor q_suffix(
        {static_cast<size_t>(suffix_seq_len), q_cols},
        DeviceId::cpu());
    FP16Tensor k_tensor(
        {static_cast<size_t>(full_seq_len), kv_cols},
        k_fp16);
    FP16Tensor v_tensor(
        {static_cast<size_t>(full_seq_len), kv_cols},
        v_fp16);
    FP32Tensor out_full(
        {static_cast<size_t>(full_seq_len), q_cols},
        DeviceId::cpu());
    FP32Tensor out_suffix(
        {static_cast<size_t>(suffix_seq_len), q_cols},
        DeviceId::cpu());

    std::memcpy(
        q_full.mutable_data(),
        q_host.data(),
        full_q_size * sizeof(float));
    std::memcpy(
        q_suffix.mutable_data(),
        q_host.data() + static_cast<size_t>(prefix_len) * q_cols,
        suffix_q_size * sizeof(float));

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    ASSERT_TRUE(q_full.ensureOnDevice(gpu_device_, stream));
    ASSERT_TRUE(q_suffix.ensureOnDevice(gpu_device_, stream));
    ASSERT_TRUE(k_tensor.ensureOnDevice(gpu_device_, stream));
    ASSERT_TRUE(v_tensor.ensureOnDevice(gpu_device_, stream));
    ASSERT_TRUE(out_full.ensureOnDevice(gpu_device_, stream));
    ASSERT_TRUE(out_suffix.ensureOnDevice(gpu_device_, stream));

    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> kernel(
        cuda_ordinal_);
    kernel.setGPUStream(stream);
    /*
     * The workspace API's M dimension is the number of simultaneous split-K
     * decode rows, not the FA2 prefill sequence length.  Ordinary prefill uses
     * one device-parameter row and does not allocate per-token split buffers.
     */
    const WorkspaceRequirements requirements =
        kernel.getWorkspaceRequirements(/*m=*/1, n_heads, head_dim);
    DeviceWorkspaceManager workspace(
        gpu_device_,
        requirements.total_bytes_with_alignment() + 4096);
    ASSERT_TRUE(workspace.allocate(requirements));
    kernel.bindWorkspace(&workspace);

    std::vector<float> full_output(full_q_size);
    std::vector<float> suffix_output(suffix_q_size);
    std::vector<float> canonical_full_output;
    std::vector<float> canonical_suffix_output;
    ScopedFA2HD256PVWarpPolicy pv_policy;

    for (const int pv_warps : std::array{1, 2, 4, 0})
    {
        SCOPED_TRACE("HD256 P@V warps per Q group=" + std::to_string(pv_warps));
        pv_policy.select(pv_warps);

        ASSERT_EQ(
            cudaMemsetAsync(
                out_full.gpu_data_ptr(),
                0,
                full_q_size * sizeof(float),
                stream),
            cudaSuccess);
        ASSERT_EQ(
            cudaMemsetAsync(
                out_suffix.gpu_data_ptr(),
                0,
                suffix_q_size * sizeof(float),
                stream),
            cudaSuccess);

        ASSERT_TRUE(kernel.prepareDynamicAttnParams(
            full_seq_len,
            /*position_offset=*/0,
            /*query_rows=*/1,
            stream));
        ASSERT_TRUE(kernel.compute_tensor(
            &q_full, &k_tensor, &v_tensor, &out_full,
            /*batch_size=*/1,
            full_seq_len,
            full_seq_len,
            n_heads,
            n_kv_heads,
            head_dim,
            /*causal=*/true,
            /*window_size=*/-1,
            nullptr,
            nullptr,
            &mpi_ctx_,
            cuda_ordinal_,
            /*head_start=*/0,
            n_heads,
            n_kv_heads,
            gqa_n_rep));

        ASSERT_TRUE(kernel.prepareDynamicAttnParams(
            full_seq_len,
            prefix_len,
            /*query_rows=*/1,
            stream));
        ASSERT_TRUE(kernel.compute_tensor(
            &q_suffix, &k_tensor, &v_tensor, &out_suffix,
            /*batch_size=*/1,
            suffix_seq_len,
            full_seq_len,
            n_heads,
            n_kv_heads,
            head_dim,
            /*causal=*/true,
            /*window_size=*/-1,
            nullptr,
            nullptr,
            &mpi_ctx_,
            cuda_ordinal_,
            /*head_start=*/0,
            n_heads,
            n_kv_heads,
            gqa_n_rep));

        ASSERT_EQ(
            cudaMemcpyAsync(
                full_output.data(),
                out_full.gpu_data_ptr(),
                full_q_size * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream),
            cudaSuccess);
        ASSERT_EQ(
            cudaMemcpyAsync(
                suffix_output.data(),
                out_suffix.gpu_data_ptr(),
                suffix_q_size * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream),
            cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        EXPECT_TRUE(expectBitwiseEqualFP32Rows(
            suffix_output.data(),
            full_output.data() + static_cast<size_t>(prefix_len) * q_cols,
            suffix_q_size,
            "CUDA FP16-KV 256+768 suffix prefill"));

        if (pv_warps == 1)
        {
            canonical_full_output = full_output;
            canonical_suffix_output = suffix_output;
        }
        else
        {
            EXPECT_TRUE(expectBitwiseEqualFP32Rows(
                full_output.data(),
                canonical_full_output.data(),
                full_q_size,
                "CUDA FP16-KV HD256 striped full prefill"));
            EXPECT_TRUE(expectBitwiseEqualFP32Rows(
                suffix_output.data(),
                canonical_suffix_output.data(),
                suffix_q_size,
                "CUDA FP16-KV HD256 striped suffix prefill"));
        }
    }

    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

/**
 * @brief Prove every FA2 physical tile and query partition preserves row math.
 *
 * Query partitioning changes only how many independent 16-row score groups a
 * block owns.  It must never change the arithmetic performed for an individual
 * row.  Physical K/V load tiles likewise change only memory traffic and barrier
 * frequency; every width must consume the same ordered 16-key arithmetic
 * microtiles.  This sweep enters the real FP32-Q production launcher for HD64,
 * HD128, and HD256, including locally sharded KV and replicated-KV TP mappings,
 * then compares the full physical-tile/query-partition cross product against
 * TILE_KV=16 with one query group byte-for-byte.  FP32 and native FP16 KV
 * storage are certified independently because they are separate production
 * template families.
 */
TEST_F(Test__CUDAFlashAttentionParity, FA2QueryPartitions_AllHeadDimsAndTPMappingsAreByteExact)
{
    SKIP_IF_NO_CUDA();

    struct QueryPartitionCase
    {
        const char *label;
        int seq_len;
        int kv_len;
        int local_q_heads;
        int visible_kv_heads;
        int head_dim;
        int head_start;
        int replicated_gqa_n_rep;
        int maximum_groups;
    };

    const std::array<QueryPartitionCase, 9> cases{{
        {"HD64 sharded Qwen0.5B", 97, 257, 14, 2, 64, 0, 0, 6},
        {"HD128 sharded Qwen7B", 128, 257, 28, 4, 128, 0, 0, 4},
        {"HD128 replicated Qwen1.5B TP4 rank3", 65, 257, 3, 2, 128, 9, 6, 4},
        {"HD256 sharded Qwen35B", 128, 257, 16, 2, 256, 0, 0, 2},
        {"HD256 replicated Qwen0.8B TP8 rank7", 65, 257, 1, 2, 256, 7, 4, 2},
        // Vector tile loads must also cover non-power-of-two row strides and
        // one-key tile tails, not only the common 64/128/256 head widths.
        {"HD48 vector row tail", 17, 33, 2, 1, 48, 0, 0, 6},
        {"HD80 vector row tail", 17, 33, 2, 1, 80, 0, 0, 4},
        {"HD160 vector row tail", 17, 33, 2, 1, 160, 0, 0, 2},
        {"HD192 vector row tail", 17, 33, 2, 1, 192, 0, 0, 2},
    }};

    if (!attention_stream_)
    {
        ASSERT_EQ(
            cudaStreamCreateWithFlags(
                &attention_stream_,
                cudaStreamNonBlocking),
            cudaSuccess);
    }
    int maximum_dynamic_shared_bytes = 0;
    ASSERT_EQ(
        cudaDeviceGetAttribute(
            &maximum_dynamic_shared_bytes,
            cudaDevAttrMaxSharedMemoryPerBlockOptin,
            cuda_ordinal_),
        cudaSuccess);
    ASSERT_GT(maximum_dynamic_shared_bytes, 0);
    ScopedFA2QueryWarpGroupPolicy query_policy;
    ScopedFA2TileKVPolicy tile_policy;

    for (const QueryPartitionCase &test_case : cases)
    {
        SCOPED_TRACE(test_case.label);
        const size_t q_elements =
            static_cast<size_t>(test_case.seq_len) *
            test_case.local_q_heads * test_case.head_dim;
        const size_t kv_elements =
            static_cast<size_t>(test_case.kv_len) *
            test_case.visible_kv_heads * test_case.head_dim;

        const std::vector<float> q_host = randomFP32(q_elements);
        const std::vector<float> k_host = randomFP32(kv_elements);
        const std::vector<float> v_host = randomFP32(kv_elements);
        std::vector<uint16_t> k_fp16(kv_elements);
        std::vector<uint16_t> v_fp16(kv_elements);
        for (size_t element = 0; element < kv_elements; ++element)
        {
            k_fp16[element] = fp32_to_fp16(k_host[element]);
            v_fp16[element] = fp32_to_fp16(v_host[element]);
        }

        ScopedCUDAAllocation d_q;
        ScopedCUDAAllocation d_k;
        ScopedCUDAAllocation d_v;
        ScopedCUDAAllocation d_output;
        ASSERT_TRUE(d_q.allocate(q_elements * sizeof(float)));
        ASSERT_TRUE(d_k.allocate(kv_elements * sizeof(float)));
        ASSERT_TRUE(d_v.allocate(kv_elements * sizeof(float)));
        ASSERT_TRUE(d_output.allocate(q_elements * sizeof(float)));
        ASSERT_EQ(
            cudaMemcpyAsync(
                d_q.get(),
                q_host.data(),
                q_elements * sizeof(float),
                cudaMemcpyHostToDevice,
                attention_stream_),
            cudaSuccess);

        for (const bool fp16_kv : std::array{false, true})
        {
            SCOPED_TRACE(fp16_kv ? "FP16 KV" : "FP32 KV");
            if (fp16_kv)
            {
                ASSERT_EQ(
                    cudaMemcpyAsync(
                        d_k.get(),
                        k_fp16.data(),
                        kv_elements * sizeof(uint16_t),
                        cudaMemcpyHostToDevice,
                        attention_stream_),
                    cudaSuccess);
                ASSERT_EQ(
                    cudaMemcpyAsync(
                        d_v.get(),
                        v_fp16.data(),
                        kv_elements * sizeof(uint16_t),
                        cudaMemcpyHostToDevice,
                        attention_stream_),
                    cudaSuccess);
            }
            else
            {
                ASSERT_EQ(
                    cudaMemcpyAsync(
                        d_k.get(),
                        k_host.data(),
                        kv_elements * sizeof(float),
                        cudaMemcpyHostToDevice,
                        attention_stream_),
                    cudaSuccess);
                ASSERT_EQ(
                    cudaMemcpyAsync(
                        d_v.get(),
                        v_host.data(),
                        kv_elements * sizeof(float),
                        cudaMemcpyHostToDevice,
                        attention_stream_),
                    cudaSuccess);
            }

            std::vector<float> canonical_output;
            std::vector<float> candidate_output(q_elements);
            for (const int tile_kv : std::array{16, 32, 64})
            {
                SCOPED_TRACE("tile_kv=" + std::to_string(tile_kv));
                tile_policy.select(tile_kv);
                for (int groups = 1;
                     groups <= test_case.maximum_groups;
                     ++groups)
                {
                    SCOPED_TRACE(
                        "query_warp_groups=" + std::to_string(groups));
                    query_policy.select(groups);
                    ASSERT_EQ(
                        cudaMemsetAsync(
                            d_output.get(),
                            0,
                            q_elements * sizeof(float),
                            attention_stream_),
                        cudaSuccess);

                    const int launch_status = fp16_kv
                                                  ? cudaFlashAttn_prefill_fa2_fp16kv(
                                                        d_q.as<float>(),
                                                        d_k.get(),
                                                        d_v.get(),
                                                        d_output.as<float>(),
                                                        /*batch_size=*/1,
                                                        test_case.seq_len,
                                                        test_case.kv_len,
                                                        test_case.local_q_heads,
                                                        test_case.visible_kv_heads,
                                                        test_case.head_dim,
                                                        /*causal=*/true,
                                                        /*window_size=*/-1,
                                                        test_case.kv_len - test_case.seq_len,
                                                        /*device_params=*/nullptr,
                                                        /*mask=*/nullptr,
                                                        static_cast<void *>(attention_stream_),
                                                        cuda_ordinal_,
                                                        test_case.head_start,
                                                        test_case.replicated_gqa_n_rep)
                                                  : cudaFlashAttn_prefill_fa2(
                                                        d_q.as<float>(),
                                                        d_k.as<float>(),
                                                        d_v.as<float>(),
                                                        d_output.as<float>(),
                                                        /*batch_size=*/1,
                                                        test_case.seq_len,
                                                        test_case.kv_len,
                                                        test_case.local_q_heads,
                                                        test_case.visible_kv_heads,
                                                        test_case.head_dim,
                                                        /*causal=*/true,
                                                        /*window_size=*/-1,
                                                        test_case.kv_len - test_case.seq_len,
                                                        /*device_params=*/nullptr,
                                                        /*mask=*/nullptr,
                                                        static_cast<void *>(attention_stream_),
                                                        cuda_ordinal_,
                                                        test_case.head_start,
                                                        test_case.replicated_gqa_n_rep);

                    // Match the public launch contract, not an implementation
                    // fallback.  Some widest tile/group cross-products exceed
                    // a device's opt-in shared-memory capacity; those exact
                    // capture requests must fail instead of silently changing
                    // padding, tile width, or row ownership.
                    const size_t required_shared_bytes =
                        llaminar2::cuda::fa2_policy::
                            fa2DynamicSharedMemoryBytes(
                                test_case.head_dim,
                                groups,
                                tile_kv);
                    const bool launchable =
                        required_shared_bytes <=
                        static_cast<size_t>(maximum_dynamic_shared_bytes);
                    if (!launchable)
                    {
                        EXPECT_EQ(launch_status, -1);
                        continue;
                    }
                    ASSERT_EQ(launch_status, 0);
                    ASSERT_EQ(
                        cudaMemcpyAsync(
                            candidate_output.data(),
                            d_output.get(),
                            q_elements * sizeof(float),
                            cudaMemcpyDeviceToHost,
                            attention_stream_),
                        cudaSuccess);
                    ASSERT_EQ(
                        cudaStreamSynchronize(attention_stream_),
                        cudaSuccess);

                    if (tile_kv == 16 && groups == 1)
                    {
                        canonical_output = candidate_output;
                    }
                    else
                    {
                        ASSERT_FALSE(canonical_output.empty());
                        EXPECT_TRUE(expectBitwiseEqualFP32Rows(
                            candidate_output.data(),
                            canonical_output.data(),
                            q_elements,
                            std::string(test_case.label) +
                                (fp16_kv ? " FP16-KV" : " FP32-KV")));
                    }
                }
            }
        }
    }
}

/**
 * @brief Reject misaligned vector K/V storage before submitting GPU work.
 *
 * Both native storage types and direct/context launch contracts require a
 * sixteen-byte-aligned base. A malformed tensor view must fail admission, not
 * submit an invalid vector load whose asynchronous error poisons a later graph.
 * The ordinary non-null arena addresses remain valid control arguments; only
 * one K or V address is displaced at a time.
 */
TEST_F(Test__CUDAFlashAttentionParity, FA2VectorKVAlignmentFailsBeforeSubmission)
{
    SKIP_IF_NO_CUDA();
    if (!attention_stream_)
        ASSERT_EQ(cudaStreamCreateWithFlags(
                      &attention_stream_, cudaStreamNonBlocking), cudaSuccess);
    ScopedCUDAAllocation arena;
    ASSERT_TRUE(arena.allocate(65536));
    auto *base = arena.as<float>();
    auto *unaligned = base + 1;
    for (const bool native_half : {false, true})
    {
        for (const bool offset_key : {false, true})
        {
            SCOPED_TRACE(native_half ? "FP16" : "FP32");
            SCOPED_TRACE(offset_key ? "misaligned K" : "misaligned V");
            const float *key = offset_key ? unaligned : base;
            const float *value = offset_key ? base : unaligned;
            const int direct = native_half
                ? cudaFlashAttn_prefill_fa2_fp16kv(
                      base, key, value, base, 1, 17, 33, 1, 1, 64,
                      true, -1, 16, nullptr, nullptr,
                      attention_stream_, cuda_ordinal_, 0, 0)
                : cudaFlashAttn_prefill_fa2(
                      base, key, value, base, 1, 17, 33, 1, 1, 64,
                      true, -1, 16, nullptr, nullptr,
                      attention_stream_, cuda_ordinal_, 0, 0);
            EXPECT_EQ(direct, -1);
            const int context = native_half
                ? cudaFlashAttn_prefill_fa2_fp16kv_context_parallel(
                      base, key, value, base, base, base, base,
                      1, 17, 33, 1, 1, 64, true, -1, 16, nullptr, nullptr,
                      256, 1, 1, 0, 1, nullptr,
                      attention_stream_, cuda_ordinal_, 0, 0)
                : cudaFlashAttn_prefill_fa2_context_parallel(
                      base, key, value, base, base, base, base,
                      1, 17, 33, 1, 1, 64, true, -1, 16, nullptr, nullptr,
                      256, 1, 1, 0, 1, nullptr,
                      attention_stream_, cuda_ordinal_, 0, 0);
            EXPECT_EQ(context, -1);
            EXPECT_EQ(cudaGetLastError(), cudaSuccess);
        }
    }
    EXPECT_EQ(cudaStreamSynchronize(attention_stream_), cudaSuccess);
}

/**
 * @brief Prove fixed-context FA2 scheduling is byte-invariant under capture.
 *
 * The ordered-node and context-grid transactions execute one shared phase-one
 * kernel specialization and one shared ascending reducer.  This matrix uses
 * nonzero randomized tensors across HD64/128/256, sharded and replicated GQA,
 * partition tails, causal boundaries, sliding windows, and an additive mask.
 * Compact cases require all three complete captured outputs to match
 * byte-for-byte. The direct transaction performs the same fixed-partition
 * arithmetic locally, while the sequence and context schedules externalize
 * those summaries before the same ordered merge. Dedicated 256K cases compare
 * the real direct and context-grid transactions for both compiled native CUDA
 * K/V types, FP16 and FP32, without constructing a 1,025-node diagnostic
 * sequence graph. Requiring byte identity prevents capture-time scheduling
 * policy from changing model math at or beyond the measured 128K horizon.
 * Non-power-of-two head widths exercise partial register stripes; poisoned
 * summaries and an allocation-end sentinel reject incomplete or padded stores.
 * Counter-addressed M512/K8192 FP16/BF16/FP32 inputs additionally expose a
 * changed contraction of the denominator rescale and tile sum in multi-row
 * register layouts. Complete native FP16 tensor buckets instead compare with
 * an independent FP64 SDPA oracle and repeat their own captured policy exactly;
 * FP16 tensor arithmetic and scalar FP32 arithmetic are distinct contracts.
 * Nonzero sharded head offsets retain the same local
 * arithmetic because only replicated KV uses a global head mapping.
 * Phase-split TP prefill reads a replicated decode cache: dense and MoE
 * witnesses retain that full KV stride and both global participant
 * offsets, preventing a local-head fixture from missing production work.
 */
TEST_F(
    Test__CUDAFlashAttentionParity,
    FA2CapturedContextTransactionsPreserveDeclaredArithmetic)
{
    SKIP_IF_NO_CUDA();

    /** Input families distinguish ordinary geometry coverage from contraction witnesses. */
    enum class ContextDataPattern { Gaussian, CounterAddressed };
    /** Native storage is independent of the shared FP32 probability/value contract. */
    enum class ContextKVFormat { FP16, FP32, BF16 };

    struct ContextCase
    {
        const char *label;
        int seq_len;
        int kv_len;
        int n_heads;
        int n_kv_heads;
        int head_dim;
        int head_start;
        int replicated_gqa_n_rep;
        int context_partition_size;
        int window_size;
        bool use_additive_mask;
        bool sweep_physical_candidates = true;
        bool capture_partitioned_sequence = true;
        ContextKVFormat kv_format = ContextKVFormat::FP16;
        ContextDataPattern data_pattern = ContextDataPattern::Gaussian;
    };

    constexpr std::array<ContextCase, 31> cases{{
        {"HD64 sharded partition tail", 17, 257, 14, 2, 64,
         0, 0, 256, -1, false},
        {"HD128 replicated TP4 window", 33, 513, 3, 2, 128,
         9, 6, 256, 191, false},
        {"HD256 sharded additive mask", 17, 1025, 16, 2, 256,
         0, 0, 256, -1, true},
        {"HD256 replicated TP8 rank7", 16, 1025, 2, 2, 256,
         14, 8, 256, -1, false},
        {"HD48 partial summary stripe", 17, 257, 2, 1, 48,
         0, 0, 256, -1, false},
        {"HD80 partial summary stripe", 17, 257, 2, 1, 80,
         0, 0, 256, -1, false},
        {"HD160 partial summary stripe", 17, 257, 2, 1, 160,
         0, 0, 256, -1, false},
        {"HD192 partial summary stripe", 17, 257, 2, 1, 192,
         0, 0, 256, -1, false},
        {.label = "HD256 M512 K8192 FP16 denominator contraction",
         .seq_len = 512, .kv_len = 8192, .n_heads = 8, .n_kv_heads = 1,
         .head_dim = 256, .head_start = 0, .replicated_gqa_n_rep = 0,
         .context_partition_size = 256, .window_size = -1,
         .use_additive_mask = false, .sweep_physical_candidates = false,
         .capture_partitioned_sequence = false, .kv_format = ContextKVFormat::FP16,
         .data_pattern = ContextDataPattern::CounterAddressed},
        {.label = "HD256 M512 K8192 FP32 denominator contraction",
         .seq_len = 512, .kv_len = 8192, .n_heads = 8, .n_kv_heads = 1,
         .head_dim = 256, .head_start = 0, .replicated_gqa_n_rep = 0,
         .context_partition_size = 256, .window_size = -1,
         .use_additive_mask = false, .sweep_physical_candidates = false,
         .capture_partitioned_sequence = false, .kv_format = ContextKVFormat::FP32,
         .data_pattern = ContextDataPattern::CounterAddressed},
        {.label = "HD256 M512 K8192 BF16 denominator contraction",
         .seq_len = 512, .kv_len = 8192, .n_heads = 8, .n_kv_heads = 1,
         .head_dim = 256, .head_start = 0, .replicated_gqa_n_rep = 0,
         .context_partition_size = 256, .window_size = -1,
         .use_additive_mask = false, .sweep_physical_candidates = false,
         .capture_partitioned_sequence = false, .kv_format = ContextKVFormat::BF16,
         .data_pattern = ContextDataPattern::CounterAddressed},
        {.label = "HD256 M512 K8192 FP16 denominator contraction sharded offset8",
         .seq_len = 512, .kv_len = 8192, .n_heads = 8, .n_kv_heads = 1,
         .head_dim = 256, .head_start = 8, .replicated_gqa_n_rep = 0,
         .context_partition_size = 256, .window_size = -1,
         .use_additive_mask = false, .sweep_physical_candidates = false,
         .capture_partitioned_sequence = false, .kv_format = ContextKVFormat::FP16,
         .data_pattern = ContextDataPattern::CounterAddressed},
        {.label = "HD256 M512 K8192 FP32 denominator contraction sharded offset8",
         .seq_len = 512, .kv_len = 8192, .n_heads = 8, .n_kv_heads = 1,
         .head_dim = 256, .head_start = 8, .replicated_gqa_n_rep = 0,
         .context_partition_size = 256, .window_size = -1,
         .use_additive_mask = false, .sweep_physical_candidates = false,
         .capture_partitioned_sequence = false, .kv_format = ContextKVFormat::FP32,
         .data_pattern = ContextDataPattern::CounterAddressed},
        {.label = "HD256 M512 K8192 BF16 denominator contraction sharded offset8",
         .seq_len = 512, .kv_len = 8192, .n_heads = 8, .n_kv_heads = 1,
         .head_dim = 256, .head_start = 8, .replicated_gqa_n_rep = 0,
         .context_partition_size = 256, .window_size = -1,
         .use_additive_mask = false, .sweep_physical_candidates = false,
         .capture_partitioned_sequence = false, .kv_format = ContextKVFormat::BF16,
         .data_pattern = ContextDataPattern::CounterAddressed},
        {.label = "HD256 M512 K8192 FP16 MoE replicated KV offset0",
         .seq_len = 512, .kv_len = 8192, .n_heads = 8, .n_kv_heads = 2,
         .head_dim = 256, .head_start = 0, .replicated_gqa_n_rep = 8,
         .context_partition_size = 256, .window_size = -1,
         .use_additive_mask = false, .sweep_physical_candidates = false,
         .capture_partitioned_sequence = false, .kv_format = ContextKVFormat::FP16,
         .data_pattern = ContextDataPattern::CounterAddressed},
        {.label = "HD256 M512 K8192 FP32 MoE replicated KV offset0",
         .seq_len = 512, .kv_len = 8192, .n_heads = 8, .n_kv_heads = 2,
         .head_dim = 256, .head_start = 0, .replicated_gqa_n_rep = 8,
         .context_partition_size = 256, .window_size = -1,
         .use_additive_mask = false, .sweep_physical_candidates = false,
         .capture_partitioned_sequence = false, .kv_format = ContextKVFormat::FP32,
         .data_pattern = ContextDataPattern::CounterAddressed},
        {.label = "HD256 M512 K8192 BF16 MoE replicated KV offset0",
         .seq_len = 512, .kv_len = 8192, .n_heads = 8, .n_kv_heads = 2,
         .head_dim = 256, .head_start = 0, .replicated_gqa_n_rep = 8,
         .context_partition_size = 256, .window_size = -1,
         .use_additive_mask = false, .sweep_physical_candidates = false,
         .capture_partitioned_sequence = false, .kv_format = ContextKVFormat::BF16,
         .data_pattern = ContextDataPattern::CounterAddressed},
        {.label = "HD256 M512 K8192 FP16 MoE replicated KV offset8",
         .seq_len = 512, .kv_len = 8192, .n_heads = 8, .n_kv_heads = 2,
         .head_dim = 256, .head_start = 8, .replicated_gqa_n_rep = 8,
         .context_partition_size = 256, .window_size = -1,
         .use_additive_mask = false, .sweep_physical_candidates = false,
         .capture_partitioned_sequence = false, .kv_format = ContextKVFormat::FP16,
         .data_pattern = ContextDataPattern::CounterAddressed},
        {.label = "HD256 M512 K8192 FP32 MoE replicated KV offset8",
         .seq_len = 512, .kv_len = 8192, .n_heads = 8, .n_kv_heads = 2,
         .head_dim = 256, .head_start = 8, .replicated_gqa_n_rep = 8,
         .context_partition_size = 256, .window_size = -1,
         .use_additive_mask = false, .sweep_physical_candidates = false,
         .capture_partitioned_sequence = false, .kv_format = ContextKVFormat::FP32,
         .data_pattern = ContextDataPattern::CounterAddressed},
        {.label = "HD256 M512 K8192 BF16 MoE replicated KV offset8",
         .seq_len = 512, .kv_len = 8192, .n_heads = 8, .n_kv_heads = 2,
         .head_dim = 256, .head_start = 8, .replicated_gqa_n_rep = 8,
         .context_partition_size = 256, .window_size = -1,
         .use_additive_mask = false, .sweep_physical_candidates = false,
         .capture_partitioned_sequence = false, .kv_format = ContextKVFormat::BF16,
         .data_pattern = ContextDataPattern::CounterAddressed},
        {.label = "HD256 M512 K8192 FP16 dense replicated KV offset0",
         .seq_len = 512, .kv_len = 8192, .n_heads = 12, .n_kv_heads = 4,
         .head_dim = 256, .head_start = 0, .replicated_gqa_n_rep = 6,
         .context_partition_size = 256, .window_size = -1,
         .use_additive_mask = false, .sweep_physical_candidates = false,
         .capture_partitioned_sequence = false, .kv_format = ContextKVFormat::FP16,
         .data_pattern = ContextDataPattern::CounterAddressed},
        {.label = "HD256 M512 K8192 FP32 dense replicated KV offset0",
         .seq_len = 512, .kv_len = 8192, .n_heads = 12, .n_kv_heads = 4,
         .head_dim = 256, .head_start = 0, .replicated_gqa_n_rep = 6,
         .context_partition_size = 256, .window_size = -1,
         .use_additive_mask = false, .sweep_physical_candidates = false,
         .capture_partitioned_sequence = false, .kv_format = ContextKVFormat::FP32,
         .data_pattern = ContextDataPattern::CounterAddressed},
        {.label = "HD256 M512 K8192 BF16 dense replicated KV offset0",
         .seq_len = 512, .kv_len = 8192, .n_heads = 12, .n_kv_heads = 4,
         .head_dim = 256, .head_start = 0, .replicated_gqa_n_rep = 6,
         .context_partition_size = 256, .window_size = -1,
         .use_additive_mask = false, .sweep_physical_candidates = false,
         .capture_partitioned_sequence = false, .kv_format = ContextKVFormat::BF16,
         .data_pattern = ContextDataPattern::CounterAddressed},
        {.label = "HD256 M512 K8192 FP16 dense replicated KV offset12",
         .seq_len = 512, .kv_len = 8192, .n_heads = 12, .n_kv_heads = 4,
         .head_dim = 256, .head_start = 12, .replicated_gqa_n_rep = 6,
         .context_partition_size = 256, .window_size = -1,
         .use_additive_mask = false, .sweep_physical_candidates = false,
         .capture_partitioned_sequence = false, .kv_format = ContextKVFormat::FP16,
         .data_pattern = ContextDataPattern::CounterAddressed},
        {.label = "HD256 M512 K8192 FP32 dense replicated KV offset12",
         .seq_len = 512, .kv_len = 8192, .n_heads = 12, .n_kv_heads = 4,
         .head_dim = 256, .head_start = 12, .replicated_gqa_n_rep = 6,
         .context_partition_size = 256, .window_size = -1,
         .use_additive_mask = false, .sweep_physical_candidates = false,
         .capture_partitioned_sequence = false, .kv_format = ContextKVFormat::FP32,
         .data_pattern = ContextDataPattern::CounterAddressed},
        {.label = "HD256 M512 K8192 BF16 dense replicated KV offset12",
         .seq_len = 512, .kv_len = 8192, .n_heads = 12, .n_kv_heads = 4,
         .head_dim = 256, .head_start = 12, .replicated_gqa_n_rep = 6,
         .context_partition_size = 256, .window_size = -1,
         .use_additive_mask = false, .sweep_physical_candidates = false,
         .capture_partitioned_sequence = false, .kv_format = ContextKVFormat::BF16,
         .data_pattern = ContextDataPattern::CounterAddressed},
        {.label = "HD256 M512 K8192 FP16 dense local KV shard",
         .seq_len = 512, .kv_len = 8192, .n_heads = 12, .n_kv_heads = 2,
         .head_dim = 256, .head_start = 0, .replicated_gqa_n_rep = 0,
         .context_partition_size = 256, .window_size = -1,
         .use_additive_mask = false, .sweep_physical_candidates = false,
         .capture_partitioned_sequence = false, .kv_format = ContextKVFormat::FP16,
         .data_pattern = ContextDataPattern::CounterAddressed},
        {.label = "HD256 M512 K8192 FP16 single-device MoE heads",
         .seq_len = 512, .kv_len = 8192, .n_heads = 16, .n_kv_heads = 2,
         .head_dim = 256, .head_start = 0, .replicated_gqa_n_rep = 0,
         .context_partition_size = 256, .window_size = -1,
         .use_additive_mask = false, .sweep_physical_candidates = false,
         .capture_partitioned_sequence = false, .kv_format = ContextKVFormat::FP16,
         .data_pattern = ContextDataPattern::CounterAddressed},
        {.label = "HD256 M512 K8192 FP16 single-device dense heads",
         .seq_len = 512, .kv_len = 8192, .n_heads = 24, .n_kv_heads = 4,
         .head_dim = 256, .head_start = 0, .replicated_gqa_n_rep = 0,
         .context_partition_size = 256, .window_size = -1,
         .use_additive_mask = false, .sweep_physical_candidates = false,
         .capture_partitioned_sequence = false, .kv_format = ContextKVFormat::FP16,
         .data_pattern = ContextDataPattern::CounterAddressed},
        // Keep the tuning corpus bounded at 128K while proving that the real
        // captured direct and context-parallel transactions remain byte-exact
        // at the 256K production capacity boundary.  The compact cases above
        // exhaustively cross physical slot/reducer candidates; repeating that
        // Cartesian sweep here would add no new arithmetic coverage.
        {"HD64 256K FP16 capacity totality", 17, 262144, 1, 1, 64,
         0, 0, 256, -1, false,
         /*sweep_physical_candidates=*/false,
         /*capture_partitioned_sequence=*/false},
        {"HD64 256K FP32 capacity totality", 17, 262144, 1, 1, 64,
         0, 0, 256, -1, false,
         /*sweep_physical_candidates=*/false,
         /*capture_partitioned_sequence=*/false,
         /*kv_format=*/ContextKVFormat::FP32},
    }};

    if (!attention_stream_)
    {
        ASSERT_EQ(
            cudaStreamCreateWithFlags(
                &attention_stream_, cudaStreamNonBlocking),
            cudaSuccess);
    }
    ScopedFA2QueryWarpGroupPolicy query_policy;
    ScopedFA2TileKVPolicy tile_policy;
    ScopedFA2HD256PVWarpPolicy pv_policy;
    const int ordinary_pv_warps = debugEnv().attention.cuda_fa2_hd256_pv_warps;
    query_policy.select(/*generic=*/0);
    tile_policy.select(/*generic=*/0);

    using TensorGeometry = llaminar2::cuda::tensor_prefill::HeadGeometry;
    constexpr std::array tensor_geometries{
        TensorGeometry::Local8x1, TensorGeometry::Local12x2,
        TensorGeometry::Local16x2, TensorGeometry::Local24x4,
        TensorGeometry::Replicated8x2, TensorGeometry::Replicated12x4};
    std::array<bool, tensor_geometries.size()> tensor_entries_seen{};

    for (const ContextCase &test_case : cases)
    {
        SCOPED_TRACE(test_case.label);
        const bool fp32_kv = test_case.kv_format == ContextKVFormat::FP32;
        const bool bf16_kv = test_case.kv_format == ContextKVFormat::BF16;
        const bool contraction_witness =
            test_case.data_pattern == ContextDataPattern::CounterAddressed;
        // Pin the row-reuse geometry independently of the test GPU's SM count.
        // Other cases retain automatic geometry and their full candidate sweep.
        query_policy.select(contraction_witness ? 2 : 0);
        tile_policy.select(contraction_witness ? 16 : 0);
        pv_policy.select(contraction_witness ? 2 : ordinary_pv_warps);
        ASSERT_FALSE(
            (fp32_kv || bf16_kv) &&
            test_case.capture_partitioned_sequence)
            << "This diagnostic sequence-node ABI accepts FP16 storage; other "
               "native formats use the production context-grid transaction";
        const int context_partitions =
            (test_case.kv_len + test_case.context_partition_size - 1) /
            test_case.context_partition_size;
        const size_t output_elements =
            static_cast<size_t>(test_case.seq_len) *
            test_case.n_heads * test_case.head_dim;
        const size_t kv_elements =
            static_cast<size_t>(test_case.kv_len) *
            test_case.n_kv_heads * test_case.head_dim;
        const size_t summary_scalars =
            static_cast<size_t>(test_case.seq_len) *
            test_case.n_heads * context_partitions;
        const size_t summary_elements =
            summary_scalars * test_case.head_dim;
        constexpr size_t summary_guard_elements = 16;

        std::vector<float> q_host = contraction_witness
                                       ? std::vector<float>(output_elements)
                                       : randomFP32(output_elements);
        std::vector<float> k_source = contraction_witness
                                         ? std::vector<float>(kv_elements)
                                         : randomFP32(kv_elements);
        std::vector<float> v_source = contraction_witness
                                         ? std::vector<float>(kv_elements)
                                         : randomFP32(kv_elements);
        std::vector<uint16_t> k_native(kv_elements);
        std::vector<uint16_t> v_native(kv_elements);
        if (contraction_witness)
        {
            /** Deterministic element-address mixing; no shared RNG or thread-order state. */
            const auto mix = [](uint32_t value)
            {
                value ^= value >> 16;
                value *= 0x7feb352du;
                value ^= value >> 15;
                value *= 0x846ca68bu;
                return value ^ (value >> 16);
            };
#pragma omp parallel for
            for (size_t element = 0; element < output_elements; ++element)
                q_host[element] =
                    (static_cast<int>(mix(static_cast<uint32_t>(element) ^ 123u) & 2047u) - 1024) / 512.0f;
#pragma omp parallel for
            for (size_t element = 0; element < kv_elements; ++element)
            {
                const uint32_t key = mix(static_cast<uint32_t>(element) ^ 456u);
                const uint32_t value = mix(static_cast<uint32_t>(element) ^ 789u);
                k_native[element] = static_cast<uint16_t>(0x2800u + (key & 0xfffu) + ((key >> 1) & 0x8000u));
                v_native[element] = static_cast<uint16_t>(0x2800u + (value & 0xfffu) + ((value >> 1) & 0x8000u));
                k_source[element] = fp16_to_fp32(k_native[element]);
                v_source[element] = fp16_to_fp32(v_native[element]);
                if (bf16_kv)
                {
                    // Truncate to valid native BF16 values before upload. The
                    // oracle compares identical bytes through both schedules.
                    k_native[element] = static_cast<uint16_t>(
                        std::bit_cast<uint32_t>(k_source[element]) >> 16);
                    v_native[element] = static_cast<uint16_t>(
                        std::bit_cast<uint32_t>(v_source[element]) >> 16);
                }
            }
        }
        else
        {
            for (size_t element = 0; element < kv_elements; ++element)
            {
                k_native[element] = bf16_kv
                    ? static_cast<uint16_t>(std::bit_cast<uint32_t>(k_source[element]) >> 16)
                    : fp32_to_fp16(k_source[element]);
                v_native[element] = bf16_kv
                    ? static_cast<uint16_t>(std::bit_cast<uint32_t>(v_source[element]) >> 16)
                    : fp32_to_fp16(v_source[element]);
            }
        }

        std::vector<float> mask_host;
        if (test_case.use_additive_mask)
        {
            mask_host.assign(
                static_cast<size_t>(test_case.seq_len) * test_case.kv_len,
                0.0f);
            for (int row = 0; row < test_case.seq_len; ++row)
            {
                // Mask one complete 16-key arithmetic microtile and add a
                // finite bias elsewhere. This specifically exercises the
                // neutral all-masked update on both sides of a partition.
                for (int key = test_case.context_partition_size - 16;
                     key < test_case.context_partition_size;
                     ++key)
                {
                    mask_host[static_cast<size_t>(row) * test_case.kv_len + key] =
                        -1.0e30f;
                }
                for (int key = 7; key < test_case.kv_len; key += 97)
                {
                    mask_host[static_cast<size_t>(row) * test_case.kv_len + key] =
                        -0.125f;
                }
            }
        }

        ScopedCUDAAllocation d_q;
        ScopedCUDAAllocation d_k;
        ScopedCUDAAllocation d_v;
        ScopedCUDAAllocation d_direct_output;
        ScopedCUDAAllocation d_sequence_output;
        ScopedCUDAAllocation d_context_output;
        ScopedCUDAAllocation d_partial_output;
        ScopedCUDAAllocation d_partial_m;
        ScopedCUDAAllocation d_partial_l;
        ScopedCUDAAllocation d_mask;
        ASSERT_TRUE(d_q.allocate(output_elements * sizeof(float)));
        const size_t kv_element_bytes = fp32_kv
                                            ? sizeof(float)
                                            : sizeof(uint16_t);
        ASSERT_TRUE(d_k.allocate(kv_elements * kv_element_bytes));
        ASSERT_TRUE(d_v.allocate(kv_elements * kv_element_bytes));
        ASSERT_TRUE(d_direct_output.allocate(output_elements * sizeof(float)));
        ASSERT_TRUE(d_sequence_output.allocate(output_elements * sizeof(float)));
        ASSERT_TRUE(d_context_output.allocate(output_elements * sizeof(float)));
        ASSERT_TRUE(d_partial_output.allocate(
            (summary_elements + summary_guard_elements) * sizeof(float)));
        ASSERT_TRUE(d_partial_m.allocate(summary_scalars * sizeof(float)));
        ASSERT_TRUE(d_partial_l.allocate(summary_scalars * sizeof(float)));
        if (test_case.use_additive_mask)
        {
            ASSERT_TRUE(d_mask.allocate(mask_host.size() * sizeof(float)));
        }

        ASSERT_EQ(
            cudaMemcpyAsync(
                d_q.get(), q_host.data(),
                output_elements * sizeof(float),
                cudaMemcpyHostToDevice, attention_stream_),
            cudaSuccess);
        ASSERT_EQ(
            cudaMemcpyAsync(
                d_k.get(),
                fp32_kv
                    ? static_cast<const void *>(k_source.data())
                    : static_cast<const void *>(k_native.data()),
                kv_elements * kv_element_bytes,
                cudaMemcpyHostToDevice, attention_stream_),
            cudaSuccess);
        ASSERT_EQ(
            cudaMemcpyAsync(
                d_v.get(),
                fp32_kv
                    ? static_cast<const void *>(v_source.data())
                    : static_cast<const void *>(v_native.data()),
                kv_elements * kv_element_bytes,
                cudaMemcpyHostToDevice, attention_stream_),
            cudaSuccess);
        if (test_case.use_additive_mask)
        {
            ASSERT_EQ(
                cudaMemcpyAsync(
                    d_mask.get(), mask_host.data(),
                    mask_host.size() * sizeof(float),
                    cudaMemcpyHostToDevice, attention_stream_),
                cudaSuccess);
        }

        const float *mask = test_case.use_additive_mask
                                ? d_mask.as<float>()
                                : nullptr;
        const auto launch_canonical =
            [&](bool context_parallel,
                int reducer_dimension_warps = 0,
                int context_partition_slots = 0) -> int
        {
            const int selected_partition_slots =
                context_partition_slots > 0
                    ? context_partition_slots
                    : context_partitions;
            if (fp32_kv)
            {
                if (!context_parallel)
                    return -1;
                return cudaFlashAttn_prefill_fa2_context_parallel(
                    d_q.as<float>(),
                    d_k.as<float>(),
                    d_v.as<float>(),
                    d_context_output.as<float>(),
                    d_partial_output.as<float>(),
                    d_partial_m.as<float>(),
                    d_partial_l.as<float>(),
                    /*batch_size=*/1,
                    test_case.seq_len,
                    test_case.kv_len,
                    test_case.n_heads,
                    test_case.n_kv_heads,
                    test_case.head_dim,
                    /*causal=*/true,
                    test_case.window_size,
                    test_case.kv_len - test_case.seq_len,
                    /*device_params=*/nullptr,
                    mask,
                    test_case.context_partition_size,
                    context_partitions,
                    selected_partition_slots,
                    /*device_direct_partition_limit=*/0,
                    reducer_dimension_warps,
                    /*capture_conditional=*/nullptr,
                    static_cast<void *>(attention_stream_),
                    cuda_ordinal_,
                    test_case.head_start,
                    test_case.replicated_gqa_n_rep);
            }

            const auto context_launcher = bf16_kv
                ? cudaFlashAttn_prefill_fa2_bf16kv_context_parallel
                : cudaFlashAttn_prefill_fa2_fp16kv_context_parallel;
            auto launcher = context_parallel
                                ? context_launcher
                                : cudaFlashAttn_prefill_fa2_fp16kv_partitioned_sequence;
            return launcher(
                d_q.as<float>(),
                d_k.get(),
                d_v.get(),
                context_parallel
                    ? d_context_output.as<float>()
                    : d_sequence_output.as<float>(),
                d_partial_output.as<float>(),
                d_partial_m.as<float>(),
                d_partial_l.as<float>(),
                /*batch_size=*/1,
                test_case.seq_len,
                test_case.kv_len,
                test_case.n_heads,
                test_case.n_kv_heads,
                test_case.head_dim,
                /*causal=*/true,
                test_case.window_size,
                test_case.kv_len - test_case.seq_len,
                /*device_params=*/nullptr,
                mask,
                test_case.context_partition_size,
                context_partitions,
                selected_partition_slots,
                /*device_direct_partition_limit=*/0,
                reducer_dimension_warps,
                /*capture_conditional=*/nullptr,
                static_cast<void *>(attention_stream_),
                cuda_ordinal_,
                test_case.head_start,
                test_case.replicated_gqa_n_rep);
        };

        // Prime every specialization and retain the ordinary direct result as
        // an independent semantic comparison outside the canonical byte gate.
        const auto launch_direct = [&]() -> int
        {
            if (fp32_kv)
            {
                return cudaFlashAttn_prefill_fa2(
                    d_q.as<float>(),
                    d_k.as<float>(),
                    d_v.as<float>(),
                    d_direct_output.as<float>(),
                    /*batch_size=*/1,
                    test_case.seq_len,
                    test_case.kv_len,
                    test_case.n_heads,
                    test_case.n_kv_heads,
                    test_case.head_dim,
                    /*causal=*/true,
                    test_case.window_size,
                    test_case.kv_len - test_case.seq_len,
                    /*device_params=*/nullptr,
                    mask,
                    static_cast<void *>(attention_stream_),
                    cuda_ordinal_,
                    test_case.head_start,
                    test_case.replicated_gqa_n_rep);
            }
            const auto launcher = bf16_kv
                ? cudaFlashAttn_prefill_fa2_bf16kv : cudaFlashAttn_prefill_fa2_fp16kv;
            return launcher(
                d_q.as<float>(),
                d_k.get(),
                d_v.get(),
                d_direct_output.as<float>(),
                /*batch_size=*/1,
                test_case.seq_len,
                test_case.kv_len,
                test_case.n_heads,
                test_case.n_kv_heads,
                test_case.head_dim,
                /*causal=*/true,
                test_case.window_size,
                test_case.kv_len - test_case.seq_len,
                /*device_params=*/nullptr,
                mask,
                static_cast<void *>(attention_stream_),
                cuda_ordinal_,
                test_case.head_start,
                test_case.replicated_gqa_n_rep);
        };
        ASSERT_EQ(launch_direct(), 0);
        if (test_case.capture_partitioned_sequence)
        {
            ASSERT_EQ(launch_canonical(/*context_parallel=*/false), 0);
        }
        ASSERT_EQ(launch_canonical(/*context_parallel=*/true), 0);
        ASSERT_EQ(cudaStreamSynchronize(attention_stream_), cudaSuccess);

        /** Poison every consumed summary and its suffix before retained replay. */
        const auto poison_summaries = [&]()
        {
            ASSERT_EQ(cudaMemsetAsync(
                d_partial_output.get(), 0xff,
                (summary_elements + summary_guard_elements) * sizeof(float),
                attention_stream_), cudaSuccess);
            ASSERT_EQ(cudaMemsetAsync(
                d_partial_m.get(), 0xff, summary_scalars * sizeof(float),
                attention_stream_), cudaSuccess);
            ASSERT_EQ(cudaMemsetAsync(
                d_partial_l.get(), 0xff, summary_scalars * sizeof(float),
                attention_stream_), cudaSuccess);
        };
        /** Check exact output extent at this test's explicit result boundary. */
        const auto check_summary_guard = [&]()
        {
            std::array<uint32_t, summary_guard_elements> guard{};
            ASSERT_EQ(cudaMemcpyAsync(
                guard.data(), d_partial_output.as<float>() + summary_elements,
                sizeof(guard), cudaMemcpyDeviceToHost, attention_stream_),
                cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(attention_stream_), cudaSuccess);
            for (const uint32_t word : guard)
                EXPECT_EQ(word, UINT32_MAX) << "Context summary overran its live extent";
        };

        cudaGraph_t sequence_graph = nullptr;
        cudaGraph_t context_graph = nullptr;
        cudaGraphExec_t sequence_exec = nullptr;
        cudaGraphExec_t context_exec = nullptr;

        const auto capture_transaction =
            [&](bool context_parallel,
                int reducer_dimension_warps,
                int context_partition_slots,
                cudaGraph_t *graph,
                cudaGraphExec_t *exec)
        {
            bool launch_recorded = false;
            cudaError_t end_status = cudaSuccess;
            {
                GraphCaptureGuard capture_guard;
                ASSERT_EQ(
                    cudaStreamBeginCapture(
                        attention_stream_, cudaStreamCaptureModeGlobal),
                    cudaSuccess);
                launch_recorded =
                    launch_canonical(
                        context_parallel,
                        reducer_dimension_warps,
                        context_partition_slots) == 0;
                end_status =
                    cudaStreamEndCapture(attention_stream_, graph);
            }
            ASSERT_TRUE(launch_recorded);
            ASSERT_EQ(end_status, cudaSuccess);
            ASSERT_NE(*graph, nullptr);
            ASSERT_EQ(
                cudaGraphInstantiate(exec, *graph, nullptr, nullptr, 0),
                cudaSuccess);

            size_t node_count = 0;
            ASSERT_EQ(cudaGraphGetNodes(*graph, nullptr, &node_count), cudaSuccess);
            EXPECT_EQ(
                node_count,
                context_parallel
                    ? 2u
                    : static_cast<size_t>(context_partitions + 1));
        };

        if (test_case.capture_partitioned_sequence)
        {
            capture_transaction(
                /*context_parallel=*/false,
                /*reducer_dimension_warps=*/0,
                /*context_partition_slots=*/context_partitions,
                &sequence_graph,
                &sequence_exec);
            ASSERT_FALSE(::testing::Test::HasFatalFailure());
        }
        capture_transaction(
            /*context_parallel=*/true,
            /*reducer_dimension_warps=*/0,
            /*context_partition_slots=*/context_partitions,
            &context_graph,
            &context_exec);
        ASSERT_FALSE(::testing::Test::HasFatalFailure());

        ASSERT_NO_FATAL_FAILURE(poison_summaries());
        if (test_case.capture_partitioned_sequence)
        {
            ASSERT_EQ(cudaGraphLaunch(sequence_exec, attention_stream_), cudaSuccess);
        }
        ASSERT_EQ(cudaGraphLaunch(context_exec, attention_stream_), cudaSuccess);

        std::vector<float> direct_output(output_elements);
        std::vector<float> sequence_output(output_elements);
        std::vector<float> context_output(output_elements);
        ASSERT_EQ(
            cudaMemcpyAsync(
                direct_output.data(), d_direct_output.get(),
                output_elements * sizeof(float),
                cudaMemcpyDeviceToHost, attention_stream_),
            cudaSuccess);
        if (test_case.capture_partitioned_sequence)
        {
            ASSERT_EQ(
                cudaMemcpyAsync(
                    sequence_output.data(), d_sequence_output.get(),
                    output_elements * sizeof(float),
                    cudaMemcpyDeviceToHost, attention_stream_),
                cudaSuccess);
        }
        ASSERT_EQ(
            cudaMemcpyAsync(
                context_output.data(), d_context_output.get(),
                output_elements * sizeof(float),
                cudaMemcpyDeviceToHost, attention_stream_),
            cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(attention_stream_), cudaSuccess);
        ASSERT_NO_FATAL_FAILURE(check_summary_guard());

        if (test_case.capture_partitioned_sequence)
        {
            EXPECT_TRUE(expectBitwiseEqualFP32Rows(
                context_output.data(),
                sequence_output.data(),
                output_elements,
                test_case.label));
        }
        // Authenticate the arithmetic from the actual retained function,
        // rather than inferring it from a model name or a test-case label.
        bool tensor_arithmetic = false;
        size_t native_count = 0;
        ASSERT_EQ(cudaGraphGetNodes(context_graph, nullptr, &native_count), cudaSuccess);
        std::vector<cudaGraphNode_t> native_nodes(native_count);
        ASSERT_EQ(cudaGraphGetNodes(context_graph, native_nodes.data(), &native_count), cudaSuccess);
        for (const auto node : native_nodes)
        {
            cudaKernelNodeParams native{};
            ASSERT_EQ(cudaGraphKernelNodeGetParams(node, &native), cudaSuccess);
            for (size_t index = 0; index < tensor_geometries.size(); ++index)
            {
                if (native.func == reinterpret_cast<void *>(
                        llaminar2::cuda::tensor_prefill::kernel(tensor_geometries[index])))
                {
                    tensor_arithmetic = true;
                    tensor_entries_seen[index] = true;
                }
            }
        }
        if (!tensor_arithmetic)
        {
            EXPECT_TRUE(expectBitwiseEqualFP32Rows(
                context_output.data(), direct_output.data(), output_elements,
                std::string(test_case.label) + " direct/context schedule"));
        }
        else
        {
            ASSERT_FALSE(fp32_kv || bf16_kv);
            ASSERT_EQ(test_case.head_dim, 256);
            ASSERT_EQ(test_case.seq_len, 512);
            ASSERT_FALSE(test_case.capture_partitioned_sequence);
            // Declare structural rows across every warp and shared query-tile
            // boundary. Every head and all 256 output columns are observed;
            // independent FP64 softmax consumes the exact native operands.
            constexpr std::array sampled_rows{0, 127, 128, 255, 256, 383, 384, 511};
            std::vector<double> errors(sampled_rows.size() * test_case.n_heads);
            std::vector<double> norms(errors.size()), maxima(errors.size());
            double value_amplitude = 0;
            for (const float value : v_source)
                value_amplitude = std::max(value_amplitude, std::abs(static_cast<double>(value)));
            ASSERT_GT(value_amplitude, 0);
#pragma omp parallel for
            for (size_t sample = 0; sample < errors.size(); ++sample)
            {
                const int row = sampled_rows[sample / test_case.n_heads];
                const int head = sample % test_case.n_heads;
                const int kv_head = test_case.replicated_gqa_n_rep > 0
                    ? (test_case.head_start + head) / test_case.replicated_gqa_n_rep
                    : head / (test_case.n_heads / test_case.n_kv_heads);
                const int visible = test_case.kv_len - test_case.seq_len + row + 1;
                std::array<double, 256> query{}, expected{};
                for (int dimension = 0; dimension < 256; ++dimension)
                    query[dimension] = fp16_to_fp32(fp32_to_fp16(
                        q_host[(static_cast<size_t>(row) * test_case.n_heads + head) * 256 + dimension]));
                std::vector<double> probabilities(visible);
                double maximum = -std::numeric_limits<double>::infinity(), denominator = 0;
                for (int key = 0; key < visible; ++key)
                {
                    double dot = 0;
                    const size_t base = (static_cast<size_t>(key) * test_case.n_kv_heads + kv_head) * 256;
                    for (int dimension = 0; dimension < 256; ++dimension)
                        dot += query[dimension] * k_source[base + dimension];
                    probabilities[key] = dot / 16.0;
                    maximum = std::max(maximum, probabilities[key]);
                }
                for (int key = 0; key < visible; ++key)
                {
                    const double probability = std::exp(probabilities[key] - maximum);
                    denominator += probability;
                    const size_t base = (static_cast<size_t>(key) * test_case.n_kv_heads + kv_head) * 256;
                    for (int dimension = 0; dimension < 256; ++dimension)
                        expected[dimension] += probability * v_source[base + dimension];
                }
                for (int dimension = 0; dimension < 256; ++dimension)
                {
                    const double reference = expected[dimension] / denominator;
                    const double observed = context_output[(static_cast<size_t>(row) * test_case.n_heads + head) * 256 + dimension];
                    const double delta = observed - reference;
                    errors[sample] += delta * delta;
                    norms[sample] += reference * reference;
                    maxima[sample] = std::max(maxima[sample], std::abs(delta) / value_amplitude);
                }
            }
            double squared_error = 0, squared_norm = 0, maximum_normalized = 0;
            for (size_t sample = 0; sample < errors.size(); ++sample)
            {
                squared_error += errors[sample];
                squared_norm += norms[sample];
                maximum_normalized = std::max(maximum_normalized, maxima[sample]);
            }
            EXPECT_LE(maximum_normalized, 2.0e-4);
            EXPECT_LE(std::sqrt(squared_error / std::max(squared_norm, 1.0e-30)), 1.0e-3);
            ASSERT_NO_FATAL_FAILURE(poison_summaries());
            ASSERT_EQ(cudaGraphLaunch(context_exec, attention_stream_), cudaSuccess);
            std::vector<float> repeated(output_elements);
            ASSERT_EQ(cudaMemcpyAsync(repeated.data(), d_context_output.get(),
                output_elements * sizeof(float), cudaMemcpyDeviceToHost, attention_stream_), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(attention_stream_), cudaSuccess);
            EXPECT_TRUE(expectBitwiseEqualFP32Rows(repeated.data(), context_output.data(),
                output_elements, std::string(test_case.label) + " same-policy poisoned replay"));
            ASSERT_NO_FATAL_FAILURE(check_summary_guard());
        }

        // Every persistent phase-one slot count and compiled reducer stripe
        // count owns the same canonical scalar partition prefix for each output
        // element. Crossing the complete small-capacity slot range with every
        // reducer candidate proves that a CTA may process several strided
        // partitions without changing bytes or leaving stale summaries live.
        if (!test_case.sweep_physical_candidates)
        {
            ASSERT_EQ(cudaGraphExecDestroy(context_exec), cudaSuccess);
            ASSERT_EQ(cudaGraphDestroy(context_graph), cudaSuccess);
            if (test_case.capture_partitioned_sequence)
            {
                ASSERT_EQ(cudaGraphExecDestroy(sequence_exec), cudaSuccess);
                ASSERT_EQ(cudaGraphDestroy(sequence_graph), cudaSuccess);
            }
            continue;
        }

        const int maximum_reducer_warps =
            llaminar2::cuda::fa2_policy::
                maximumFA2ReducerDimensionWarps(test_case.head_dim);
        for (int partition_slots = 1;
             partition_slots <= context_partitions;
             ++partition_slots)
        {
            for (int reducer_warps = 1;
                 reducer_warps <= maximum_reducer_warps;
                 reducer_warps *= 2)
            {
                SCOPED_TRACE(
                    "context_partition_slots=" +
                    std::to_string(partition_slots) +
                    " reducer_dimension_warps=" +
                    std::to_string(reducer_warps));
                cudaGraph_t candidate_graph = nullptr;
                cudaGraphExec_t candidate_exec = nullptr;
                capture_transaction(
                    /*context_parallel=*/true,
                    reducer_warps,
                    partition_slots,
                    &candidate_graph,
                    &candidate_exec);
                ASSERT_FALSE(::testing::Test::HasFatalFailure());
                ASSERT_NO_FATAL_FAILURE(poison_summaries());
                ASSERT_EQ(
                    cudaGraphLaunch(candidate_exec, attention_stream_),
                    cudaSuccess);
                ASSERT_EQ(
                    cudaMemcpyAsync(
                        context_output.data(),
                        d_context_output.get(),
                        output_elements * sizeof(float),
                        cudaMemcpyDeviceToHost,
                        attention_stream_),
                    cudaSuccess);
                ASSERT_EQ(
                    cudaStreamSynchronize(attention_stream_),
                    cudaSuccess);
                ASSERT_NO_FATAL_FAILURE(check_summary_guard());
                EXPECT_TRUE(expectBitwiseEqualFP32Rows(
                    context_output.data(),
                    direct_output.data(),
                    output_elements,
                    std::string(test_case.label) +
                        " context_partition_slots=" +
                        std::to_string(partition_slots) +
                        " reducer_dimension_warps=" +
                        std::to_string(reducer_warps)));
                ASSERT_EQ(
                    cudaGraphExecDestroy(candidate_exec),
                    cudaSuccess);
                ASSERT_EQ(
                    cudaGraphDestroy(candidate_graph),
                    cudaSuccess);
            }
        }

        ASSERT_EQ(cudaGraphExecDestroy(context_exec), cudaSuccess);
        ASSERT_EQ(cudaGraphDestroy(context_graph), cudaSuccess);
        if (test_case.capture_partitioned_sequence)
        {
            ASSERT_EQ(cudaGraphExecDestroy(sequence_exec), cudaSuccess);
            ASSERT_EQ(cudaGraphDestroy(sequence_graph), cudaSuccess);
        }
    }
    for (size_t index = 0; index < tensor_entries_seen.size(); ++index)
        EXPECT_TRUE(tensor_entries_seen[index]) << "Missing executed tensor-prefill head geometry " << index;
}

TEST_F(Test__CUDAFlashAttentionParity, ComputeTensor_FP16KV_SmallM4MatchesSingleRowDecode)
{
    SKIP_IF_NO_CUDA();

    constexpr int seq_len = 4;
    constexpr int kv_len = 257;
    constexpr int n_heads = 14;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 64;
    const size_t q_cols = static_cast<size_t>(n_heads) * head_dim;
    const size_t kv_cols = static_cast<size_t>(n_kv_heads) * head_dim;
    const size_t q_size = static_cast<size_t>(seq_len) * q_cols;
    const size_t kv_size = static_cast<size_t>(kv_len) * kv_cols;
    const size_t out_size = q_size;

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);

    std::vector<uint16_t> K_fp16(kv_size);
    std::vector<uint16_t> V_fp16(kv_size);
    for (size_t i = 0; i < kv_size; ++i)
    {
        K_fp16[i] = fp32_to_fp16(K_data[i]);
        V_fp16[i] = fp32_to_fp16(V_data[i]);
    }

    auto q_m4_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), q_cols},
        DeviceId::cpu());
    auto k_tensor = std::make_unique<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(kv_len), kv_cols},
        K_fp16);
    auto v_tensor = std::make_unique<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(kv_len), kv_cols},
        V_fp16);
    auto out_m4_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), q_cols},
        DeviceId::cpu());

    std::copy(Q_data.begin(), Q_data.end(), q_m4_tensor->mutable_data());

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

    ASSERT_TRUE(q_m4_tensor->ensureOnDevice(gpu_device_, stream));
    ASSERT_TRUE(k_tensor->ensureOnDevice(gpu_device_, stream));
    ASSERT_TRUE(v_tensor->ensureOnDevice(gpu_device_, stream));
    ASSERT_TRUE(out_m4_tensor->ensureOnDevice(gpu_device_, stream));

    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> cuda_kernel(cuda_ordinal_);
    cuda_kernel.setGPUStream(stream);
    const WorkspaceRequirements grouped_requirements =
        cuda_kernel.getWorkspaceRequirements(seq_len, n_heads, head_dim);
    DeviceWorkspaceManager workspace(
        gpu_device_,
        grouped_requirements.total_bytes_with_alignment() + 4096);
    ASSERT_TRUE(workspace.allocate(grouped_requirements));
    cuda_kernel.bindWorkspace(&workspace);

    const int position_offset = kv_len - seq_len;
    ASSERT_TRUE(cuda_kernel.prepareDynamicAttnParams(kv_len, position_offset, seq_len, stream));
    ASSERT_TRUE(cuda_kernel.compute_tensor(
        q_m4_tensor.get(), k_tensor.get(), v_tensor.get(), out_m4_tensor.get(),
        1, seq_len, kv_len,
        n_heads, n_kv_heads, head_dim,
        true, -1,
        nullptr, nullptr,
        &mpi_ctx_, cuda_ordinal_,
        0, n_heads, n_kv_heads, n_heads / n_kv_heads));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::vector<float> m4_output(out_size, 0.0f);
    ASSERT_EQ(cudaMemcpyAsync(m4_output.data(), out_m4_tensor->gpu_data_ptr(),
                              out_size * sizeof(float), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    for (int row = 0; row < seq_len; ++row)
    {
        auto q_m1_tensor = std::make_unique<FP32Tensor>(
            std::vector<size_t>{size_t{1}, q_cols},
            DeviceId::cpu());
        auto out_m1_tensor = std::make_unique<FP32Tensor>(
            std::vector<size_t>{size_t{1}, q_cols},
            DeviceId::cpu());
        std::memcpy(q_m1_tensor->mutable_data(),
                    Q_data.data() + static_cast<size_t>(row) * q_cols,
                    q_cols * sizeof(float));

        ASSERT_TRUE(q_m1_tensor->ensureOnDevice(gpu_device_, stream));
        ASSERT_TRUE(out_m1_tensor->ensureOnDevice(gpu_device_, stream));

        const int row_kv_len = std::max(1, kv_len - (seq_len - 1 - row));
        ASSERT_TRUE(cuda_kernel.prepareDynamicAttnParams(
            row_kv_len, row_kv_len - 1, 1, stream));
        ASSERT_TRUE(cuda_kernel.compute_tensor(
            q_m1_tensor.get(), k_tensor.get(), v_tensor.get(), out_m1_tensor.get(),
            1, 1, row_kv_len,
            n_heads, n_kv_heads, head_dim,
            true, -1,
            nullptr, nullptr,
            &mpi_ctx_, cuda_ordinal_,
            0, n_heads, n_kv_heads, n_heads / n_kv_heads))
            << "single-row decode attention failed for row " << row;
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        std::vector<float> m1_output(q_cols, 0.0f);
        ASSERT_EQ(cudaMemcpyAsync(m1_output.data(), out_m1_tensor->gpu_data_ptr(),
                                  q_cols * sizeof(float), cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        const float *m4_row = m4_output.data() + static_cast<size_t>(row) * q_cols;
        const double cosine = cosineSimilarity(m4_row, m1_output.data(), q_cols);
        const double l2_error = relativeL2Error(m4_row, m1_output.data(), q_cols);
        const double max_error = maxAbsError(m4_row, m1_output.data(), q_cols);
        printComparisonStats("ComputeTensor FP16KV Small-M4 vs M1", cosine, l2_error, max_error, q_cols);
        EXPECT_GE(cosine, 0.999999)
            << "M=4 verifier attention row " << row
            << " diverges from single-row decode attention";
        EXPECT_LE(l2_error, 1e-5)
            << "M=4 verifier attention row " << row
            << " relative L2 differs from single-row decode attention";
    }

    cudaStreamDestroy(stream);
}

TEST_F(Test__CUDAFlashAttentionParity, GroupedVerifier_FP16KV_Qwen36M2RowsAreByteExactToSerialDecode)
{
    SKIP_IF_NO_CUDA();

    /*
     * The MTP verifier runs a two-row causal continuation after both verifier
     * K/V rows are present. Production must use the named grouped verifier
     * contract, which prepares one device parameter row per verifier row and
     * invokes the same decode kernel/reduction order as serial M=1. A generic
     * FA2 continuation is close numerically but not byte-identical, so it is
     * not a publishable grouped decode implementation.
     */
    constexpr int seq_len = 2;
    constexpr int kv_len = 599;
    constexpr int n_heads = 16;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 256;
    const size_t q_cols = static_cast<size_t>(n_heads) * head_dim;
    const size_t kv_cols = static_cast<size_t>(n_kv_heads) * head_dim;
    const size_t q_size = static_cast<size_t>(seq_len) * q_cols;
    const size_t kv_size = static_cast<size_t>(kv_len) * kv_cols;

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);

    std::vector<uint16_t> K_fp16(kv_size);
    std::vector<uint16_t> V_fp16(kv_size);
    for (size_t i = 0; i < kv_size; ++i)
    {
        K_fp16[i] = fp32_to_fp16(K_data[i]);
        V_fp16[i] = fp32_to_fp16(V_data[i]);
    }

    auto q_m2_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), q_cols},
        DeviceId::cpu());
    auto k_tensor = std::make_unique<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(kv_len), kv_cols},
        K_fp16);
    auto v_tensor = std::make_unique<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(kv_len), kv_cols},
        V_fp16);
    auto out_fa2_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), q_cols},
        DeviceId::cpu());
    std::copy(Q_data.begin(), Q_data.end(), q_m2_tensor->mutable_data());

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);

    auto &transfer = TransferEngine::instance();
    ASSERT_TRUE(transfer.uploadFull(q_m2_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(k_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(v_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(out_fa2_tensor.get(), gpu_device_, stream).success);

    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> fa2_kernel(cuda_ordinal_);
    fa2_kernel.setGPUStream(stream);
    const auto fa2_reqs =
        fa2_kernel.getWorkspaceRequirements(seq_len, n_heads, head_dim);
    DeviceWorkspaceManager fa2_workspace(gpu_device_,
                                         fa2_reqs.total_bytes_with_alignment() + 4096);
    ASSERT_TRUE(fa2_workspace.allocate(fa2_reqs));
    fa2_kernel.bindWorkspace(&fa2_workspace);

    ASSERT_TRUE(fa2_kernel.compute_verifier_rows_decode_equivalent(
        q_m2_tensor.get(), k_tensor.get(), v_tensor.get(), out_fa2_tensor.get(),
        seq_len, kv_len,
        n_heads, n_kv_heads, head_dim,
        true, -1,
        &mpi_ctx_, cuda_ordinal_,
        0, n_heads / n_kv_heads));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::vector<float> fa2_output(q_size, 0.0f);
    ASSERT_EQ(cudaMemcpyAsync(fa2_output.data(), out_fa2_tensor->gpu_data_ptr(),
                              q_size * sizeof(float), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> serial_kernel(cuda_ordinal_);
    serial_kernel.setGPUStream(stream);
    const auto serial_reqs = serial_kernel.getWorkspaceRequirements(1, n_heads, head_dim);
    DeviceWorkspaceManager serial_workspace(gpu_device_,
                                            serial_reqs.total_bytes_with_alignment() + 4096);
    ASSERT_TRUE(serial_workspace.allocate(serial_reqs));
    serial_kernel.bindWorkspace(&serial_workspace);

    for (int row = 0; row < seq_len; ++row)
    {
        auto q_m1_tensor = std::make_unique<FP32Tensor>(
            std::vector<size_t>{size_t{1}, q_cols},
            DeviceId::cpu());
        auto out_m1_tensor = std::make_unique<FP32Tensor>(
            std::vector<size_t>{size_t{1}, q_cols},
            DeviceId::cpu());
        std::memcpy(q_m1_tensor->mutable_data(),
                    Q_data.data() + static_cast<size_t>(row) * q_cols,
                    q_cols * sizeof(float));
        ASSERT_TRUE(transfer.uploadFull(q_m1_tensor.get(), gpu_device_, stream).success);
        ASSERT_TRUE(transfer.uploadFull(out_m1_tensor.get(), gpu_device_, stream).success);

        const int row_kv_len = std::max(1, kv_len - (seq_len - 1 - row));
        ASSERT_TRUE(serial_kernel.prepareDynamicAttnParams(row_kv_len, row_kv_len - 1, 1, stream));
        ASSERT_TRUE(serial_kernel.compute_tensor(
            q_m1_tensor.get(), k_tensor.get(), v_tensor.get(), out_m1_tensor.get(),
            1, 1, row_kv_len,
            n_heads, n_kv_heads, head_dim,
            true, -1,
            nullptr, nullptr,
            &mpi_ctx_, cuda_ordinal_,
            0, n_heads, n_kv_heads, n_heads / n_kv_heads))
            << "serial decode attention failed for verifier row " << row;
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        std::vector<float> serial_output(q_cols, 0.0f);
        ASSERT_EQ(cudaMemcpyAsync(serial_output.data(), out_m1_tensor->gpu_data_ptr(),
                                  q_cols * sizeof(float), cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        const float *fa2_row = fa2_output.data() + static_cast<size_t>(row) * q_cols;
        const double cosine = cosineSimilarity(fa2_row, serial_output.data(), q_cols);
        const double l2_error = relativeL2Error(fa2_row, serial_output.data(), q_cols);
        const double max_error = maxAbsError(fa2_row, serial_output.data(), q_cols);
        printComparisonStats("Grouped verifier FP16KV Qwen3.6 M2 vs M1",
                             cosine, l2_error, max_error, q_cols);
        EXPECT_EQ(
            std::memcmp(fa2_row, serial_output.data(), q_cols * sizeof(float)),
            0)
            << "grouped verifier attention row " << row
            << " must be byte-identical to serial decode";
    }

    cudaStreamDestroy(stream);
}

TEST_F(Test__CUDAFlashAttentionParity, ComputeTensor_FP16KV_Qwen36M2DeviceDerivedRowsMatchSerialDecode)
{
    SKIP_IF_NO_CUDA();

    /*
     * Qwen3.6 MTP verifier publication runs a tiny continuation against a
     * long live KV cache.  The production graph derives one attention param
     * row per verifier row from the device-side post-append cache count, then
     * each row must match the exact serial decode result at its row-local KV
     * length.  This catches bugs hidden by smaller head_dim=64 smoke tests.
     */
    constexpr int seq_len = 2;
    constexpr int kv_len = 599;
    constexpr int n_heads = 16;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 256;
    const size_t q_cols = static_cast<size_t>(n_heads) * head_dim;
    const size_t kv_cols = static_cast<size_t>(n_kv_heads) * head_dim;
    const size_t q_size = static_cast<size_t>(seq_len) * q_cols;
    const size_t kv_size = static_cast<size_t>(kv_len) * kv_cols;

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);

    std::vector<uint16_t> K_fp16(kv_size);
    std::vector<uint16_t> V_fp16(kv_size);
    for (size_t i = 0; i < kv_size; ++i)
    {
        K_fp16[i] = fp32_to_fp16(K_data[i]);
        V_fp16[i] = fp32_to_fp16(V_data[i]);
    }

    auto q_m2_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), q_cols},
        DeviceId::cpu());
    auto k_tensor = std::make_unique<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(kv_len), kv_cols},
        K_fp16);
    auto v_tensor = std::make_unique<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(kv_len), kv_cols},
        V_fp16);
    auto out_m2_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), q_cols},
        DeviceId::cpu());
    std::copy(Q_data.begin(), Q_data.end(), q_m2_tensor->mutable_data());

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);

    auto &transfer = TransferEngine::instance();
    ASSERT_TRUE(transfer.uploadFull(q_m2_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(k_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(v_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(out_m2_tensor.get(), gpu_device_, stream).success);

    int *d_cached_tokens = nullptr;
    ASSERT_EQ(cudaMalloc(&d_cached_tokens, sizeof(int)), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(d_cached_tokens, &kv_len, sizeof(int),
                              cudaMemcpyHostToDevice, stream),
              cudaSuccess);

    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> cuda_kernel(cuda_ordinal_);
    cuda_kernel.setGPUStream(stream);
    DeviceWorkspaceManager workspace(gpu_device_,
                                     cuda_kernel.getWorkspaceRequirements(seq_len, n_heads, head_dim)
                                             .total_bytes_with_alignment() +
                                         4096);
    ASSERT_TRUE(workspace.allocate(cuda_kernel.getWorkspaceRequirements(seq_len, n_heads, head_dim)));
    cuda_kernel.bindWorkspace(&workspace);

    ASSERT_TRUE(cuda_kernel.prepareDynamicAttnParamsFromDeviceSequenceState(
        d_cached_tokens, seq_len, seq_len, stream, kv_len));
    ASSERT_TRUE(cuda_kernel.compute_tensor(
        q_m2_tensor.get(), k_tensor.get(), v_tensor.get(), out_m2_tensor.get(),
        1, seq_len, kv_len,
        n_heads, n_kv_heads, head_dim,
        true, -1,
        nullptr, nullptr,
        &mpi_ctx_, cuda_ordinal_,
        0, n_heads, n_kv_heads, n_heads / n_kv_heads));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::vector<float> m2_output(q_size, 0.0f);
    ASSERT_EQ(cudaMemcpyAsync(m2_output.data(), out_m2_tensor->gpu_data_ptr(),
                              q_size * sizeof(float), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    for (int row = 0; row < seq_len; ++row)
    {
        auto q_m1_tensor = std::make_unique<FP32Tensor>(
            std::vector<size_t>{size_t{1}, q_cols},
            DeviceId::cpu());
        auto out_m1_tensor = std::make_unique<FP32Tensor>(
            std::vector<size_t>{size_t{1}, q_cols},
            DeviceId::cpu());
        std::memcpy(q_m1_tensor->mutable_data(),
                    Q_data.data() + static_cast<size_t>(row) * q_cols,
                    q_cols * sizeof(float));

        ASSERT_TRUE(transfer.uploadFull(q_m1_tensor.get(), gpu_device_, stream).success);
        ASSERT_TRUE(transfer.uploadFull(out_m1_tensor.get(), gpu_device_, stream).success);

        const int row_kv_len = std::max(1, kv_len - (seq_len - 1 - row));
        ASSERT_TRUE(cuda_kernel.prepareDynamicAttnParams(
            row_kv_len, row_kv_len - 1, 1, stream));
        ASSERT_TRUE(cuda_kernel.compute_tensor(
            q_m1_tensor.get(), k_tensor.get(), v_tensor.get(), out_m1_tensor.get(),
            1, 1, row_kv_len,
            n_heads, n_kv_heads, head_dim,
            true, -1,
            nullptr, nullptr,
            &mpi_ctx_, cuda_ordinal_,
            0, n_heads, n_kv_heads, n_heads / n_kv_heads))
            << "single-row decode attention failed for row " << row;
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        std::vector<float> m1_output(q_cols, 0.0f);
        ASSERT_EQ(cudaMemcpyAsync(m1_output.data(), out_m1_tensor->gpu_data_ptr(),
                                  q_cols * sizeof(float), cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        const float *m2_row = m2_output.data() + static_cast<size_t>(row) * q_cols;
        const double cosine = cosineSimilarity(m2_row, m1_output.data(), q_cols);
        const double l2_error = relativeL2Error(m2_row, m1_output.data(), q_cols);
        const double max_error = maxAbsError(m2_row, m1_output.data(), q_cols);
        printComparisonStats("ComputeTensor FP16KV Qwen3.6 M2 device-derived vs M1",
                             cosine, l2_error, max_error, q_cols);
        EXPECT_GE(cosine, 0.999999)
            << "Qwen3.6 M=2 verifier attention row " << row
            << " diverges from serial decode attention";
        EXPECT_LE(l2_error, 1e-5)
            << "Qwen3.6 M=2 verifier attention row " << row
            << " relative L2 differs from serial decode attention";
    }

    cudaFree(d_cached_tokens);
    cudaStreamDestroy(stream);
}

TEST_F(Test__CUDAFlashAttentionParity, AttentionStage_FP16Cache_Qwen36M2RoPEOnReadRowsMatchSerialDecode)
{
    SKIP_IF_NO_CUDA();

    /*
     * The Qwen3.6 MTP verifier uses AttentionComputeStage, not the bare
     * kernel.  This test keeps the production handoff in the loop: K/V are
     * appended to the ring cache, the stage reads the cache through the
     * RoPE-on-read FP16 shadow, and dynamic params are derived from the cache's
     * device-resident token count.  Each verifier row must still equal serial
     * one-row decode over the same cache view.
     */
    constexpr int seq_len = 2;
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

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);

    std::vector<uint16_t> K_fp16(kv_size);
    std::vector<uint16_t> V_fp16(kv_size);
    for (size_t i = 0; i < kv_size; ++i)
    {
        K_fp16[i] = fp32_to_fp16(K_data[i]);
        V_fp16[i] = fp32_to_fp16(V_data[i]);
    }

    const DeviceId device = gpu_device_;
    auto q_m2_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), q_cols},
        DeviceId::cpu());
    auto k_tensor = std::make_unique<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(kv_len), kv_cols},
        K_fp16);
    auto v_tensor = std::make_unique<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(kv_len), kv_cols},
        V_fp16);
    auto out_m2_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), q_cols},
        DeviceId::cpu());
    std::copy(Q_data.begin(), Q_data.end(), q_m2_tensor->mutable_data());

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);

    auto &transfer = TransferEngine::instance();
    ASSERT_TRUE(transfer.uploadFull(q_m2_tensor.get(), device, stream).success);
    ASSERT_TRUE(transfer.uploadFull(k_tensor.get(), device, stream).success);
    ASSERT_TRUE(transfer.uploadFull(v_tensor.get(), device, stream).success);
    ASSERT_TRUE(transfer.uploadFull(out_m2_tensor.get(), device, stream).success);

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
    auto kv_workspace =
        bindKVCacheWorkspace(*kv_cache, kv_len, /*batch_size=*/1, head_dim);
    ASSERT_NE(kv_workspace, nullptr);
    ASSERT_TRUE(kv_cache->appendWithStream(0, 0, k_tensor.get(), v_tensor.get(), kv_len, stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(kv_cache->get_cached_tokens(0, 0), kv_len);
    ASSERT_NE(kv_cache->deviceCachedTokenCountPtr(0, 0), nullptr);

    AttentionComputeStage::Params params;
    params.device_id = device;
    params.Q = q_m2_tensor.get();
    params.K = k_tensor.get();
    params.V = v_tensor.get();
    params.output = out_m2_tensor.get();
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
    params.mpi_ctx = &mpi_ctx_;

    AttentionComputeStage stage(params);
    stage.setGPUStream(stream);
    const WorkspaceRequirements stage_reqs =
        stage.getWorkspaceRequirements(/*m=*/seq_len, /*n=*/n_heads, /*k=*/head_dim);
    DeviceWorkspaceManager stage_workspace(
        device, stage_reqs.total_bytes_with_alignment() + 4096);
    ASSERT_TRUE(stage_workspace.allocate(stage_reqs));
    stage.bindWorkspace(&stage_workspace);

    /*
     * Dynamic graph metadata is prepared from the pre-append position.  This
     * fixture preloads the complete verifier span instead of running a sibling
     * append stage, so the equivalent pre-append count is `kv_len - seq_len`.
     * Without this update the stage legitimately executes a two-token prompt
     * at position zero, which is not the grouped continuation being compared.
     */
    stage.updateDynamicParams(kv_len - seq_len, seq_len);

    ASSERT_TRUE(stage.execute(nullptr));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::vector<float> m2_output(q_size, 0.0f);
    ASSERT_EQ(cudaMemcpyAsync(m2_output.data(), out_m2_tensor->gpu_data_ptr(),
                              q_size * sizeof(float), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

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
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(cache_kv_len, kv_len);
    ASSERT_NE(cache_k, nullptr);
    ASSERT_NE(cache_v, nullptr);

    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> serial_kernel(cuda_ordinal_);
    serial_kernel.setGPUStream(stream);
    DeviceWorkspaceManager serial_workspace(
        device, serial_kernel.getWorkspaceRequirements(1, n_heads, head_dim)
                    .total_bytes_with_alignment() +
                    4096);
    ASSERT_TRUE(serial_workspace.allocate(serial_kernel.getWorkspaceRequirements(1, n_heads, head_dim)));
    serial_kernel.bindWorkspace(&serial_workspace);

    for (int row = 0; row < seq_len; ++row)
    {
        auto q_m1_tensor = std::make_unique<FP32Tensor>(
            std::vector<size_t>{size_t{1}, q_cols},
            DeviceId::cpu());
        auto out_m1_tensor = std::make_unique<FP32Tensor>(
            std::vector<size_t>{size_t{1}, q_cols},
            DeviceId::cpu());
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
            true, -1,
            nullptr, nullptr,
            &mpi_ctx_, cuda_ordinal_,
            0, n_heads, n_kv_heads, n_heads / n_kv_heads));
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        std::vector<float> m1_output(q_cols, 0.0f);
        ASSERT_EQ(cudaMemcpyAsync(m1_output.data(), out_m1_tensor->gpu_data_ptr(),
                                  q_cols * sizeof(float), cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        const float *m2_row = m2_output.data() + static_cast<size_t>(row) * q_cols;
        const double cosine = cosineSimilarity(m2_row, m1_output.data(), q_cols);
        const double l2_error = relativeL2Error(m2_row, m1_output.data(), q_cols);
        const double max_error = maxAbsError(m2_row, m1_output.data(), q_cols);
        printComparisonStats("AttentionStage FP16 cache Qwen3.6 M2 RoPE-on-read vs M1",
                             cosine, l2_error, max_error, q_cols);
        EXPECT_GE(cosine, 0.999999)
            << "stage row " << row << " must match serial decode";
        EXPECT_LE(l2_error, 1e-5)
            << "stage row " << row << " relative L2 differs from serial decode";
    }

    cudaStreamDestroy(stream);
}

/**
 * @brief Deterministic grouped capture stays parallel for every supported row count.
 *
 * All cache encodings enter the real append/RoPE-on-read attention stage. The
 * helper inspects the captured split grid and compares each FP32 output row
 * byte-for-byte with ordinary serial decode; no timing threshold is involved.
 */
TEST_F(Test__CUDAFlashAttentionParity,
       CapturedAppendThenAttention_Deterministic_Qwen36LocalTPAllFormatsRoPEOnReadRowsMatchSerialDecode)
{
    SKIP_IF_NO_CUDA();
    ScopedDeterministicKernelPolicy deterministic;
    for (const auto format : {ActivationPrecision::FP32, ActivationPrecision::FP16,
                              ActivationPrecision::BF16, ActivationPrecision::Q8_1,
                              ActivationPrecision::TQ4, ActivationPrecision::TQ8})
        for (const int width : {64, 128, 256})
            for (int rows = 1; rows <= attention::kMaxGroupedVerifierAttentionRows; ++rows)
            {
                SCOPED_TRACE("format=" + std::to_string(static_cast<int>(format)) +
                             " width=" + std::to_string(width) + " rows=" + std::to_string(rows));
                runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
                    rows, 599 - rows, 8, 1, width,
                    "Deterministic parallel decode vs serial", format, 8, 16);
                if (::testing::Test::HasFailure())
                    return;
            }
}

TEST_F(Test__CUDAFlashAttentionParity, CapturedAppendThenAttention_FP16Cache_Qwen36M2RoPEOnReadRowsMatchSerialDecode)
{
    SKIP_IF_NO_CUDA();
    // The unsharded geometry uses the same production capture preparation and
    // strict byte oracle as TP shards; it must not maintain a second lifecycle.
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        2, 597, 16, 2, 256, "unsharded captured append/attention");
}

TEST_F(Test__CUDAFlashAttentionParity, CapturedAppendThenAttention_FP16Cache_Qwen36LocalTPM2RoPEOnReadRowsMatchSerialDecode)
{
    SKIP_IF_NO_CUDA();

    /*
     * LocalTP shards Qwen3.6 attention to 8 local query heads and one local KV
     * head per GPU.  The MoE grouped verifier proof compares these compact
     * all-position rows against serial decode, so keep the same captured
     * append+attention boundary under a small synthetic test.
     */
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        /*seq_len=*/2,
        /*history_len=*/597,
        /*n_heads=*/8,
        /*n_kv_heads=*/1,
        /*head_dim=*/256,
        "Captured append+attention FP16 cache Qwen3.6 LocalTP M2 RoPE-on-read vs M1");
}

TEST_F(Test__CUDAFlashAttentionParity, CapturedAppendThenAttention_FP16Cache_Qwen36LocalTPM3RoPEOnReadRowsMatchSerialDecode)
{
    SKIP_IF_NO_CUDA();

    /*
     * M3 is the first verifier depth where two speculative rows precede the
     * bonus row.  LocalTP must still evaluate each row with the exact serial
     * KV length and GQA mapping, otherwise accepted-state publication can
     * diverge even though the M2 smoke test remains green.
     */
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        /*seq_len=*/3,
        /*history_len=*/596,
        /*n_heads=*/8,
        /*n_kv_heads=*/1,
        /*head_dim=*/256,
        "Captured append+attention FP16 cache Qwen3.6 LocalTP M3 RoPE-on-read vs M1");
}

TEST_F(Test__CUDAFlashAttentionParity, CapturedAppendThenAttention_FP16Cache_Qwen36LocalTPM4RoPEOnReadRowsMatchSerialDecode)
{
    SKIP_IF_NO_CUDA();

    /*
     * M4 covers the maximum grouped verifier row count currently used by the
     * focused MTP sweeps.  Keeping the history+rows total fixed at 599 mirrors
     * the long-context attention regime that exposed drift in the full model.
     */
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        /*seq_len=*/4,
        /*history_len=*/595,
        /*n_heads=*/8,
        /*n_kv_heads=*/1,
        /*head_dim=*/256,
        "Captured append+attention FP16 cache Qwen3.6 LocalTP M4 RoPE-on-read vs M1");
}

/**
 * @test Repeated original cache births publish metadata before independent-stream append/capture.
 * @note Replays the exact failed FP16/head8/M9 shape through 20 original births;
 * the existing all-native-format matrix retains the remaining format proof.
 */
TEST_F(Test__CUDAFlashAttentionParity, ColdSequenceMetadataInitializationIndependentStreamReplay)
{
    for(int replay=0;replay<20;++replay){
        constexpr auto format=ActivationPrecision::FP16;
        SCOPED_TRACE("cold metadata lifetime="+std::to_string(replay)+" precision="+std::to_string(static_cast<int>(format)));
        runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
            9,30,8,1,256,"Cold metadata independent stream",format,8,16);
        if(::testing::Test::HasFatalFailure())return;
    }
}


/**
 * @brief Prove every supported CUDA grouped-attention depth against serial decode.
 *
 * Prefix-cache suffix prefills are not constrained to the historically common
 * MTP depths M=2..4. Any suffix with at most sixteen rows enters the same
 * production grouped verifier kernel, including the seven-row suffix that
 * exposed a stale launcher guard in the CUDA2 LLEP lifecycle test. Exercise
 * every legal row count so the public M=2..16 policy, captured graph geometry,
 * device parameter array, partial workspace, and kernel launcher cannot drift
 * apart again.
 *
 * FP32, FP16, BF16, Q8_1, TQ8-K/TQ4-V, and TQ8-K/TQ8-V cache storage are all
 * covered. Every source format deliberately enters the production converted
 * FP16 RoPE-on-read view consumed by CUDA grouped decode, while the
 * second-shard cases prove that a non-zero global query-head offset preserves
 * GQA ownership. Every grouped FP32 output row must match the corresponding
 * M=1 CUDA decode row byte-for-byte.
 */

TEST_F(
    Test__CUDAFlashAttentionParity,
    CapturedAppendThenAttention_AllNativeKVFormats_Qwen36LocalTPM2To16RoPEOnReadRowsMatchSerialDecode)
{
    SKIP_IF_NO_CUDA();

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
                    verifier_rows,
                    kFinalKVLength - verifier_rows,
                    kLocalHeads,
                    kLocalKVHeads,
                    kHeadDim,
                    "Captured CUDA all-M grouped verifier attention vs M1",
                    cache_precision,
                    head_start,
                    kGlobalGQARep);
            }
        }
    }
}

/**
 * @brief Prove CUDA's captured grouped verifier across sequence-mode boundaries.
 *
 * The short-context matrix above supplies exhaustive M-totality. This matrix
 * composes cache format, LocalTP ownership, representative verifier depths,
 * and each long-sequence threshold neighbor. A cell captures append plus
 * attention once; the kernel reads live device sequence state and may select a
 * different internal split count without changing graph topology or involving
 * the host. Every grouped row must equal an independent CUDA M=1 decode
 * byte-for-byte.
 */
TEST_F(
    Test__CUDAFlashAttentionParity,
    CapturedAppendThenAttention_AllNativeKVFormats_Qwen36LocalTPSequenceParallelBoundariesMatchSerialByteExact)
{
    SKIP_IF_NO_CUDA();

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
                        verifier_rows,
                        final_kv_len - verifier_rows,
                        kLocalHeads,
                        kLocalKVHeads,
                        kHeadDim,
                        "Captured CUDA sequence-parallel boundary vs M1",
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

TEST_F(Test__CUDAFlashAttentionParity, CapturedAppendThenAttention_Q81Cache_Qwen36LocalTPM2RoPEOnReadRowsMatchSerialDecode)
{
    SKIP_IF_NO_CUDA();

    /*
     * Regression for production LocalTP verifier graphs whose cache storage is
     * Q8_1 but whose RoPE-on-read attention view is FP16.  CUDA must prepare one
     * device-derived AttentionDeviceParams row per verifier row; otherwise row 0
     * can be evaluated with multi-row prefill semantics and observe row 1.
     */
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        /*seq_len=*/2,
        /*history_len=*/597,
        /*n_heads=*/8,
        /*n_kv_heads=*/1,
        /*head_dim=*/256,
        "Captured append+attention Q8_1 cache Qwen3.6 LocalTP M2 RoPE-on-read vs M1",
        ActivationPrecision::Q8_1);
}

TEST_F(Test__CUDAFlashAttentionParity, CapturedAppendThenAttention_Q81Cache_Qwen36LocalTPM3RoPEOnReadRowsMatchSerialDecode)
{
    SKIP_IF_NO_CUDA();

    /*
     * Production CUDA MTP generally consumes Q8_1 KV storage through a converted
     * FP16 RoPE-on-read shadow.  This M3 case proves the converted-cache path is
     * still byte-equivalent row-by-row once more than one draft token is present.
     */
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        /*seq_len=*/3,
        /*history_len=*/596,
        /*n_heads=*/8,
        /*n_kv_heads=*/1,
        /*head_dim=*/256,
        "Captured append+attention Q8_1 cache Qwen3.6 LocalTP M3 RoPE-on-read vs M1",
        ActivationPrecision::Q8_1);
}

TEST_F(Test__CUDAFlashAttentionParity, CapturedAppendThenAttention_Q81Cache_Qwen36LocalTPM4RoPEOnReadRowsMatchSerialDecode)
{
    SKIP_IF_NO_CUDA();

    /*
     * Q8_1 M4 combines the widest current verifier group with cache conversion.
     * It is intentionally byte-exact because approximate agreement is not a
     * sufficient proof for publishable grouped decode state.
     */
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        /*seq_len=*/4,
        /*history_len=*/595,
        /*n_heads=*/8,
        /*n_kv_heads=*/1,
        /*head_dim=*/256,
        "Captured append+attention Q8_1 cache Qwen3.6 LocalTP M4 RoPE-on-read vs M1",
        ActivationPrecision::Q8_1);
}

TEST_F(Test__CUDAFlashAttentionParity, CapturedAppendThenAttention_FP16Cache_Qwen36LocalTPSecondShardM2RoPEOnReadRowsMatchSerialDecode)
{
    SKIP_IF_NO_CUDA();

    /*
     * The second LocalTP participant uses the same local tensor shapes as the
     * first participant but with a non-zero global Q-head offset.  Replicated
     * KV-head GQA must therefore use the global GQA ratio, not the local one,
     * or the grouped verifier can map local heads to the wrong KV head.
     */
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        /*seq_len=*/2,
        /*history_len=*/597,
        /*n_heads=*/8,
        /*n_kv_heads=*/1,
        /*head_dim=*/256,
        "Captured append+attention FP16 cache Qwen3.6 LocalTP shard1 M2 RoPE-on-read vs M1",
        ActivationPrecision::FP16,
        /*head_start=*/8,
        /*gqa_n_rep=*/16);
}

TEST_F(Test__CUDAFlashAttentionParity, CapturedAppendThenAttention_FP16Cache_Qwen36LocalTPSecondShardM3RoPEOnReadRowsMatchSerialDecode)
{
    SKIP_IF_NO_CUDA();

    /*
     * The non-zero head offset is where local-vs-global GQA mistakes usually
     * hide.  Exercise M3 so the second TP shard proves every grouped row uses
     * the same KV head that serial decode would select.
     */
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        /*seq_len=*/3,
        /*history_len=*/596,
        /*n_heads=*/8,
        /*n_kv_heads=*/1,
        /*head_dim=*/256,
        "Captured append+attention FP16 cache Qwen3.6 LocalTP shard1 M3 RoPE-on-read vs M1",
        ActivationPrecision::FP16,
        /*head_start=*/8,
        /*gqa_n_rep=*/16);
}

TEST_F(Test__CUDAFlashAttentionParity, CapturedAppendThenAttention_FP16Cache_Qwen36LocalTPSecondShardM4RoPEOnReadRowsMatchSerialDecode)
{
    SKIP_IF_NO_CUDA();

    /*
     * Same second-shard proof at M4, matching the maximum verifier group used
     * by the current long-context MTP integration cells.
     */
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        /*seq_len=*/4,
        /*history_len=*/595,
        /*n_heads=*/8,
        /*n_kv_heads=*/1,
        /*head_dim=*/256,
        "Captured append+attention FP16 cache Qwen3.6 LocalTP shard1 M4 RoPE-on-read vs M1",
        ActivationPrecision::FP16,
        /*head_start=*/8,
        /*gqa_n_rep=*/16);
}

TEST_F(Test__CUDAFlashAttentionParity, CapturedAppendThenAttention_Q81Cache_Qwen36LocalTPSecondShardM2RoPEOnReadRowsMatchSerialDecode)
{
    SKIP_IF_NO_CUDA();

    /*
     * Same second-shard LocalTP proof, but through the production Q8_1 cache
     * storage path.  The cache read materializes a converted FP16 RoPE view
     * inside graph capture and the grouped attention rows must still match
     * serial decode row-for-row.
     */
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        /*seq_len=*/2,
        /*history_len=*/597,
        /*n_heads=*/8,
        /*n_kv_heads=*/1,
        /*head_dim=*/256,
        "Captured append+attention Q8_1 cache Qwen3.6 LocalTP shard1 M2 RoPE-on-read vs M1",
        ActivationPrecision::Q8_1,
        /*head_start=*/8,
        /*gqa_n_rep=*/16);
}

TEST_F(Test__CUDAFlashAttentionParity, CapturedAppendThenAttention_Q81Cache_Qwen36LocalTPSecondShardM3RoPEOnReadRowsMatchSerialDecode)
{
    SKIP_IF_NO_CUDA();

    /*
     * Q8_1 second-shard M3 keeps the converted-cache and global-GQA dimensions
     * under the same strict decode-equivalence gate as the first shard.
     */
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        /*seq_len=*/3,
        /*history_len=*/596,
        /*n_heads=*/8,
        /*n_kv_heads=*/1,
        /*head_dim=*/256,
        "Captured append+attention Q8_1 cache Qwen3.6 LocalTP shard1 M3 RoPE-on-read vs M1",
        ActivationPrecision::Q8_1,
        /*head_start=*/8,
        /*gqa_n_rep=*/16);
}

TEST_F(Test__CUDAFlashAttentionParity, CapturedAppendThenAttention_Q81Cache_Qwen36LocalTPSecondShardM4RoPEOnReadRowsMatchSerialDecode)
{
    SKIP_IF_NO_CUDA();

    /*
     * Q8_1 second-shard M4 is the highest-risk attention verifier shape in the
     * focused LocalTP matrix: global head offsets, converted KV, and four
     * publishable verifier rows all meet in one captured graph.
     */
    runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
        /*seq_len=*/4,
        /*history_len=*/595,
        /*n_heads=*/8,
        /*n_kv_heads=*/1,
        /*head_dim=*/256,
        "Captured append+attention Q8_1 cache Qwen3.6 LocalTP shard1 M4 RoPE-on-read vs M1",
        ActivationPrecision::Q8_1,
        /*head_start=*/8,
        /*gqa_n_rep=*/16);
}

// ============================================================================
// Flash Attention 2 (Prefill) Parity Tests
// ============================================================================

TEST_F(Test__CUDAFlashAttentionParity, FlashAttn2_FP32_Small)
{
    SKIP_IF_NO_CUDA();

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
    std::vector<float> cuda_output(out_size, 0.0f);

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

    // CUDA kernel
    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> cuda_kernel(cuda_ordinal_);
    auto attention_workspace =
        bindAttentionWorkspace(cuda_kernel, n_heads, head_dim);
    ASSERT_NE(attention_workspace, nullptr);

    // Allocate device memory
    float *d_Q, *d_K, *d_V, *d_output;
    cudaMalloc(&d_Q, q_size * sizeof(float));
    cudaMalloc(&d_K, kv_size * sizeof(float));
    cudaMalloc(&d_V, kv_size * sizeof(float));
    cudaMalloc(&d_output, out_size * sizeof(float));

    // Copy inputs to device
    ASSERT_TRUE(uploadAttentionInputs(
        d_Q, Q_data.data(), q_size,
        d_K, K_data.data(), kv_size,
        d_V, V_data.data(), kv_size));
    ASSERT_EQ(cudaMemsetAsync(
                  d_output, 0, out_size * sizeof(float), bound_attention_stream_),
              cudaSuccess);

    // Execute CUDA kernel
    bool cuda_success = cuda_kernel.compute(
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
    ASSERT_EQ(cudaStreamSynchronize(bound_attention_stream_), cudaSuccess);

    ASSERT_TRUE(cuda_success) << "CUDA attention failed";

    // Copy output back
    cudaMemcpy(cuda_output.data(), d_output, out_size * sizeof(float), cudaMemcpyDeviceToHost);

    // Cleanup
    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_output);

    // Validate
    ASSERT_FALSE(hasNaNOrInf(cuda_output.data(), out_size)) << "CUDA output contains NaN/Inf";
    ASSERT_FALSE(hasNaNOrInf(cpu_output.data(), out_size)) << "CPU output contains NaN/Inf";

    double cosine = cosineSimilarity(cuda_output.data(), cpu_output.data(), out_size);
    double l2_error = relativeL2Error(cuda_output.data(), cpu_output.data(), out_size);
    double max_error = maxAbsError(cuda_output.data(), cpu_output.data(), out_size);

    printComparisonStats("FlashAttn2 FP32 Small", cosine, l2_error, max_error, out_size);

    // Attention has some numerical sensitivity, so we use looser thresholds
    EXPECT_GE(cosine, 0.99) << "Cosine similarity too low";
    EXPECT_LE(l2_error, 0.05) << "L2 error too high";
}

/**
 * @brief Proves Qwen2 prefill consumes Q8_1 K/V like their dequantized FP32 rows.
 *
 * Decode has a dedicated fused Q8_1 kernel, while prefill materializes the
 * compressed rows into persistent FP32 attention workspace before FA2.  This
 * covers the production Qwen2 GQA geometry and the device-owned attention
 * parameter path so decode-only coverage cannot hide a broken prefill edge.
 */
TEST_F(Test__CUDAFlashAttentionParity, FlashAttn2_Q81KV_Qwen2PrefillParity)
{
    SKIP_IF_NO_CUDA();

    constexpr int seq_len = 9;
    constexpr int n_heads = 14;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 64;
    constexpr int kv_stride = 512;
    const size_t q_size =
        static_cast<size_t>(seq_len) * n_heads * head_dim;
    const size_t kv_size =
        static_cast<size_t>(seq_len) * n_kv_heads * head_dim;
    const size_t out_size = q_size;

    const auto q_data = randomFP32(q_size);
    const auto k_data = randomFP32(kv_size);
    const auto v_data = randomFP32(kv_size);
    auto k_q81 = Q8_1Tensor::quantize_from_fp32(
        k_data.data(),
        {static_cast<size_t>(seq_len),
         static_cast<size_t>(n_kv_heads * head_dim)});
    auto v_q81 = Q8_1Tensor::quantize_from_fp32(
        v_data.data(),
        {static_cast<size_t>(seq_len),
         static_cast<size_t>(n_kv_heads * head_dim)});
    ASSERT_NE(k_q81, nullptr);
    ASSERT_NE(v_q81, nullptr);

    std::vector<float> cpu_output(out_size, 0.0f);
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    ASSERT_TRUE(cpu_kernel.compute(
        q_data.data(),
        k_q81->fp32_data(),
        v_q81->fp32_data(),
        cpu_output.data(),
        seq_len,
        n_heads,
        n_kv_heads,
        head_dim,
        /*causal=*/true,
        /*window_size=*/-1,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        /*use_bf16=*/false,
        &mpi_ctx_,
        /*device_idx=*/-1));

    FP32Tensor q_tensor({
        static_cast<size_t>(seq_len),
        static_cast<size_t>(n_heads * head_dim)});
    FP32Tensor output_tensor({
        static_cast<size_t>(seq_len),
        static_cast<size_t>(n_heads * head_dim)});
    std::copy(q_data.begin(), q_data.end(), q_tensor.mutable_data());
    std::fill(
        output_tensor.mutable_data(),
        output_tensor.mutable_data() + out_size,
        0.0f);

    cudaStream_t stream = nullptr;
    ASSERT_EQ(
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
        cudaSuccess);
    ASSERT_TRUE(q_tensor.ensureOnDevice(gpu_device_, stream));
    ASSERT_TRUE(k_q81->ensureOnDevice(gpu_device_, stream));
    ASSERT_TRUE(v_q81->ensureOnDevice(gpu_device_, stream));
    ASSERT_TRUE(output_tensor.ensureOnDevice(gpu_device_, stream));

    int *device_cached_tokens = nullptr;
    ASSERT_EQ(cudaMalloc(&device_cached_tokens, sizeof(int)), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpyAsync(
            device_cached_tokens,
            &seq_len,
            sizeof(seq_len),
            cudaMemcpyHostToDevice,
            stream),
        cudaSuccess);

    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32>
        cuda_kernel(cuda_ordinal_);
    auto workspace =
        bindAttentionWorkspace(cuda_kernel, n_heads, head_dim, stream);
    ASSERT_NE(workspace, nullptr);
    ASSERT_TRUE(cuda_kernel.prepareDynamicAttnParamsFromDeviceSequenceState(
        device_cached_tokens,
        seq_len,
        /*query_rows=*/1,
        stream,
        kv_stride));
    ASSERT_TRUE(cuda_kernel.compute_tensor(
        &q_tensor,
        k_q81.get(),
        v_q81.get(),
        &output_tensor,
        /*batch_size=*/1,
        seq_len,
        seq_len,
        n_heads,
        n_kv_heads,
        head_dim,
        /*causal=*/true,
        /*window_size=*/-1,
        nullptr,
        nullptr,
        &mpi_ctx_,
        cuda_ordinal_));
    TransferEngine::publishCurrentDeviceWrite(&output_tensor, stream);
    const float *cuda_output = output_tensor.data();
    ASSERT_NE(cuda_output, nullptr);

    const double cosine =
        cosineSimilarity(cuda_output, cpu_output.data(), out_size);
    const double l2_error =
        relativeL2Error(cuda_output, cpu_output.data(), out_size);
    printComparisonStats(
        "FlashAttn2 Q8_1 KV Qwen2 prefill vs CPU dequant",
        cosine,
        l2_error,
        maxAbsError(cuda_output, cpu_output.data(), out_size),
        out_size);
    EXPECT_GE(cosine, 0.999);
    EXPECT_LE(l2_error, 0.02);

    EXPECT_EQ(cudaFree(device_cached_tokens), cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST_F(Test__CUDAFlashAttentionParity, FlashAttn2_FP32_Medium)
{
    SKIP_IF_NO_CUDA();

    // Medium test case (typical prefill scenario)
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
    std::vector<float> cuda_output(out_size, 0.0f);

    // CPU reference
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    bool cpu_success = cpu_kernel.compute(
        Q_data.data(), K_data.data(), V_data.data(), cpu_output.data(),
        seq_len, n_heads, n_kv_heads, head_dim,
        true, -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, -1);
    ASSERT_TRUE(cpu_success);

    // CUDA kernel
    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> cuda_kernel(cuda_ordinal_);
    auto attention_workspace =
        bindAttentionWorkspace(cuda_kernel, n_heads, head_dim);
    ASSERT_NE(attention_workspace, nullptr);

    float *d_Q, *d_K, *d_V, *d_output;
    cudaMalloc(&d_Q, q_size * sizeof(float));
    cudaMalloc(&d_K, kv_size * sizeof(float));
    cudaMalloc(&d_V, kv_size * sizeof(float));
    cudaMalloc(&d_output, out_size * sizeof(float));

    ASSERT_TRUE(uploadAttentionInputs(
        d_Q, Q_data.data(), q_size,
        d_K, K_data.data(), kv_size,
        d_V, V_data.data(), kv_size));
    ASSERT_EQ(cudaMemsetAsync(
                  d_output, 0, out_size * sizeof(float), bound_attention_stream_),
              cudaSuccess);

    bool cuda_success = cuda_kernel.compute(
        d_Q, d_K, d_V, d_output,
        seq_len, n_heads, n_kv_heads, head_dim,
        true, -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, 0);
    ASSERT_EQ(cudaStreamSynchronize(bound_attention_stream_), cudaSuccess);

    ASSERT_TRUE(cuda_success);

    cudaMemcpy(cuda_output.data(), d_output, out_size * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_output);

    ASSERT_FALSE(hasNaNOrInf(cuda_output.data(), out_size));

    double cosine = cosineSimilarity(cuda_output.data(), cpu_output.data(), out_size);
    double l2_error = relativeL2Error(cuda_output.data(), cpu_output.data(), out_size);
    double max_error = maxAbsError(cuda_output.data(), cpu_output.data(), out_size);

    printComparisonStats("FlashAttn2 FP32 Medium (GQA)", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.99);
    EXPECT_LE(l2_error, 0.05);
}

TEST_F(Test__CUDAFlashAttentionParity, FlashAttn2_FP32_Large)
{
    SKIP_IF_NO_CUDA();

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
    std::vector<float> cuda_output(out_size, 0.0f);

    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    bool cpu_success = cpu_kernel.compute(
        Q_data.data(), K_data.data(), V_data.data(), cpu_output.data(),
        seq_len, n_heads, n_kv_heads, head_dim,
        true, -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, -1);
    ASSERT_TRUE(cpu_success);

    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> cuda_kernel(cuda_ordinal_);
    auto attention_workspace =
        bindAttentionWorkspace(cuda_kernel, n_heads, head_dim);
    ASSERT_NE(attention_workspace, nullptr);

    float *d_Q, *d_K, *d_V, *d_output;
    cudaMalloc(&d_Q, q_size * sizeof(float));
    cudaMalloc(&d_K, kv_size * sizeof(float));
    cudaMalloc(&d_V, kv_size * sizeof(float));
    cudaMalloc(&d_output, out_size * sizeof(float));

    ASSERT_TRUE(uploadAttentionInputs(
        d_Q, Q_data.data(), q_size,
        d_K, K_data.data(), kv_size,
        d_V, V_data.data(), kv_size));
    ASSERT_EQ(cudaMemsetAsync(
                  d_output, 0, out_size * sizeof(float), bound_attention_stream_),
              cudaSuccess);

    bool cuda_success = cuda_kernel.compute(
        d_Q, d_K, d_V, d_output,
        seq_len, n_heads, n_kv_heads, head_dim,
        true, -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, 0);
    ASSERT_EQ(cudaStreamSynchronize(bound_attention_stream_), cudaSuccess);

    ASSERT_TRUE(cuda_success);

    cudaMemcpy(cuda_output.data(), d_output, out_size * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_output);

    ASSERT_FALSE(hasNaNOrInf(cuda_output.data(), out_size));

    double cosine = cosineSimilarity(cuda_output.data(), cpu_output.data(), out_size);
    double l2_error = relativeL2Error(cuda_output.data(), cpu_output.data(), out_size);
    double max_error = maxAbsError(cuda_output.data(), cpu_output.data(), out_size);

    printComparisonStats("FlashAttn2 FP32 Large", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.99);
    EXPECT_LE(l2_error, 0.05);
}

TEST_F(Test__CUDAFlashAttentionParity, FlashAttn2_FP32_Qwen36MoEShortFullAttentionShape)
{
    SKIP_IF_NO_CUDA();

    /*
     * Qwen3.6 MoE reaches its first full-attention layer at layer 3.  Classic
     * parity showed Q/K/V and RoPE were already close, then the CUDA attention
     * context diverged.  This keeps that failure shape small enough to debug:
     * 9 prompt rows, GQA 16:2, and the 256-wide attention heads used by the
     * Qwen3.6 dense/MoE family.
     */
    constexpr int seq_len = 9;
    constexpr int n_heads = 16;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 256;
    const size_t q_size = static_cast<size_t>(seq_len) * n_heads * head_dim;
    const size_t kv_size = static_cast<size_t>(seq_len) * n_kv_heads * head_dim;
    const size_t out_size = q_size;

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);
    for (float &value : Q_data)
    {
        value *= 4.2f;
    }
    for (float &value : K_data)
    {
        value *= 4.8f;
    }
    for (float &value : V_data)
    {
        value *= 1.8f;
    }
    std::vector<float> cpu_output(out_size, 0.0f);
    std::vector<float> cuda_output(out_size, 0.0f);

    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    ASSERT_TRUE(cpu_kernel.compute(
        Q_data.data(), K_data.data(), V_data.data(), cpu_output.data(),
        seq_len, n_heads, n_kv_heads, head_dim,
        true, -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, -1));

    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> cuda_kernel(cuda_ordinal_);
    auto attention_workspace = bindAttentionWorkspace(cuda_kernel, n_heads, head_dim);
    ASSERT_NE(attention_workspace, nullptr);

    float *d_Q = nullptr;
    float *d_K = nullptr;
    float *d_V = nullptr;
    float *d_output = nullptr;
    ASSERT_EQ(cudaMalloc(&d_Q, q_size * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_K, kv_size * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_V, kv_size * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_output, out_size * sizeof(float)), cudaSuccess);

    ASSERT_TRUE(uploadAttentionInputs(
        d_Q, Q_data.data(), q_size,
        d_K, K_data.data(), kv_size,
        d_V, V_data.data(), kv_size));
    std::vector<float> canonical_cuda_output;
    ScopedFA2HD256PVWarpPolicy pv_policy;
    for (const int pv_warps : std::array{1, 2, 4, 0})
    {
        SCOPED_TRACE("HD256 P@V warps per Q group=" + std::to_string(pv_warps));
        pv_policy.select(pv_warps);

        ASSERT_EQ(cudaMemsetAsync(
                      d_output, 0, out_size * sizeof(float), bound_attention_stream_),
                  cudaSuccess);
        ASSERT_TRUE(cuda_kernel.compute(
            d_Q, d_K, d_V, d_output,
            seq_len, n_heads, n_kv_heads, head_dim,
            true, -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, cuda_ordinal_));
        ASSERT_EQ(cudaStreamSynchronize(bound_attention_stream_), cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(
                cuda_output.data(),
                d_output,
                out_size * sizeof(float),
                cudaMemcpyDeviceToHost),
            cudaSuccess);

        ASSERT_FALSE(hasNaNOrInf(cuda_output.data(), out_size));

        const double cosine = cosineSimilarity(cuda_output.data(), cpu_output.data(), out_size);
        const double l2_error = relativeL2Error(cuda_output.data(), cpu_output.data(), out_size);
        const double max_error = maxAbsError(cuda_output.data(), cpu_output.data(), out_size);

        printComparisonStats(
            "FlashAttn2 FP32 Qwen3.6 MoE short full-attention shape PV" +
                std::to_string(pv_warps),
            cosine,
            l2_error,
            max_error,
            out_size);

        EXPECT_GE(cosine, 0.99);
        EXPECT_LE(l2_error, 0.05);

        if (pv_warps == 1)
        {
            canonical_cuda_output = cuda_output;
        }
        else
        {
            EXPECT_TRUE(expectBitwiseEqualFP32Rows(
                cuda_output.data(),
                canonical_cuda_output.data(),
                out_size,
                "CUDA FP32-KV HD256 striped short-tail prefill"));
        }
    }

    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_output);
}

/**
 * @brief Require CUDA prefill to consume the real device-owned KV cache.
 *
 * The old CUDA prefill path could silently substitute projection K/V when the
 * cache path was unavailable.  That was both a coherence hazard and a false
 * success: graph replay could then use tensors from a different request phase
 * while tests still observed a numerically plausible attention result.
 *
 * This regression first proves that omitting the cache-read policy is a hard
 * failure.  It then executes the valid production path through a real CUDA
 * ring cache wrapped by @ref DeviceOwnedCacheHostReadTrap.  The declarative
 * projection tensors contain deliberately unrelated bytes, so byte equality
 * with direct attention over the appended tensors proves that no projection
 * fallback ran.  A zero trap count additionally proves that execution did not
 * consult any synchronous scalar cache state.
 */
TEST_F(Test__CUDAFlashAttentionParity, AttentionStagePrefillRequiresAndUsesDeviceOwnedCache)
{
    SKIP_IF_NO_CUDA();

    constexpr int seq_len = 9;
    constexpr int cache_capacity = 18;
    constexpr int n_heads = 16;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 256;
    const size_t q_cols = static_cast<size_t>(n_heads) * head_dim;
    const size_t kv_cols = static_cast<size_t>(n_kv_heads) * head_dim;
    const size_t q_size = static_cast<size_t>(seq_len) * q_cols;
    const size_t kv_size = static_cast<size_t>(seq_len) * kv_cols;

    auto Q_data = randomFP32(q_size);
    auto cache_K_data = randomFP32(kv_size);
    auto cache_V_data = randomFP32(kv_size);
    auto projection_K_data = randomFP32(kv_size);
    auto projection_V_data = randomFP32(kv_size);

    std::vector<uint16_t> cache_K_fp16(kv_size);
    std::vector<uint16_t> cache_V_fp16(kv_size);
    std::vector<uint16_t> projection_K_fp16(kv_size);
    std::vector<uint16_t> projection_V_fp16(kv_size);
    for (size_t i = 0; i < kv_size; ++i)
    {
        cache_K_fp16[i] = fp32_to_fp16(cache_K_data[i]);
        cache_V_fp16[i] = fp32_to_fp16(cache_V_data[i]);

        /*
         * Keep projection values finite but far from the cache payload.  If a
         * future change reintroduces projection substitution, the resulting
         * attention bytes cannot accidentally match the cache oracle.
         */
        projection_K_fp16[i] = fp32_to_fp16(
            projection_K_data[i] + 4.0f + 0.01f * static_cast<float>(i % 23));
        projection_V_fp16[i] = fp32_to_fp16(
            projection_V_data[i] - 3.0f - 0.02f * static_cast<float>(i % 19));
    }

    auto q_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), q_cols},
        DeviceId::cpu());
    auto cache_k_tensor = std::make_unique<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), kv_cols},
        cache_K_fp16);
    auto cache_v_tensor = std::make_unique<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), kv_cols},
        cache_V_fp16);
    auto projection_k_tensor = std::make_unique<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), kv_cols},
        projection_K_fp16);
    auto projection_v_tensor = std::make_unique<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), kv_cols},
        projection_V_fp16);
    auto stage_out_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), q_cols},
        DeviceId::cpu());
    auto direct_out_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(seq_len), q_cols},
        DeviceId::cpu());
    std::copy(Q_data.begin(), Q_data.end(), q_tensor->mutable_data());

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);

    auto &transfer = TransferEngine::instance();
    ASSERT_TRUE(transfer.uploadFull(q_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(cache_k_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(cache_v_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(projection_k_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(projection_v_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(stage_out_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(direct_out_tensor.get(), gpu_device_, stream).success);

    llaminar::v2::kernels::KVCacheConfig cache_config;
    cache_config.precision = ActivationPrecision::FP16;
    cache_config.device = gpu_device_;
    cache_config.num_layers = 1;
    cache_config.batch_size = 1;
    cache_config.max_seq_len = cache_capacity;
    cache_config.n_kv_heads = n_kv_heads;
    cache_config.head_dim = head_dim;

    auto real_cache = llaminar::v2::kernels::KernelFactory::createKVCache(cache_config);
    ASSERT_NE(real_cache, nullptr);
    auto cache_workspace = bindKVCacheWorkspace(
        *real_cache, cache_capacity, /*batch_size=*/1, head_dim);
    ASSERT_NE(cache_workspace, nullptr);
    ASSERT_TRUE(real_cache->appendWithStream(
        /*layer=*/0,
        /*seq_idx=*/0,
        cache_k_tensor.get(),
        cache_v_tensor.get(),
        seq_len,
        stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(real_cache->get_cached_tokens(0, 0), seq_len);
    ASSERT_NE(real_cache->deviceCachedTokenCountPtr(0, 0), nullptr);

    DeviceOwnedCacheHostReadTrap cache_trap(*real_cache);

    AttentionComputeStage::Params params;
    params.device_id = gpu_device_;
    params.Q = q_tensor.get();
    params.K = projection_k_tensor.get();
    params.V = projection_v_tensor.get();
    params.output = stage_out_tensor.get();
    params.batch_size = 1;
    params.seq_len = seq_len;
    params.kv_len = seq_len;
    params.n_heads = n_heads;
    params.n_kv_heads = n_kv_heads;
    params.head_dim = head_dim;
    params.causal = true;
    params.auto_detect_mode = true;
    params.kv_cache = &cache_trap;
    params.layer_idx = 0;
    params.mpi_ctx = &mpi_ctx_;

    /*
     * The declarative projection inputs are valid and resident, so this would
     * have succeeded through the retired fallback.  The target architecture
     * instead rejects the configuration before launching any attention work.
     */
    AttentionComputeStage rejected_stage(params);
    rejected_stage.setGPUStream(stream);
    EXPECT_FALSE(rejected_stage.execute(nullptr));
    EXPECT_EQ(cache_trap.forbiddenScalarReadCount(), 0);

    AttentionComputeStage stage(params);
    stage.setGPUStream(stream);
    const WorkspaceRequirements stage_reqs =
        stage.getWorkspaceRequirements(/*m=*/1, /*n=*/n_heads, /*k=*/head_dim);
    DeviceWorkspaceManager stage_workspace(
        gpu_device_, stage_reqs.total_bytes_with_alignment() + 4096);
    ASSERT_TRUE(stage_workspace.allocate(stage_reqs));
    stage.bindWorkspace(&stage_workspace);
    stage.updateDynamicParams(/*pre_append_cached_tokens=*/0, seq_len);
    ASSERT_TRUE(stage.execute(nullptr));

    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> direct_kernel(cuda_ordinal_);
    direct_kernel.setGPUStream(stream);
    const WorkspaceRequirements direct_reqs =
        direct_kernel.getWorkspaceRequirements(1, n_heads, head_dim);
    DeviceWorkspaceManager direct_workspace(
        gpu_device_, direct_reqs.total_bytes_with_alignment() + 4096);
    ASSERT_TRUE(direct_workspace.allocate(direct_reqs));
    direct_kernel.bindWorkspace(&direct_workspace);
    ASSERT_TRUE(direct_kernel.prepareDynamicAttnParams(
        seq_len,
        /*position_offset=*/0,
        /*query_rows=*/1,
        stream));
    ASSERT_TRUE(direct_kernel.compute_tensor(
        q_tensor.get(), cache_k_tensor.get(), cache_v_tensor.get(), direct_out_tensor.get(),
        1, seq_len, seq_len,
        n_heads, n_kv_heads, head_dim,
        true, -1,
        nullptr, nullptr,
        &mpi_ctx_, cuda_ordinal_,
        0, n_heads, n_kv_heads, n_heads / n_kv_heads));

    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::vector<float> stage_out(q_size, 0.0f);
    std::vector<float> direct_out(q_size, 0.0f);
    ASSERT_EQ(cudaMemcpyAsync(stage_out.data(), stage_out_tensor->gpu_data_ptr(),
                              q_size * sizeof(float), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(direct_out.data(), direct_out_tensor->gpu_data_ptr(),
                              q_size * sizeof(float), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    EXPECT_EQ(cache_trap.forbiddenScalarReadCount(), 0)
        << "CUDA attention consulted retired host/scalar KV state";
    EXPECT_TRUE(expectBitwiseEqualFP32Rows(
        stage_out.data(),
        direct_out.data(),
        q_size,
        "CUDA prefill device-owned KV cache vs direct cache payload"));

    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST_F(Test__CUDAFlashAttentionParity, FlashAttn2_FP32_Qwen36MoELayer3RealSnapshot)
{
    SKIP_IF_NO_CUDA();

#if !LLAMINAR_CUDA_ATTENTION_PARITY_HAS_CNPY
    GTEST_SKIP() << "cnpy unavailable; Qwen3.6 MoE real-snapshot replay disabled";
#else
    const std::filesystem::path snapshot_dir =
        "pytorch_qwen36_moe_singledevice_cuda_snapshots";
    const std::filesystem::path q_path = snapshot_dir / "layer3_Q_ROPE.npy";
    const std::filesystem::path k_path = snapshot_dir / "layer3_K_ROPE.npy";
    const std::filesystem::path v_path = snapshot_dir / "layer3_V_PROJECTION.npy";
    const std::filesystem::path expected_path = snapshot_dir / "layer3_ATTENTION_CONTEXT.npy";
    if (!std::filesystem::exists(q_path) ||
        !std::filesystem::exists(k_path) ||
        !std::filesystem::exists(v_path) ||
        !std::filesystem::exists(expected_path))
    {
        GTEST_SKIP() << "Qwen3.6 MoE CUDA PyTorch snapshots are not available";
    }

    constexpr int seq_len = 9;
    constexpr int n_heads = 16;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 256;
    const size_t q_size = static_cast<size_t>(seq_len) * n_heads * head_dim;
    const size_t kv_size = static_cast<size_t>(seq_len) * n_kv_heads * head_dim;
    const size_t out_size = q_size;

    const auto Q_data = loadNpyFloatSnapshot(q_path);
    const auto K_data = loadNpyFloatSnapshot(k_path);
    const auto V_data = loadNpyFloatSnapshot(v_path);
    const auto expected_output = loadNpyFloatSnapshot(expected_path);
    ASSERT_EQ(Q_data.size(), q_size);
    ASSERT_EQ(K_data.size(), kv_size);
    ASSERT_EQ(V_data.size(), kv_size);
    ASSERT_EQ(expected_output.size(), out_size);

    std::vector<float> cuda_output(out_size, 0.0f);

    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> cuda_kernel(cuda_ordinal_);
    auto attention_workspace = bindAttentionWorkspace(cuda_kernel, n_heads, head_dim);
    ASSERT_NE(attention_workspace, nullptr);

    float *d_Q = nullptr;
    float *d_K = nullptr;
    float *d_V = nullptr;
    float *d_output = nullptr;
    ASSERT_EQ(cudaMalloc(&d_Q, q_size * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_K, kv_size * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_V, kv_size * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_output, out_size * sizeof(float)), cudaSuccess);

    ASSERT_TRUE(uploadAttentionInputs(
        d_Q, Q_data.data(), q_size,
        d_K, K_data.data(), kv_size,
        d_V, V_data.data(), kv_size));
    ASSERT_EQ(cudaMemsetAsync(
                  d_output, 0, out_size * sizeof(float), bound_attention_stream_),
              cudaSuccess);

    ASSERT_TRUE(cuda_kernel.compute(
        d_Q, d_K, d_V, d_output,
        seq_len, n_heads, n_kv_heads, head_dim,
        true, -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, cuda_ordinal_));
    ASSERT_EQ(cudaStreamSynchronize(bound_attention_stream_), cudaSuccess);

    ASSERT_EQ(cudaMemcpy(cuda_output.data(), d_output, out_size * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);

    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_output);

    ASSERT_FALSE(hasNaNOrInf(cuda_output.data(), out_size));

    const double cosine = cosineSimilarity(cuda_output.data(), expected_output.data(), out_size);
    const double l2_error = relativeL2Error(cuda_output.data(), expected_output.data(), out_size);
    const double max_error = maxAbsError(cuda_output.data(), expected_output.data(), out_size);

    printComparisonStats("FlashAttn2 FP32 Qwen3.6 MoE layer3 real snapshot",
                         cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.999);
    EXPECT_LE(l2_error, 0.01);
#endif
}

// ============================================================================
// Flash Decoding Parity Tests (with CPU reference)
// ============================================================================

TEST_F(Test__CUDAFlashAttentionParity, FlashDecode_FP32_Short_Parity)
{
    SKIP_IF_NO_CUDA();

    // Short KV cache - tests the fallback path (may use prefill kernel)
    constexpr int kv_len = 32;
    constexpr int n_heads = 14;
    constexpr int n_kv_heads = 2; // GQA
    constexpr int head_dim = 64;
    const size_t q_size = n_heads * head_dim; // [n_heads, head_dim]
    const size_t kv_size = kv_len * n_kv_heads * head_dim;
    const size_t out_size = n_heads * head_dim;

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);
    std::vector<float> cpu_output(out_size, 0.0f);
    std::vector<float> cuda_output(out_size, 0.0f);

    // CPU reference using CPUFlashAttentionKernelT::compute_decode() - apples-to-apples comparison
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    bool cpu_success = cpu_kernel.compute_decode(
        Q_data.data(), K_data.data(), V_data.data(), cpu_output.data(),
        1, // seq_len = 1 (single query token)
        kv_len,
        n_heads, n_kv_heads, head_dim,
        true, kv_len - 1); // causal, position_offset for decode
    ASSERT_TRUE(cpu_success) << "CPU compute_decode failed";

    // CUDA decode
    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> cuda_kernel(cuda_ordinal_);
    auto attention_workspace = bindAttentionWorkspace(cuda_kernel, n_heads, head_dim);
    ASSERT_NE(attention_workspace, nullptr);

    float *d_Q, *d_K, *d_V, *d_output;
    cudaMalloc(&d_Q, q_size * sizeof(float));
    cudaMalloc(&d_K, kv_size * sizeof(float));
    cudaMalloc(&d_V, kv_size * sizeof(float));
    cudaMalloc(&d_output, out_size * sizeof(float));

    ASSERT_TRUE(uploadAttentionInputs(
        d_Q, Q_data.data(), q_size,
        d_K, K_data.data(), kv_size,
        d_V, V_data.data(), kv_size));
    ASSERT_EQ(cudaMemsetAsync(
                  d_output, 0, out_size * sizeof(float), bound_attention_stream_),
              cudaSuccess);

    bool cuda_success = cuda_kernel.compute_decode(
        d_Q, d_K, d_V, d_output,
        1, // seq_len = 1 (single query token)
        kv_len,
        n_heads, n_kv_heads, head_dim,
        true, // causal
        0);   // position_offset
    ASSERT_EQ(cudaStreamSynchronize(bound_attention_stream_), cudaSuccess);

    ASSERT_TRUE(cuda_success) << "CUDA Flash Decoding failed";

    cudaMemcpy(cuda_output.data(), d_output, out_size * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_output);

    // Validate
    ASSERT_FALSE(hasNaNOrInf(cuda_output.data(), out_size)) << "CUDA output contains NaN/Inf";
    ASSERT_FALSE(hasNaNOrInf(cpu_output.data(), out_size)) << "CPU output contains NaN/Inf";

    double cosine = cosineSimilarity(cuda_output.data(), cpu_output.data(), out_size);
    double l2_error = relativeL2Error(cuda_output.data(), cpu_output.data(), out_size);
    double max_error = maxAbsError(cuda_output.data(), cpu_output.data(), out_size);

    printComparisonStats("FlashDecode FP32 Short Parity", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.99) << "Cosine similarity too low - decode kernel may be incorrect";
    EXPECT_LE(l2_error, 0.05) << "L2 error too high";
}

TEST_F(Test__CUDAFlashAttentionParity, FlashDecode_FP16KV_Qwen35FullAttentionShortDecodeShape)
{
    SKIP_IF_NO_CUDA();

    /*
     * Qwen3.5 4B classic decode parity first diverged in layer 3 after Q/K/V
     * projection and RoPE snapshots were already close to PyTorch.  Layer 3 is
     * the first full-attention layer, so this isolates the CUDA FP16-KV decode
     * kernel at the exact shape used there: 16 query heads, 4 KV heads, 256-wide
     * heads, and a short 9-token prompt plus the current decode token.
     */
    constexpr int kv_len = 10;
    constexpr int n_heads = 16;
    constexpr int n_kv_heads = 4;
    constexpr int head_dim = 256;
    const size_t q_size = static_cast<size_t>(n_heads) * head_dim;
    const size_t kv_size = static_cast<size_t>(kv_len) * n_kv_heads * head_dim;
    const size_t out_size = q_size;

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);
    for (float &value : Q_data)
        value *= 2.0f;
    for (float &value : K_data)
        value *= 2.0f;

    std::vector<uint16_t> K_fp16(kv_size);
    std::vector<uint16_t> V_fp16(kv_size);
    std::vector<float> K_rounded(kv_size);
    std::vector<float> V_rounded(kv_size);
    for (size_t i = 0; i < kv_size; ++i)
    {
        K_fp16[i] = fp32_to_fp16(K_data[i]);
        V_fp16[i] = fp32_to_fp16(V_data[i]);
        K_rounded[i] = fp16_to_fp32(K_fp16[i]);
        V_rounded[i] = fp16_to_fp32(V_fp16[i]);
    }

    std::vector<float> cpu_output(out_size, 0.0f);
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    ASSERT_TRUE(cpu_kernel.compute_decode(
        Q_data.data(), K_rounded.data(), V_rounded.data(), cpu_output.data(),
        1, kv_len,
        n_heads, n_kv_heads, head_dim,
        true, kv_len - 1));

    auto q_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, q_size},
        DeviceId::cpu());
    auto k_tensor = std::make_unique<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(kv_len),
                            static_cast<size_t>(n_kv_heads * head_dim)},
        K_fp16);
    auto v_tensor = std::make_unique<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(kv_len),
                            static_cast<size_t>(n_kv_heads * head_dim)},
        V_fp16);
    auto out_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, q_size},
        DeviceId::cpu());
    std::copy(Q_data.begin(), Q_data.end(), q_tensor->mutable_data());

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);

    auto &transfer = TransferEngine::instance();
    ASSERT_TRUE(transfer.uploadFull(q_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(k_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(v_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(out_tensor.get(), gpu_device_, stream).success);

    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> cuda_kernel(cuda_ordinal_);
    auto attention_workspace =
        bindAttentionWorkspace(cuda_kernel, n_heads, head_dim, stream);
    ASSERT_NE(attention_workspace, nullptr);

    ASSERT_TRUE(cuda_kernel.prepareDynamicAttnParams(kv_len, kv_len - 1, 1, stream));
    ASSERT_TRUE(cuda_kernel.compute_tensor(
        q_tensor.get(), k_tensor.get(), v_tensor.get(), out_tensor.get(),
        1, 1, kv_len,
        n_heads, n_kv_heads, head_dim,
        true, -1,
        nullptr, nullptr,
        &mpi_ctx_, cuda_ordinal_,
        0, n_heads, n_kv_heads, n_heads / n_kv_heads));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::vector<float> cuda_output(out_size, 0.0f);
    ASSERT_EQ(cudaMemcpyAsync(cuda_output.data(), out_tensor->gpu_data_ptr(),
                              out_size * sizeof(float), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    cudaStreamDestroy(stream);

    const double cosine = cosineSimilarity(cuda_output.data(), cpu_output.data(), out_size);
    const double l2_error = relativeL2Error(cuda_output.data(), cpu_output.data(), out_size);
    const double max_error = maxAbsError(cuda_output.data(), cpu_output.data(), out_size);
    printComparisonStats("FlashDecode FP16KV Qwen3.5 full-attention short decode",
                         cosine, l2_error, max_error, out_size);
    EXPECT_GE(cosine, 0.999999) << "CUDA FP16-KV decode must match rounded-FP16 CPU attention";
    EXPECT_LE(l2_error, 1e-5) << "CUDA FP16-KV decode relative L2 too high";
}

TEST_F(Test__CUDAFlashAttentionParity, AttentionStageAppendHandoff_FP16KV_Qwen35FullAttentionShortDecodeShape)
{
    SKIP_IF_NO_CUDA();

    /**
     * Qwen3.5/Qwen3.6 dense decode appends the current K/V row before
     * AttentionComputeStage consumes the live KV cache.  The attention stage
     * derives its KV length from the cache's device-owned sequence counter, so
     * this regression proves the append stage, device sequence metadata, and
     * attention stage agree without consulting a host-side fallback.
     */
    constexpr int history_len = 9;
    constexpr int seq_len = 1;
    constexpr int kv_len = history_len + seq_len;
    constexpr int n_heads = 16;
    constexpr int n_kv_heads = 4;
    constexpr int head_dim = 256;
    const size_t q_size = static_cast<size_t>(n_heads) * head_dim;
    const size_t kv_cols = static_cast<size_t>(n_kv_heads) * head_dim;
    const size_t history_size = static_cast<size_t>(history_len) * kv_cols;
    const size_t current_size = static_cast<size_t>(seq_len) * kv_cols;
    const size_t kv_size = static_cast<size_t>(kv_len) * kv_cols;

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);
    for (float &value : Q_data)
        value *= 2.0f;
    for (float &value : K_data)
        value *= 2.0f;

    std::vector<uint16_t> K_fp16(kv_size);
    std::vector<uint16_t> V_fp16(kv_size);
    std::vector<float> K_rounded(kv_size);
    std::vector<float> V_rounded(kv_size);
    for (size_t i = 0; i < kv_size; ++i)
    {
        K_fp16[i] = fp32_to_fp16(K_data[i]);
        V_fp16[i] = fp32_to_fp16(V_data[i]);
        K_rounded[i] = fp16_to_fp32(K_fp16[i]);
        V_rounded[i] = fp16_to_fp32(V_fp16[i]);
    }

    std::vector<float> cpu_output(q_size, 0.0f);
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    ASSERT_TRUE(cpu_kernel.compute_decode(
        Q_data.data(), K_rounded.data(), V_rounded.data(), cpu_output.data(),
        1, kv_len,
        n_heads, n_kv_heads, head_dim,
        true, kv_len - 1));

    auto q_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, q_size},
        DeviceId::cpu());
    auto history_k_tensor = std::make_unique<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(history_len), kv_cols},
        std::vector<uint16_t>(K_fp16.begin(),
                              K_fp16.begin() + static_cast<std::ptrdiff_t>(history_size)));
    auto history_v_tensor = std::make_unique<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(history_len), kv_cols},
        std::vector<uint16_t>(V_fp16.begin(),
                              V_fp16.begin() + static_cast<std::ptrdiff_t>(history_size)));
    auto current_k_tensor = std::make_unique<FP16Tensor>(
        std::vector<size_t>{size_t{1}, kv_cols},
        std::vector<uint16_t>(K_fp16.begin() + static_cast<std::ptrdiff_t>(history_size),
                              K_fp16.begin() + static_cast<std::ptrdiff_t>(history_size + current_size)));
    auto current_v_tensor = std::make_unique<FP16Tensor>(
        std::vector<size_t>{size_t{1}, kv_cols},
        std::vector<uint16_t>(V_fp16.begin() + static_cast<std::ptrdiff_t>(history_size),
                              V_fp16.begin() + static_cast<std::ptrdiff_t>(history_size + current_size)));
    auto out_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, q_size},
        DeviceId::cpu());
    std::copy(Q_data.begin(), Q_data.end(), q_tensor->mutable_data());

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);

    auto &transfer = TransferEngine::instance();
    ASSERT_TRUE(transfer.uploadFull(q_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(history_k_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(history_v_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(current_k_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(current_v_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(out_tensor.get(), gpu_device_, stream).success);

    llaminar::v2::kernels::KVCacheConfig config;
    config.precision = ActivationPrecision::FP16;
    config.device = gpu_device_;
    config.num_layers = 1;
    config.batch_size = 1;
    config.max_seq_len = kv_len + 8;
    config.n_kv_heads = n_kv_heads;
    config.head_dim = head_dim;
    auto kv_cache = llaminar::v2::kernels::KernelFactory::createKVCache(config);
    ASSERT_NE(kv_cache, nullptr);
    auto kv_workspace =
        bindKVCacheWorkspace(*kv_cache, kv_len, /*batch_size=*/1, head_dim);
    ASSERT_NE(kv_workspace, nullptr);
    ASSERT_TRUE(kv_cache->appendWithStream(
        0, 0, history_k_tensor.get(), history_v_tensor.get(), history_len, stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(kv_cache->get_cached_tokens(0, 0), history_len);
    ASSERT_NE(kv_cache->deviceCachedTokenCountPtr(0, 0), nullptr);

    KVCacheAppendStage::Params append_params;
    append_params.device_id = gpu_device_;
    append_params.K = current_k_tensor.get();
    append_params.V = current_v_tensor.get();
    append_params.kv_cache = kv_cache.get();
    append_params.layer_idx = 0;
    append_params.seq_idx = 0;
    append_params.num_tokens = seq_len;
    append_params.batch_size = 1;
    append_params.seq_len = seq_len;
    append_params.head_dim = head_dim;

    AttentionComputeStage::Params attn_params;
    attn_params.device_id = gpu_device_;
    attn_params.Q = q_tensor.get();
    attn_params.K = current_k_tensor.get();
    attn_params.V = current_v_tensor.get();
    attn_params.output = out_tensor.get();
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
    attn_params.mpi_ctx = &mpi_ctx_;

    KVCacheAppendStage append_stage(append_params);
    AttentionComputeStage attn_stage(attn_params);
    append_stage.setGPUStream(stream);
    attn_stage.setGPUStream(stream);

    const WorkspaceRequirements attn_reqs =
        attn_stage.getWorkspaceRequirements(/*m=*/1, /*n=*/n_heads, /*k=*/head_dim);
    DeviceWorkspaceManager attn_workspace(
        gpu_device_, attn_reqs.total_bytes_with_alignment() + 4096);
    ASSERT_TRUE(attn_workspace.allocate(attn_reqs));
    attn_stage.bindWorkspace(&attn_workspace);

    append_stage.updateDynamicParams(/*pos_offset=*/history_len, seq_len);
    attn_stage.updateDynamicParams(/*pos_offset=*/history_len, seq_len);
    ASSERT_TRUE(append_stage.execute(nullptr));
    ASSERT_TRUE(attn_stage.execute(nullptr));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(kv_cache->get_cached_tokens(0, 0), kv_len);

    int device_count = 0;
    ASSERT_EQ(cudaMemcpyAsync(&device_count, kv_cache->deviceCachedTokenCountPtr(0, 0),
                              sizeof(int), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(device_count, kv_len)
        << "device-owned KV sequence count must match the post-append cache length";

    std::vector<float> cuda_output(q_size, 0.0f);
    ASSERT_EQ(cudaMemcpyAsync(cuda_output.data(), out_tensor->gpu_data_ptr(),
                              q_size * sizeof(float), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    cudaStreamDestroy(stream);

    const double cosine = cosineSimilarity(cuda_output.data(), cpu_output.data(), q_size);
    const double l2_error = relativeL2Error(cuda_output.data(), cpu_output.data(), q_size);
    const double max_error = maxAbsError(cuda_output.data(), cpu_output.data(), q_size);
    printComparisonStats("AttentionStage append handoff FP16KV Qwen3.5 full-attention short decode",
                         cosine, l2_error, max_error, q_size);
    EXPECT_GE(cosine, 0.999999)
        << "append-to-attention handoff must match rounded-FP16 CPU attention";
    EXPECT_LE(l2_error, 1e-5)
        << "append-to-attention handoff relative L2 too high";
}

/**
 * @brief Prove captured request-batched prefill reads every independent KV slot.
 *
 * This is the focused regression for a Qwen3.6 request-batch failure where the
 * second request's first full-attention context was entirely zero.  Two bugs
 * combined to create that symptom: graph replay stamped append metadata only
 * for sequence zero, and AttentionComputeStage treated sequence zero's cache
 * allocation as the base of a contiguous batch.  CUDA ring entries are separate
 * allocations, so that pointer arithmetic is never a valid batch contract.
 *
 * The test captures the real production append -> cache gather -> FA2 sequence
 * and replays it twice without recapture. Each request has deliberately
 * different K/V data. The grouped output must be byte-identical to running the
 * same CUDA FA2 kernel once per request at both the captured length and the
 * grown length, proving append publication, fixed-stride materialization, and
 * device-owned live-length consumption preserve canonical row arithmetic.
 */
TEST_F(Test__CUDAFlashAttentionParity, CapturedGrowingRequestBatchFP16CacheMatchesIsolatedPrefillByteExact)
{
    SKIP_IF_NO_CUDA();

    constexpr int batch_size = 2;
    constexpr int seq_len = 256;
    constexpr int n_heads = 8;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 256;
    constexpr int gqa_n_rep = 8;
    constexpr float rope_theta = 10000000.0f;
    constexpr float partial_rotary_factor = 0.25f;
    const size_t q_cols = static_cast<size_t>(n_heads) * head_dim;
    const size_t kv_cols = static_cast<size_t>(n_kv_heads) * head_dim;
    const size_t q_elements =
        static_cast<size_t>(batch_size) * seq_len * q_cols;
    const size_t kv_elements =
        static_cast<size_t>(batch_size) * seq_len * kv_cols;

    std::vector<float> q_host = randomFP32(q_elements);
    std::vector<float> k_source = randomFP32(kv_elements);
    std::vector<float> v_source = randomFP32(kv_elements);
    std::vector<float> q_host_second = randomFP32(q_elements);
    std::vector<float> k_source_second = randomFP32(kv_elements);
    std::vector<float> v_source_second = randomFP32(kv_elements);
    std::vector<uint16_t> k_fp16(kv_elements);
    std::vector<uint16_t> v_fp16(kv_elements);
    std::vector<uint16_t> k_fp16_second(kv_elements);
    std::vector<uint16_t> v_fp16_second(kv_elements);
    for (size_t i = 0; i < kv_elements; ++i)
    {
        /*
         * Request-specific offsets make accidental sequence-zero reuse fail
         * even if the random generator happens to produce similar rows.
         */
        const int request =
            static_cast<int>(i / (static_cast<size_t>(seq_len) * kv_cols));
        k_fp16[i] = fp32_to_fp16(k_source[i] + 0.25f * request);
        v_fp16[i] = fp32_to_fp16(v_source[i] - 0.35f * request);
        /*
         * The continuation block must not repeat the captured block. A
         * repeated source lets a broken resident gather substitute the newly
         * appended suffix for the historical prefix without making the
         * regression fail. Large request-specific offsets make both token
         * identity and request-bank identity visible in the byte oracle.
         */
        k_fp16_second[i] = fp32_to_fp16(
            k_source_second[i] + 1.5f + 0.45f * request);
        v_fp16_second[i] = fp32_to_fp16(
            v_source_second[i] - 1.75f - 0.55f * request);
    }

    auto q_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(batch_size * seq_len), q_cols},
        DeviceId::cpu());
    auto k_tensor = std::make_unique<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(batch_size * seq_len), kv_cols},
        k_fp16);
    auto v_tensor = std::make_unique<FP16Tensor>(
        std::vector<size_t>{static_cast<size_t>(batch_size * seq_len), kv_cols},
        v_fp16);
    auto batch_output = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(batch_size * seq_len), q_cols},
        DeviceId::cpu());
    std::copy(q_host.begin(), q_host.end(), q_tensor->mutable_data());

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    auto &transfer = TransferEngine::instance();
    ASSERT_TRUE(transfer.uploadFull(q_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(k_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(v_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(batch_output.get(), gpu_device_, stream).success);

    llaminar::v2::kernels::KVCacheConfig cache_config;
    cache_config.precision = ActivationPrecision::FP16;
    cache_config.device = gpu_device_;
    cache_config.num_layers = 1;
    cache_config.batch_size = batch_size;
    cache_config.max_seq_len = 2 * seq_len + 65;
    cache_config.n_kv_heads = n_kv_heads;
    cache_config.head_dim = head_dim;
    auto kv_cache = llaminar::v2::kernels::KernelFactory::createKVCache(cache_config);
    ASSERT_NE(kv_cache, nullptr);

    auto *kv_workspace_consumer =
        dynamic_cast<IWorkspaceConsumer *>(kv_cache.get());
    ASSERT_NE(kv_workspace_consumer, nullptr);
    const WorkspaceRequirements kv_requirements =
        kv_workspace_consumer->getWorkspaceRequirements(
            /*m=*/seq_len,
            /*n=*/batch_size,
            /*k=*/head_dim);
    DeviceWorkspaceManager kv_workspace(
        gpu_device_, kv_requirements.total_bytes_with_alignment() + 4096);
    ASSERT_TRUE(kv_workspace.allocate(kv_requirements));
    kv_workspace_consumer->bindWorkspace(&kv_workspace);

    KVCacheAppendStage append_stage({
        .device_id = gpu_device_,
        .K = k_tensor.get(),
        .V = v_tensor.get(),
        .kv_cache = kv_cache.get(),
        .layer_idx = 0,
        .seq_idx = 0,
        .num_tokens = batch_size * seq_len,
        .batch_size = batch_size,
        .seq_len = seq_len,
        .head_dim = head_dim,
    });
    AttentionComputeStage attention_stage({
        .device_id = gpu_device_,
        .mpi_ctx = &mpi_ctx_,
        .Q = q_tensor.get(),
        .K = k_tensor.get(),
        .V = v_tensor.get(),
        .output = batch_output.get(),
        .batch_size = batch_size,
        .seq_len = seq_len,
        .kv_len = seq_len,
        .n_heads = n_heads,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim,
        .head_start = 0,
        .gqa_n_rep = gqa_n_rep,
        .causal = true,
        .auto_detect_mode = true,
        .execution_policy = {
            .key_cache = {
                .encoding = attention::AttentionKeyCacheEncoding::
                    PreRotaryDeviceTransform,
                .rope_theta = rope_theta,
                .partial_rotary_factor = partial_rotary_factor,
            },
        },
        .kv_cache = kv_cache.get(),
        .layer_idx = 0,
    });
    append_stage.setGPUStream(stream);
    attention_stage.setGPUStream(stream);

    const WorkspaceRequirements attention_requirements =
        attention_stage.getWorkspaceRequirements(
            /*m=*/batch_size * seq_len,
            /*n=*/n_heads,
            /*k=*/head_dim);
    DeviceWorkspaceManager attention_workspace(
        gpu_device_, attention_requirements.total_bytes_with_alignment() + 4096);
    ASSERT_TRUE(attention_workspace.allocate(attention_requirements));
    attention_stage.bindWorkspace(&attention_workspace);

    append_stage.updateDynamicParams(/*pos_offset=*/0, seq_len);
    attention_stage.updateDynamicParams(/*pos_offset=*/0, seq_len);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    ASSERT_TRUE(append_stage.prepareGraphLaunch(nullptr, stream));
    ASSERT_TRUE(attention_stage.prepareGraphLaunch(nullptr, stream));
    TransferEngine::requireDeviceInput(k_tensor.get(), gpu_device_, stream);
    TransferEngine::requireDeviceInput(v_tensor.get(), gpu_device_, stream);
    TransferEngine::requireDeviceInput(q_tensor.get(), gpu_device_, stream);
    auto graph = std::make_unique<CUDAGraphCapture>(stream, cuda_ordinal_);
    {
        ScopedBackendGraphCapture capture(*graph, "growing request-batch attention");
        ASSERT_TRUE(capture.begin());
        const bool capture_ok = append_stage.execute(nullptr) && attention_stage.execute(nullptr);
        capture.finish();
        ASSERT_TRUE(capture_ok);
    }
    ASSERT_TRUE(graph->instantiate());
    ASSERT_TRUE(graph->launch());
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    EXPECT_EQ(kv_cache->get_cached_tokens(0, 0), seq_len);
    EXPECT_EQ(kv_cache->get_cached_tokens(0, 1), seq_len);

    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32>
        serial_kernel(cuda_ordinal_);
    serial_kernel.setGPUStream(stream);
    const WorkspaceRequirements serial_requirements =
        serial_kernel.getWorkspaceRequirements(
            /*m=*/1,
            /*n=*/n_heads,
            /*k=*/head_dim);
    DeviceWorkspaceManager serial_workspace(
        gpu_device_, serial_requirements.total_bytes_with_alignment() + 4096);
    ASSERT_TRUE(serial_workspace.allocate(serial_requirements));
    serial_kernel.bindWorkspace(&serial_workspace);

    auto *q_base = static_cast<float *>(q_tensor->gpu_data_ptr());
    auto *k_base = static_cast<uint16_t *>(k_tensor->gpu_data_ptr());
    auto *v_base = static_cast<uint16_t *>(v_tensor->gpu_data_ptr());
    ASSERT_NE(q_base, nullptr);
    ASSERT_NE(k_base, nullptr);
    ASSERT_NE(v_base, nullptr);

    /**
     * @brief Replace graph inputs without changing their captured addresses.
     *
     * CUDA graph nodes retain the Q/K/V device pointers recorded during
     * capture. Updating the bytes at those stable addresses models the real
     * prefill graph, where each replay receives a different prompt block while
     * the graph topology and allocation identities remain unchanged.
     */
    auto upload_graph_block = [&](const std::vector<float> &q,
                                  const std::vector<uint16_t> &k,
                                  const std::vector<uint16_t> &v) -> bool
    {
        return cudaMemcpyAsync(
                   q_base,
                   q.data(),
                   q_elements * sizeof(float),
                   cudaMemcpyHostToDevice,
                   stream) == cudaSuccess &&
               cudaMemcpyAsync(
                   k_base,
                   k.data(),
                   kv_elements * sizeof(uint16_t),
                   cudaMemcpyHostToDevice,
                   stream) == cudaSuccess &&
               cudaMemcpyAsync(
                   v_base,
                   v.data(),
                   kv_elements * sizeof(uint16_t),
                   cudaMemcpyHostToDevice,
                   stream) == cudaSuccess;
    };

    /*
     * Build an eager cache oracle with the same pre-RoPE bytes.  Scalar cache
     * reads apply the identical CUDA RoPE transform but are not graph replayed,
     * so byte equality isolates the resident captured gather/RoPE/attention
     * chain without substituting a CPU implementation.
     */
    auto reference_cache =
        llaminar::v2::kernels::KernelFactory::createKVCache(cache_config);
    ASSERT_NE(reference_cache, nullptr);
    auto reference_kv_workspace = bindKVCacheWorkspace(
        *reference_cache, 2 * seq_len, batch_size, head_dim);
    ASSERT_NE(reference_kv_workspace, nullptr);

    auto append_reference_block =
        [&](const std::vector<uint16_t> &k_values,
            const std::vector<uint16_t> &v_values) -> bool
    {
        std::vector<std::shared_ptr<FP16Tensor>> tensor_lifetimes;
        tensor_lifetimes.reserve(static_cast<size_t>(2 * batch_size));
        for (int request = 0; request < batch_size; ++request)
        {
            const size_t kv_offset =
                static_cast<size_t>(request) * seq_len * kv_cols;
            const size_t kv_count = static_cast<size_t>(seq_len) * kv_cols;
            auto k_block = std::make_shared<FP16Tensor>(
                std::vector<size_t>{static_cast<size_t>(seq_len), kv_cols},
                std::vector<uint16_t>(
                    k_values.begin() + static_cast<std::ptrdiff_t>(kv_offset),
                    k_values.begin() + static_cast<std::ptrdiff_t>(kv_offset + kv_count)));
            auto v_block = std::make_shared<FP16Tensor>(
                std::vector<size_t>{static_cast<size_t>(seq_len), kv_cols},
                std::vector<uint16_t>(
                    v_values.begin() + static_cast<std::ptrdiff_t>(kv_offset),
                    v_values.begin() + static_cast<std::ptrdiff_t>(kv_offset + kv_count)));
            if (!transfer.uploadFull(k_block.get(), gpu_device_, stream).success ||
                !transfer.uploadFull(v_block.get(), gpu_device_, stream).success ||
                !reference_cache->appendWithStream(
                    0, request, k_block.get(), v_block.get(), seq_len, stream))
            {
                return false;
            }
            tensor_lifetimes.push_back(std::move(k_block));
            tensor_lifetimes.push_back(std::move(v_block));
        }
        return cudaStreamSynchronize(stream) == cudaSuccess;
    };
    ASSERT_TRUE(append_reference_block(k_fp16, v_fp16));

    IKVCache::KVReadParams reference_read;
    reference_read.rope_theta = rope_theta;
    reference_read.position_start = 0;
    reference_read.n_kv_heads = n_kv_heads;
    reference_read.head_dim = head_dim;
    reference_read.rope_dim =
        static_cast<int>(partial_rotary_factor * head_dim);
    reference_read.gpu_stream = stream;

    auto compute_reference_outputs =
        [&](const std::vector<float> &q_values,
            int expected_kv_len,
            std::vector<float> &outputs) -> bool
    {
        std::vector<std::shared_ptr<FP32Tensor>> tensor_lifetimes;
        tensor_lifetimes.reserve(static_cast<size_t>(2 * batch_size));
        for (int request = 0; request < batch_size; ++request)
        {
            const size_t q_offset =
                static_cast<size_t>(request) * seq_len * q_cols;
            const size_t q_count = static_cast<size_t>(seq_len) * q_cols;
            ITensor *reference_k = nullptr;
            ITensor *reference_v = nullptr;
            int reference_kv_len = 0;
            if (!reference_cache->get_kv_converted(
                    0, request, ActivationPrecision::FP16,
                    &reference_k, &reference_v, &reference_kv_len,
                    &reference_read) ||
                reference_kv_len != expected_kv_len)
            {
                return false;
            }

            auto q_block = std::make_shared<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(seq_len), q_cols},
                DeviceId::cpu());
            auto output_block = std::make_shared<FP32Tensor>(
                std::vector<size_t>{static_cast<size_t>(seq_len), q_cols},
                DeviceId::cpu());
            std::copy_n(
                q_values.data() + q_offset,
                q_count,
                q_block->mutable_data());
            if (!transfer.uploadFull(q_block.get(), gpu_device_, stream).success ||
                !transfer.uploadFull(output_block.get(), gpu_device_, stream).success ||
                !serial_kernel.compute_tensor(
                    q_block.get(),
                    reference_k,
                    reference_v,
                    output_block.get(),
                    /*batch_size=*/1,
                    seq_len,
                    expected_kv_len,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    /*causal=*/true,
                    /*window_size=*/-1,
                    /*workspace_scores=*/nullptr,
                    /*workspace_mask=*/nullptr,
                    &mpi_ctx_,
                    cuda_ordinal_,
                    /*head_start=*/0,
                    /*local_n_heads=*/n_heads,
                    /*local_n_kv_heads=*/n_kv_heads,
                    /*gqa_n_rep=*/gqa_n_rep) ||
                cudaMemcpyAsync(
                    outputs.data() + q_offset,
                    output_block->gpu_data_ptr(),
                    q_count * sizeof(float),
                    cudaMemcpyDeviceToHost,
                    stream) != cudaSuccess)
            {
                return false;
            }
            tensor_lifetimes.push_back(std::move(q_block));
            tensor_lifetimes.push_back(std::move(output_block));
        }
        return cudaStreamSynchronize(stream) == cudaSuccess;
    };

    std::vector<float> actual(q_elements);
    std::vector<float> expected(q_elements);
    ASSERT_TRUE(compute_reference_outputs(q_host, seq_len, expected));
    ASSERT_EQ(cudaMemcpyAsync(
                  actual.data(), batch_output->gpu_data_ptr(),
                  q_elements * sizeof(float), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    for (int request = 0; request < batch_size; ++request)
    {
        const size_t request_offset =
            static_cast<size_t>(request) * seq_len * q_cols;
        EXPECT_TRUE(expectBitwiseEqualFP32Rows(
            actual.data() + request_offset,
            expected.data() + request_offset,
            static_cast<size_t>(seq_len) * q_cols,
                "captured FP16 request-batch attention request=" +
                std::to_string(request)));
    }

    /*
     * The second launch grows each physical cache bank beyond the length that
     * existed when the graph was captured. No host metadata or launch shape is
     * refreshed here; resident gather and FA2 must observe the new device count
     * while preserving the max-sequence request stride.
     */
    ASSERT_TRUE(upload_graph_block(
        q_host_second,
        k_fp16_second,
        v_fp16_second));
    ASSERT_TRUE(graph->launch());
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(kv_cache->get_cached_tokens(0, 0), 2 * seq_len);
    EXPECT_EQ(kv_cache->get_cached_tokens(0, 1), 2 * seq_len);

    ASSERT_TRUE(append_reference_block(k_fp16_second, v_fp16_second));
    ASSERT_TRUE(compute_reference_outputs(q_host_second, 2 * seq_len, expected));

    ASSERT_EQ(cudaMemcpyAsync(
                  actual.data(), batch_output->gpu_data_ptr(),
                  q_elements * sizeof(float), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    for (int request = 0; request < batch_size; ++request)
    {
        const size_t request_offset =
            static_cast<size_t>(request) * seq_len * q_cols;
        EXPECT_TRUE(expectBitwiseEqualFP32Rows(
            actual.data() + request_offset,
            expected.data() + request_offset,
            static_cast<size_t>(seq_len) * q_cols,
            "captured growing FP16 request-batch attention request=" +
                std::to_string(request)));
    }

    /*
     * Production keeps the instantiated prefill graph across request resets.
     * Clear only logical cache state, then rebuild the same two distinct blocks
     * through the unchanged graph. This catches stale converted-shadow
     * metadata, graph nodes that retain a pre-reset sequence head, and gathers
     * that accidentally publish only the current append block.
     */
    ASSERT_TRUE(kv_cache->resetRequestState(
        IKVCache::StateResetContext::testReinitialization(stream)));
    EXPECT_EQ(kv_cache->get_cached_tokens(0, 0), 0);
    EXPECT_EQ(kv_cache->get_cached_tokens(0, 1), 0);
    ASSERT_TRUE(upload_graph_block(q_host, k_fp16, v_fp16));
    ASSERT_TRUE(graph->launch());
    ASSERT_TRUE(upload_graph_block(
        q_host_second,
        k_fp16_second,
        v_fp16_second));
    ASSERT_TRUE(graph->launch());
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(kv_cache->get_cached_tokens(0, 0), 2 * seq_len);
    EXPECT_EQ(kv_cache->get_cached_tokens(0, 1), 2 * seq_len);

    ASSERT_EQ(cudaMemcpyAsync(
                  actual.data(), batch_output->gpu_data_ptr(),
                  q_elements * sizeof(float), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    for (int request = 0; request < batch_size; ++request)
    {
        const size_t request_offset =
            static_cast<size_t>(request) * seq_len * q_cols;
        EXPECT_TRUE(expectBitwiseEqualFP32Rows(
            actual.data() + request_offset,
            expected.data() + request_offset,
            static_cast<size_t>(seq_len) * q_cols,
            "post-clear captured growing FP16 request-batch attention request=" +
                std::to_string(request)));
    }

    graph.reset();
    cudaStreamDestroy(stream);
}

/**
 * @brief Prove the maximum small CUDA request batch remains serial-row exact.
 *
 * The captured request-batch path has a distinct device-parameter publisher
 * from ordinary single-request grouped verification.  That publisher used to
 * reject more than four total rows even though the public attention contract,
 * graph workspace, and grouped kernel all support sixteen.  Two requests with
 * eight rows each exercise the exact upper boundary and force the implementation
 * to preserve one live device-owned cache count per independent request.
 *
 * The graph is captured once and replayed after a second, distinct K/V block
 * grows both request-local rings from eight rows to sixteen. FP32, FP16, BF16,
 * and Q8_1 source caches all enter the real converted FP16 RoPE-on-read path
 * consumed by CUDA grouped attention. Every output row is compared byte for
 * byte with the production CUDA M=1 decode kernel over the same converted
 * request-local prefix.
 */
TEST_F(
    Test__CUDAFlashAttentionParity,
    CapturedGrowingMaximumSmallRequestBatchAllStandardKVFormatsMatchesSerialDecodeRows)
{
    SKIP_IF_NO_CUDA();

    constexpr int request_count = 2;
    constexpr int query_rows = 8;
    constexpr int n_heads = 4;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 64;
    constexpr float rope_theta = 10000000.0f;
    constexpr float partial_rotary_factor = 0.25f;
    constexpr std::array<ActivationPrecision, 4> formats = {
        ActivationPrecision::FP32,
        ActivationPrecision::FP16,
        ActivationPrecision::BF16,
        ActivationPrecision::Q8_1,
    };
    static_assert(
        request_count * query_rows ==
            attention::kMaxGroupedVerifierAttentionRows,
        "The regression must exercise the grouped request-row capacity exactly");

    const size_t q_cols = static_cast<size_t>(n_heads) * head_dim;
    const size_t kv_cols = static_cast<size_t>(n_kv_heads) * head_dim;
    const size_t request_q_elements = static_cast<size_t>(query_rows) * q_cols;
    const size_t request_kv_elements = static_cast<size_t>(query_rows) * kv_cols;
    const size_t q_elements =
        static_cast<size_t>(request_count) * request_q_elements;
    const size_t kv_elements =
        static_cast<size_t>(request_count) * request_kv_elements;

    std::vector<float> q_first = randomFP32(q_elements);
    std::vector<float> k_first = randomFP32(kv_elements);
    std::vector<float> v_first = randomFP32(kv_elements);
    std::vector<float> q_second = randomFP32(q_elements);
    std::vector<float> k_second = randomFP32(kv_elements);
    std::vector<float> v_second = randomFP32(kv_elements);
    for (int request = 0; request < request_count; ++request)
    {
        const size_t begin =
            static_cast<size_t>(request) * request_kv_elements;
        for (size_t element = 0; element < request_kv_elements; ++element)
        {
            /*
             * Large request and replay offsets make request-zero substitution,
             * stale suffix reuse, and an unchanged graph input visible even
             * after a lossy cache quantizer.
             */
            k_first[begin + element] += 0.25f * request;
            v_first[begin + element] -= 0.35f * request;
            k_second[begin + element] += 1.5f + 0.45f * request;
            v_second[begin + element] -= 1.75f + 0.55f * request;
        }
    }

    auto makeFP32 =
        [](const std::vector<float> &values, size_t rows, size_t cols)
        -> std::shared_ptr<TensorBase>
    {
        auto tensor =
            std::make_shared<FP32Tensor>(std::vector<size_t>{rows, cols});
        std::copy(values.begin(), values.end(), tensor->mutable_data());
        return tensor;
    };
    auto makeNativeKV =
        [](const std::vector<float> &values,
           size_t rows,
           size_t cols,
           ActivationPrecision precision) -> std::shared_ptr<TensorBase>
    {
        const std::vector<size_t> shape{rows, cols};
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
            for (size_t index = 0; index < values.size(); ++index)
            {
                fp16[index] = fp32_to_fp16(values[index]);
            }
            return std::make_shared<FP16Tensor>(shape, fp16);
        }
        case ActivationPrecision::BF16:
        {
            auto tensor = std::make_shared<BF16Tensor>(shape);
            tensor->from_fp32(values.data(), values.size());
            return tensor;
        }
        case ActivationPrecision::Q8_1:
        {
            // Q8_1 cache selection uses the AQ8 ring publisher, whose source
            // contract is FP32. The cache, not the projection fixture, owns
            // quantization and its request-local calibration anchor.
            auto tensor = std::make_shared<FP32Tensor>(shape);
            std::copy(values.begin(), values.end(), tensor->mutable_data());
            return tensor;
        }
        default:
            return nullptr;
        }
    };

    auto &transfer = TransferEngine::instance();
    for (const ActivationPrecision format : formats)
    {
        SCOPED_TRACE(
            "cache_precision=" +
            std::to_string(static_cast<int>(format)));

        auto q_tensor = makeFP32(
            q_first, request_count * query_rows, q_cols);
        auto k_tensor = makeNativeKV(
            k_first, request_count * query_rows, kv_cols, format);
        auto v_tensor = makeNativeKV(
            v_first, request_count * query_rows, kv_cols, format);
        auto k_second_tensor = makeNativeKV(
            k_second, request_count * query_rows, kv_cols, format);
        auto v_second_tensor = makeNativeKV(
            v_second, request_count * query_rows, kv_cols, format);
        auto grouped_output = std::make_shared<FP32Tensor>(
            std::vector<size_t>{
                static_cast<size_t>(request_count * query_rows), q_cols});
        auto serial_output = std::make_shared<FP32Tensor>(
            std::vector<size_t>{1, q_cols});
        ASSERT_NE(k_tensor, nullptr);
        ASSERT_NE(v_tensor, nullptr);
        ASSERT_NE(k_second_tensor, nullptr);
        ASSERT_NE(v_second_tensor, nullptr);

        cudaStream_t stream = nullptr;
        ASSERT_EQ(
            cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
        ASSERT_TRUE(
            transfer.uploadFull(q_tensor.get(), gpu_device_, stream).success);
        ASSERT_TRUE(
            transfer.uploadFull(k_tensor.get(), gpu_device_, stream).success);
        ASSERT_TRUE(
            transfer.uploadFull(v_tensor.get(), gpu_device_, stream).success);
        ASSERT_TRUE(
            transfer.uploadFull(
                k_second_tensor.get(), gpu_device_, stream)
                .success);
        ASSERT_TRUE(
            transfer.uploadFull(
                v_second_tensor.get(), gpu_device_, stream)
                .success);
        ASSERT_TRUE(
            transfer.uploadFull(
                grouped_output.get(), gpu_device_, stream)
                .success);
        ASSERT_TRUE(
            transfer.uploadFull(serial_output.get(), gpu_device_, stream)
                .success);

        llaminar::v2::kernels::KVCacheConfig cache_config;
        cache_config.precision = format;
        cache_config.device = gpu_device_;
        cache_config.num_layers = 1;
        cache_config.batch_size = request_count;
        cache_config.max_seq_len = 2 * query_rows + 8;
        cache_config.n_kv_heads = n_kv_heads;
        cache_config.head_dim = head_dim;

        auto production_cache =
            llaminar::v2::kernels::KernelFactory::createKVCache(cache_config);
        ASSERT_NE(production_cache, nullptr);
        auto production_cache_workspace = bindKVCacheWorkspace(
            *production_cache,
            2 * query_rows,
            request_count,
            head_dim);
        ASSERT_NE(production_cache_workspace, nullptr);

        KVCacheAppendStage append_stage({
            .device_id = gpu_device_,
            .K = k_tensor.get(),
            .V = v_tensor.get(),
            .kv_cache = production_cache.get(),
            .layer_idx = 0,
            .seq_idx = 0,
            .num_tokens = request_count * query_rows,
            .batch_size = request_count,
            .seq_len = query_rows,
            .head_dim = head_dim,
        });
        AttentionComputeStage attention_stage({
            .device_id = gpu_device_,
            .mpi_ctx = &mpi_ctx_,
            .Q = q_tensor.get(),
            .K = k_tensor.get(),
            .V = v_tensor.get(),
            .output = grouped_output.get(),
            .batch_size = request_count,
            .seq_len = query_rows,
            .kv_len = query_rows,
            .n_heads = n_heads,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .head_start = 0,
            .gqa_n_rep = n_heads / n_kv_heads,
            .causal = true,
            .auto_detect_mode = true,
            .execution_policy = {
                .key_cache = {
                    .encoding = attention::AttentionKeyCacheEncoding::
                        PreRotaryDeviceTransform,
                    .rope_theta = rope_theta,
                    .partial_rotary_factor = partial_rotary_factor,
                },
            },
            .kv_cache = production_cache.get(),
            .layer_idx = 0,
        });
        append_stage.setGPUStream(stream);
        attention_stage.setGPUStream(stream);

        const WorkspaceRequirements attention_requirements =
            attention_stage.getWorkspaceRequirements(
                request_count * query_rows, n_heads, head_dim);
        DeviceWorkspaceManager attention_workspace(
            gpu_device_,
            attention_requirements.total_bytes_with_alignment() + 4096);
        ASSERT_TRUE(attention_workspace.allocate(attention_requirements));
        attention_stage.bindWorkspace(&attention_workspace);
        append_stage.updateDynamicParams(/*pos_offset=*/0, query_rows);
        attention_stage.updateDynamicParams(/*pos_offset=*/0, query_rows);
        ASSERT_TRUE(append_stage.prepareGraphLaunch(nullptr, stream));
        ASSERT_TRUE(attention_stage.prepareGraphLaunch(nullptr, stream));
        TransferEngine::requireDeviceInput(k_tensor.get(), gpu_device_, stream);
        TransferEngine::requireDeviceInput(v_tensor.get(), gpu_device_, stream);
        TransferEngine::requireDeviceInput(q_tensor.get(), gpu_device_, stream);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        auto graph = std::make_unique<CUDAGraphCapture>(stream, cuda_ordinal_);
        {
            // End capture before unwinding tensors if a stage rejects a
            // missing producer edge. Preserve the first error, not a later
            // source-retirement failure caused by an abandoned native capture.
            ScopedBackendGraphCapture capture(*graph, "small request-batch attention");
            ASSERT_TRUE(capture.begin());
            const bool capture_ok =
                append_stage.execute(nullptr) &&
                attention_stage.execute(nullptr);
            capture.finish();
            ASSERT_TRUE(capture_ok);
        }
        ASSERT_TRUE(graph->instantiate());
        ASSERT_TRUE(graph->launch());
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_EQ(
            production_cache->get_cached_tokens(0, 0), query_rows);
        EXPECT_EQ(
            production_cache->get_cached_tokens(0, 1), query_rows);

        /*
         * The eager cache is an oracle only for cache conversion. Attention
         * arithmetic remains entirely same-backend: every expected row is
         * produced by the ordinary CUDA M=1 decode kernel.
         */
        auto reference_cache =
            llaminar::v2::kernels::KernelFactory::createKVCache(cache_config);
        ASSERT_NE(reference_cache, nullptr);
        auto reference_cache_workspace = bindKVCacheWorkspace(
            *reference_cache,
            2 * query_rows,
            request_count,
            head_dim);
        ASSERT_NE(reference_cache_workspace, nullptr);

        auto appendReferenceBlock =
            [&](const std::vector<float> &k_values,
                const std::vector<float> &v_values)
        {
            for (int request = 0; request < request_count; ++request)
            {
                const size_t begin =
                    static_cast<size_t>(request) * request_kv_elements;
                const auto k_begin =
                    k_values.begin() + static_cast<std::ptrdiff_t>(begin);
                const auto v_begin =
                    v_values.begin() + static_cast<std::ptrdiff_t>(begin);
                std::vector<float> request_k(
                    k_begin,
                    k_begin +
                        static_cast<std::ptrdiff_t>(request_kv_elements));
                std::vector<float> request_v(
                    v_begin,
                    v_begin +
                        static_cast<std::ptrdiff_t>(request_kv_elements));
                auto request_k_tensor = makeNativeKV(
                    request_k, query_rows, kv_cols, format);
                auto request_v_tensor = makeNativeKV(
                    request_v, query_rows, kv_cols, format);
                ASSERT_NE(request_k_tensor, nullptr);
                ASSERT_NE(request_v_tensor, nullptr);
                ASSERT_TRUE(
                    transfer.uploadFull(
                        request_k_tensor.get(), gpu_device_, stream)
                        .success);
                ASSERT_TRUE(
                    transfer.uploadFull(
                        request_v_tensor.get(), gpu_device_, stream)
                        .success);
                ASSERT_TRUE(reference_cache->appendWithStream(
                    0,
                    request,
                    request_k_tensor.get(),
                    request_v_tensor.get(),
                    query_rows,
                    stream));
            }
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        };
        appendReferenceBlock(k_first, v_first);

        llaminar2::cuda::CUDAFlashAttentionKernelT<
            ActivationPrecision::FP32>
            serial_kernel(cuda_ordinal_);
        serial_kernel.setGPUStream(stream);
        const WorkspaceRequirements serial_requirements =
            serial_kernel.getWorkspaceRequirements(
                /*m=*/1, n_heads, head_dim);
        DeviceWorkspaceManager serial_workspace(
            gpu_device_,
            serial_requirements.total_bytes_with_alignment() + 4096);
        ASSERT_TRUE(serial_workspace.allocate(serial_requirements));
        serial_kernel.bindWorkspace(&serial_workspace);

        IKVCache::KVReadParams reference_read;
        reference_read.rope_theta = rope_theta;
        reference_read.position_start = 0;
        reference_read.n_kv_heads = n_kv_heads;
        reference_read.head_dim = head_dim;
        reference_read.rope_dim =
            static_cast<int>(partial_rotary_factor * head_dim);
        reference_read.gpu_stream = stream;

        auto expectSerialRows =
            [&](const std::vector<float> &q_values,
                int completed_blocks,
                const std::string &phase)
        {
            std::vector<float> actual(q_elements, 0.0f);
            ASSERT_EQ(
                cudaMemcpyAsync(
                    actual.data(),
                    grouped_output->gpu_data_ptr(),
                    q_elements * sizeof(float),
                    cudaMemcpyDeviceToHost,
                    stream),
                cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

            for (int request = 0; request < request_count; ++request)
            {
                ITensor *converted_k = nullptr;
                ITensor *converted_v = nullptr;
                ASSERT_TRUE(reference_cache->get_kv_batched_converted_device_view(
                    0,
                    request,
                    1,
                    ActivationPrecision::FP16,
                    &converted_k,
                    &converted_v,
                    reference_read));
                ASSERT_EQ(
                    reference_cache->get_cached_tokens(0, request),
                    (completed_blocks + 1) * query_rows);
                ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

                for (int row = 0; row < query_rows; ++row)
                {
                    const int visible_rows =
                        completed_blocks * query_rows + row + 1;
                    const size_t q_begin =
                        static_cast<size_t>(request) *
                            request_q_elements +
                        static_cast<size_t>(row) * q_cols;
                    auto q_single = makeFP32(
                        std::vector<float>(
                            q_values.begin() +
                                static_cast<std::ptrdiff_t>(q_begin),
                            q_values.begin() +
                                static_cast<std::ptrdiff_t>(
                                    q_begin + q_cols)),
                        /*rows=*/1,
                        q_cols);
                    ASSERT_TRUE(
                        transfer.uploadFull(
                            q_single.get(), gpu_device_, stream)
                            .success);

                    GpuTensorView k_prefix(
                        converted_k->gpu_data_ptr(),
                        visible_rows,
                        kv_cols,
                        TensorType::FP16,
                        gpu_device_);
                    GpuTensorView v_prefix(
                        converted_v->gpu_data_ptr(),
                        visible_rows,
                        kv_cols,
                        TensorType::FP16,
                        gpu_device_);
                    ASSERT_TRUE(serial_kernel.prepareDynamicAttnParams(
                        visible_rows,
                        visible_rows - 1,
                        /*query_rows=*/1,
                        stream));
                    ASSERT_TRUE(serial_kernel.compute_tensor(
                        q_single.get(),
                        &k_prefix,
                        &v_prefix,
                        serial_output.get(),
                        /*batch_size=*/1,
                        /*seq_len=*/1,
                        visible_rows,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        /*causal=*/true,
                        /*window_size=*/-1,
                        /*workspace_scores=*/nullptr,
                        /*workspace_mask=*/nullptr,
                        &mpi_ctx_,
                        cuda_ordinal_,
                        /*head_start=*/0,
                        /*local_n_heads=*/n_heads,
                        /*local_n_kv_heads=*/n_kv_heads,
                        /*gqa_n_rep=*/n_heads / n_kv_heads));

                    std::vector<float> expected(q_cols, 0.0f);
                    ASSERT_EQ(
                        cudaMemcpyAsync(
                            expected.data(),
                            serial_output->gpu_data_ptr(),
                            q_cols * sizeof(float),
                            cudaMemcpyDeviceToHost,
                            stream),
                        cudaSuccess);
                    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
                    EXPECT_TRUE(expectBitwiseEqualFP32Rows(
                        actual.data() + q_begin,
                        expected.data(),
                        q_cols,
                        phase +
                            " format=" +
                            std::to_string(static_cast<int>(format)) +
                            " request=" + std::to_string(request) +
                            " row=" + std::to_string(row)));
                }
            }
        };

        expectSerialRows(
            q_first,
            /*completed_blocks=*/0,
            "captured initial CUDA request batch");

        /*
         * Graph nodes retain the original tensor addresses. Replace only the
         * bytes at those addresses, then replay without host-side attention or
         * cache metadata updates. This is the production device-owned lifetime.
         */
        ASSERT_EQ(
            cudaMemcpyAsync(
                q_tensor->gpu_data_ptr(),
                q_second.data(),
                q_elements * sizeof(float),
                cudaMemcpyHostToDevice,
                stream),
            cudaSuccess);
        ASSERT_EQ(
            cudaMemcpyAsync(
                k_tensor->gpu_data_ptr(),
                k_second_tensor->gpu_data_ptr(),
                k_tensor->size_bytes(),
                cudaMemcpyDeviceToDevice,
                stream),
            cudaSuccess);
        ASSERT_EQ(
            cudaMemcpyAsync(
                v_tensor->gpu_data_ptr(),
                v_second_tensor->gpu_data_ptr(),
                v_tensor->size_bytes(),
                cudaMemcpyDeviceToDevice,
                stream),
            cudaSuccess);
        ASSERT_TRUE(graph->launch());
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_EQ(
            production_cache->get_cached_tokens(0, 0), 2 * query_rows);
        EXPECT_EQ(
            production_cache->get_cached_tokens(0, 1), 2 * query_rows);

        appendReferenceBlock(k_second, v_second);
        expectSerialRows(
            q_second,
            /*completed_blocks=*/1,
            "captured grown CUDA request batch");

        graph.reset();
        ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    }
}

/**
 * @brief Prove captured unequal-length request decode is byte-identical to M=1.
 *
 * Independent requests do not share a logical KV length.  The production cache
 * gather emits fixed-stride request banks, while the grouped flash-decode kernel
 * must read one canonical device count per bank.  Lengths 37 and 19 deliberately
 * select two and one scalar decode splits respectively, so byte equality proves
 * both request-bank addressing and row-local split/reduction policy.
 */
TEST_F(Test__CUDAFlashAttentionParity, CapturedVariableLengthRequestBatchFP16DecodeMatchesSerialByteExact)
{
    SKIP_IF_NO_CUDA();

    constexpr int request_count = 2;
    constexpr int query_rows = 1;
    constexpr std::array<int, request_count> kv_lens = {37, 19};
    constexpr int max_kv_len = kv_lens[0];
    constexpr int n_heads = 4;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 64;
    const size_t q_cols = static_cast<size_t>(n_heads) * head_dim;
    const size_t kv_cols = static_cast<size_t>(n_kv_heads) * head_dim;
    const size_t q_elements = static_cast<size_t>(request_count) * q_cols;

    auto q_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(request_count), q_cols},
        DeviceId::cpu());
    auto grouped_output = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(request_count), q_cols},
        DeviceId::cpu());
    auto serial_output = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(request_count), q_cols},
        DeviceId::cpu());
    const std::vector<float> q_host = randomFP32(q_elements);
    std::copy(q_host.begin(), q_host.end(), q_tensor->mutable_data());

    std::array<std::unique_ptr<FP16Tensor>, request_count> k_by_request;
    std::array<std::unique_ptr<FP16Tensor>, request_count> v_by_request;
    for (int request = 0; request < request_count; ++request)
    {
        const size_t elements =
            static_cast<size_t>(kv_lens[request]) * kv_cols;
        std::vector<float> k_source = randomFP32(elements);
        std::vector<float> v_source = randomFP32(elements);
        std::vector<uint16_t> k_fp16(elements);
        std::vector<uint16_t> v_fp16(elements);
        for (size_t i = 0; i < elements; ++i)
        {
            /*
             * A deterministic request offset makes accidental sequence-zero
             * reuse obvious even when the random streams contain close values.
             */
            k_fp16[i] = fp32_to_fp16(
                k_source[i] + static_cast<float>(request) * 0.375f);
            v_fp16[i] = fp32_to_fp16(
                v_source[i] - static_cast<float>(request) * 0.625f);
        }
        k_by_request[request] = std::make_unique<FP16Tensor>(
            std::vector<size_t>{static_cast<size_t>(kv_lens[request]), kv_cols},
            k_fp16);
        v_by_request[request] = std::make_unique<FP16Tensor>(
            std::vector<size_t>{static_cast<size_t>(kv_lens[request]), kv_cols},
            v_fp16);
    }

    cudaStream_t stream = nullptr;
    ASSERT_EQ(
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
        cudaSuccess);
    auto &transfer = TransferEngine::instance();
    ASSERT_TRUE(transfer.uploadFull(q_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(grouped_output.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(serial_output.get(), gpu_device_, stream).success);
    for (int request = 0; request < request_count; ++request)
    {
        ASSERT_TRUE(
            transfer.uploadFull(k_by_request[request].get(), gpu_device_, stream)
                .success);
        ASSERT_TRUE(
            transfer.uploadFull(v_by_request[request].get(), gpu_device_, stream)
                .success);
    }

    llaminar::v2::kernels::KVCacheConfig cache_config;
    cache_config.precision = ActivationPrecision::FP16;
    cache_config.device = gpu_device_;
    cache_config.num_layers = 1;
    cache_config.batch_size = request_count;
    cache_config.max_seq_len = max_kv_len + 8;
    cache_config.n_kv_heads = n_kv_heads;
    cache_config.head_dim = head_dim;
    auto kv_cache =
        llaminar::v2::kernels::KernelFactory::createKVCache(cache_config);
    ASSERT_NE(kv_cache, nullptr);
    auto cache_workspace = bindKVCacheWorkspace(
        *kv_cache,
        max_kv_len,
        request_count,
        head_dim);
    ASSERT_NE(cache_workspace, nullptr);

    for (int request = 0; request < request_count; ++request)
    {
        ASSERT_TRUE(kv_cache->appendWithStream(
            /*layer=*/0,
            request,
            k_by_request[request].get(),
            v_by_request[request].get(),
            kv_lens[request],
            stream));
    }
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    for (int request = 0; request < request_count; ++request)
    {
        ASSERT_EQ(kv_cache->get_cached_tokens(/*layer=*/0, request),
                  kv_lens[request]);
    }

    /*
     * K/V fields satisfy the stage's declarative inputs, but the bound cache
     * makes the captured production gather authoritative.  The supplied tensor
     * is intentionally only request zero's variable-length allocation: treating
     * it as a contiguous batch would therefore fail this test immediately.
     */
    AttentionComputeStage attention_stage({
        .device_id = gpu_device_,
        .mpi_ctx = &mpi_ctx_,
        .Q = q_tensor.get(),
        .K = k_by_request[0].get(),
        .V = v_by_request[0].get(),
        .output = grouped_output.get(),
        .batch_size = request_count,
        .seq_len = query_rows,
        .kv_len = max_kv_len,
        .n_heads = n_heads,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim,
        .causal = true,
        .auto_detect_mode = true,
        .kv_cache = kv_cache.get(),
        .layer_idx = 0,
    });
    attention_stage.setGPUStream(stream);
    const WorkspaceRequirements attention_requirements =
        attention_stage.getWorkspaceRequirements(
            /*m=*/request_count * query_rows,
            /*n=*/n_heads,
            /*k=*/head_dim);
    DeviceWorkspaceManager attention_workspace(
        gpu_device_,
        attention_requirements.total_bytes_with_alignment() + 4096);
    ASSERT_TRUE(attention_workspace.allocate(attention_requirements));
    attention_stage.bindWorkspace(&attention_workspace);

    /*
     * Host position is fixed launch geometry only.  The captured grouped path
     * must derive the two live lengths from cache-owned device metadata.
     */
    attention_stage.updateDynamicParams(
        /*pos_offset=*/max_kv_len - query_rows,
        query_rows);
    ASSERT_TRUE(attention_stage.prepareGraphLaunch(nullptr, stream));
    TransferEngine::requireDeviceInput(q_tensor.get(), gpu_device_, stream);
    TransferEngine::requireDeviceInput(k_by_request[0].get(), gpu_device_, stream);
    TransferEngine::requireDeviceInput(v_by_request[0].get(), gpu_device_, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    auto graph = std::make_unique<CUDAGraphCapture>(stream, cuda_ordinal_);
    {
        ScopedBackendGraphCapture capture(*graph, "variable request-batch attention");
        ASSERT_TRUE(capture.begin());
        const bool capture_ok = attention_stage.execute(nullptr);
        capture.finish();
        ASSERT_TRUE(capture_ok);
    }
    ASSERT_TRUE(graph->instantiate());
    ASSERT_TRUE(graph->launch());
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32>
        serial_kernel(cuda_ordinal_);
    serial_kernel.setGPUStream(stream);
    const WorkspaceRequirements serial_requirements =
        serial_kernel.getWorkspaceRequirements(
            /*m=*/1,
            /*n=*/n_heads,
            /*k=*/head_dim);
    DeviceWorkspaceManager serial_workspace(
        gpu_device_,
        serial_requirements.total_bytes_with_alignment() + 4096);
    ASSERT_TRUE(serial_workspace.allocate(serial_requirements));
    serial_kernel.bindWorkspace(&serial_workspace);

    auto *q_device = static_cast<float *>(q_tensor->gpu_data_ptr());
    auto *serial_device =
        static_cast<float *>(serial_output->gpu_data_ptr());
    ASSERT_NE(q_device, nullptr);
    ASSERT_NE(serial_device, nullptr);
    for (int request = 0; request < request_count; ++request)
    {
        GpuTensorView q_view(
            q_device + static_cast<size_t>(request) * q_cols,
            /*rows=*/1,
            q_cols,
            TensorType::FP32,
            gpu_device_);
        GpuTensorView output_view(
            serial_device + static_cast<size_t>(request) * q_cols,
            /*rows=*/1,
            q_cols,
            TensorType::FP32,
            gpu_device_);

        ASSERT_TRUE(serial_kernel.prepareDynamicAttnParams(
            kv_lens[request],
            kv_lens[request] - 1,
            /*query_rows=*/1,
            stream));
        ASSERT_TRUE(serial_kernel.compute_tensor(
            &q_view,
            k_by_request[request].get(),
            v_by_request[request].get(),
            &output_view,
            /*batch_size=*/1,
            /*seq_len=*/1,
            kv_lens[request],
            n_heads,
            n_kv_heads,
            head_dim,
            /*causal=*/true,
            /*window_size=*/-1,
            /*workspace_scores=*/nullptr,
            /*workspace_mask=*/nullptr,
            &mpi_ctx_,
            cuda_ordinal_,
            /*head_start=*/0,
            /*local_n_heads=*/n_heads,
            /*local_n_kv_heads=*/n_kv_heads,
            /*gqa_n_rep=*/n_heads / n_kv_heads));
    }
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::vector<float> actual(q_elements);
    std::vector<float> expected(q_elements);
    ASSERT_EQ(
        cudaMemcpyAsync(
            actual.data(),
            grouped_output->gpu_data_ptr(),
            q_elements * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream),
        cudaSuccess);
    ASSERT_EQ(
        cudaMemcpyAsync(
            expected.data(),
            serial_output->gpu_data_ptr(),
            q_elements * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream),
        cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    for (int request = 0; request < request_count; ++request)
    {
        const size_t offset = static_cast<size_t>(request) * q_cols;
        EXPECT_TRUE(expectBitwiseEqualFP32Rows(
            actual.data() + offset,
            expected.data() + offset,
            q_cols,
            "captured variable-length FP16 request decode request=" +
                std::to_string(request)));
    }

    graph.reset();
    cudaStreamDestroy(stream);
}

TEST_F(Test__CUDAFlashAttentionParity, AttentionStageAppendHandoff_ConvertsGpuFP32IntoFP16Cache_Qwen35FullAttentionShortDecodeShape)
{
    SKIP_IF_NO_CUDA();

    /**
     * Production dense decode computes K/V projection rows as FP32 device
     * tensors, then appends them into the configured KV cache precision.  This
     * regression keeps the source tensors GPU-resident FP32 and verifies that
     * the CUDA append path performs device-side FP32->FP16 conversion before
     * AttentionComputeStage reads the cache.
     */
    constexpr int history_len = 9;
    constexpr int seq_len = 1;
    constexpr int kv_len = history_len + seq_len;
    constexpr int n_heads = 16;
    constexpr int n_kv_heads = 4;
    constexpr int head_dim = 256;
    const size_t q_size = static_cast<size_t>(n_heads) * head_dim;
    const size_t kv_cols = static_cast<size_t>(n_kv_heads) * head_dim;
    const size_t history_size = static_cast<size_t>(history_len) * kv_cols;
    const size_t current_size = static_cast<size_t>(seq_len) * kv_cols;
    const size_t kv_size = static_cast<size_t>(kv_len) * kv_cols;

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);
    for (float &value : Q_data)
        value *= 2.0f;
    for (float &value : K_data)
        value *= 2.0f;

    std::vector<float> K_rounded(kv_size);
    std::vector<float> V_rounded(kv_size);
    for (size_t i = 0; i < kv_size; ++i)
    {
        K_rounded[i] = fp16_to_fp32(fp32_to_fp16(K_data[i]));
        V_rounded[i] = fp16_to_fp32(fp32_to_fp16(V_data[i]));
    }

    std::vector<float> cpu_output(q_size, 0.0f);
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    ASSERT_TRUE(cpu_kernel.compute_decode(
        Q_data.data(), K_rounded.data(), V_rounded.data(), cpu_output.data(),
        1, kv_len,
        n_heads, n_kv_heads, head_dim,
        true, kv_len - 1));

    auto q_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, q_size},
        DeviceId::cpu());
    auto history_k_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(history_len), kv_cols},
        DeviceId::cpu());
    auto history_v_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(history_len), kv_cols},
        DeviceId::cpu());
    auto current_k_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, kv_cols},
        DeviceId::cpu());
    auto current_v_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, kv_cols},
        DeviceId::cpu());
    auto out_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, q_size},
        DeviceId::cpu());

    std::copy(Q_data.begin(), Q_data.end(), q_tensor->mutable_data());
    std::copy(K_data.begin(), K_data.begin() + static_cast<std::ptrdiff_t>(history_size),
              history_k_tensor->mutable_data());
    std::copy(V_data.begin(), V_data.begin() + static_cast<std::ptrdiff_t>(history_size),
              history_v_tensor->mutable_data());
    std::copy(K_data.begin() + static_cast<std::ptrdiff_t>(history_size),
              K_data.begin() + static_cast<std::ptrdiff_t>(history_size + current_size),
              current_k_tensor->mutable_data());
    std::copy(V_data.begin() + static_cast<std::ptrdiff_t>(history_size),
              V_data.begin() + static_cast<std::ptrdiff_t>(history_size + current_size),
              current_v_tensor->mutable_data());

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);

    auto &transfer = TransferEngine::instance();
    ASSERT_TRUE(transfer.uploadFull(q_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(history_k_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(history_v_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(current_k_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(current_v_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(out_tensor.get(), gpu_device_, stream).success);

    llaminar::v2::kernels::KVCacheConfig config;
    config.precision = ActivationPrecision::FP16;
    config.device = gpu_device_;
    config.num_layers = 1;
    config.batch_size = 1;
    config.max_seq_len = kv_len + 8;
    config.n_kv_heads = n_kv_heads;
    config.head_dim = head_dim;
    auto kv_cache = llaminar::v2::kernels::KernelFactory::createKVCache(config);
    ASSERT_NE(kv_cache, nullptr);
    auto kv_workspace =
        bindKVCacheWorkspace(*kv_cache, kv_len, /*batch_size=*/1, head_dim);
    ASSERT_NE(kv_workspace, nullptr);
    ASSERT_TRUE(kv_cache->appendWithStream(
        0, 0, history_k_tensor.get(), history_v_tensor.get(), history_len, stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(kv_cache->get_cached_tokens(0, 0), history_len);

    KVCacheAppendStage::Params append_params;
    append_params.device_id = gpu_device_;
    append_params.K = current_k_tensor.get();
    append_params.V = current_v_tensor.get();
    append_params.kv_cache = kv_cache.get();
    append_params.layer_idx = 0;
    append_params.seq_idx = 0;
    append_params.num_tokens = seq_len;
    append_params.batch_size = 1;
    append_params.seq_len = seq_len;
    append_params.head_dim = head_dim;

    AttentionComputeStage::Params attn_params;
    attn_params.device_id = gpu_device_;
    attn_params.Q = q_tensor.get();
    attn_params.K = current_k_tensor.get();
    attn_params.V = current_v_tensor.get();
    attn_params.output = out_tensor.get();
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
    attn_params.mpi_ctx = &mpi_ctx_;

    KVCacheAppendStage append_stage(append_params);
    AttentionComputeStage attn_stage(attn_params);
    append_stage.setGPUStream(stream);
    attn_stage.setGPUStream(stream);

    const WorkspaceRequirements attn_reqs =
        attn_stage.getWorkspaceRequirements(/*m=*/1, /*n=*/n_heads, /*k=*/head_dim);
    DeviceWorkspaceManager attn_workspace(
        gpu_device_, attn_reqs.total_bytes_with_alignment() + 4096);
    ASSERT_TRUE(attn_workspace.allocate(attn_reqs));
    attn_stage.bindWorkspace(&attn_workspace);

    append_stage.updateDynamicParams(/*pos_offset=*/history_len, seq_len);
    attn_stage.updateDynamicParams(/*pos_offset=*/history_len, seq_len);
    ASSERT_TRUE(append_stage.execute(nullptr));
    ASSERT_TRUE(attn_stage.execute(nullptr));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(kv_cache->get_cached_tokens(0, 0), kv_len);

    std::vector<float> cuda_output(q_size, 0.0f);
    ASSERT_EQ(cudaMemcpyAsync(cuda_output.data(), out_tensor->gpu_data_ptr(),
                              q_size * sizeof(float), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    cudaStreamDestroy(stream);

    const double cosine = cosineSimilarity(cuda_output.data(), cpu_output.data(), q_size);
    const double l2_error = relativeL2Error(cuda_output.data(), cpu_output.data(), q_size);
    const double max_error = maxAbsError(cuda_output.data(), cpu_output.data(), q_size);
    printComparisonStats("AttentionStage FP32 append into FP16 cache Qwen3.5 full-attention short decode",
                         cosine, l2_error, max_error, q_size);
    EXPECT_GE(cosine, 0.999999)
        << "GPU-resident FP32 K/V must be converted before entering the FP16 cache";
    EXPECT_LE(l2_error, 1e-5)
        << "FP32 append into FP16 cache relative L2 too high";
}

TEST_F(Test__CUDAFlashAttentionParity, AttentionStageAppendHandoff_RealQwen35Layer3FP32IntoFP16Cache)
{
    SKIP_IF_NO_CUDA();

#if !LLAMINAR_CUDA_ATTENTION_PARITY_HAS_CNPY
    GTEST_SKIP() << "cnpy unavailable; Qwen3.5 real-snapshot replay disabled";
#else
    /**
     * This is the kernel-sized reproducer for Qwen3.5-4B decode parity.  The
     * first production divergence appears at layer 3, the first full-attention
     * layer, even though Q/K/V projection and RoPE snapshots are already close
     * to PyTorch.  We replay the exact PyTorch Q/K/V tensors through the same
     * append-stage -> device-owned cache-count -> attention-stage handoff used
     * by decode, with FP32 source tensors and an FP16 KV cache.
     */
    const std::filesystem::path snapshot_dir = "pytorch_qwen35_4b_snapshots";
    const std::filesystem::path history_k_path = snapshot_dir / "layer3_K_ROPE.npy";
    const std::filesystem::path history_v_path = snapshot_dir / "layer3_V_PROJECTION.npy";
    const std::filesystem::path current_q_path = snapshot_dir / "decode_step0_layer3_Q_ROPE.npy";
    const std::filesystem::path current_k_path = snapshot_dir / "decode_step0_layer3_K_ROPE.npy";
    const std::filesystem::path current_v_path = snapshot_dir / "decode_step0_layer3_V_PROJECTION.npy";
    const std::filesystem::path expected_path = snapshot_dir / "decode_step0_layer3_ATTENTION_CONTEXT.npy";
    if (!std::filesystem::exists(history_k_path) ||
        !std::filesystem::exists(history_v_path) ||
        !std::filesystem::exists(current_q_path) ||
        !std::filesystem::exists(current_k_path) ||
        !std::filesystem::exists(current_v_path) ||
        !std::filesystem::exists(expected_path))
    {
        GTEST_SKIP() << "Qwen3.5 4B PyTorch snapshots are not available";
    }

    constexpr int history_len = 9;
    constexpr int seq_len = 1;
    constexpr int kv_len = history_len + seq_len;
    constexpr int n_heads = 16;
    constexpr int n_kv_heads = 4;
    constexpr int head_dim = 256;
    const size_t q_size = static_cast<size_t>(n_heads) * head_dim;
    const size_t kv_cols = static_cast<size_t>(n_kv_heads) * head_dim;
    const size_t history_size = static_cast<size_t>(history_len) * kv_cols;
    const size_t current_size = static_cast<size_t>(seq_len) * kv_cols;

    const auto Q_data = loadNpyFloatSnapshot(current_q_path);
    const auto history_K_data = loadNpyFloatSnapshot(history_k_path);
    const auto history_V_data = loadNpyFloatSnapshot(history_v_path);
    const auto current_K_data = loadNpyFloatSnapshot(current_k_path);
    const auto current_V_data = loadNpyFloatSnapshot(current_v_path);
    const auto expected_output = loadNpyFloatSnapshot(expected_path);
    ASSERT_EQ(Q_data.size(), q_size);
    ASSERT_EQ(history_K_data.size(), history_size);
    ASSERT_EQ(history_V_data.size(), history_size);
    ASSERT_EQ(current_K_data.size(), current_size);
    ASSERT_EQ(current_V_data.size(), current_size);
    ASSERT_EQ(expected_output.size(), q_size);

    auto q_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, q_size},
        DeviceId::cpu());
    auto history_k_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(history_len), kv_cols},
        DeviceId::cpu());
    auto history_v_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(history_len), kv_cols},
        DeviceId::cpu());
    auto current_k_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, kv_cols},
        DeviceId::cpu());
    auto current_v_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, kv_cols},
        DeviceId::cpu());
    auto out_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, q_size},
        DeviceId::cpu());

    std::copy(Q_data.begin(), Q_data.end(), q_tensor->mutable_data());
    std::copy(history_K_data.begin(), history_K_data.end(), history_k_tensor->mutable_data());
    std::copy(history_V_data.begin(), history_V_data.end(), history_v_tensor->mutable_data());
    std::copy(current_K_data.begin(), current_K_data.end(), current_k_tensor->mutable_data());
    std::copy(current_V_data.begin(), current_V_data.end(), current_v_tensor->mutable_data());

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);

    auto &transfer = TransferEngine::instance();
    ASSERT_TRUE(transfer.uploadFull(q_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(history_k_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(history_v_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(current_k_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(current_v_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(out_tensor.get(), gpu_device_, stream).success);

    llaminar::v2::kernels::KVCacheConfig config;
    config.precision = ActivationPrecision::FP16;
    config.device = gpu_device_;
    config.num_layers = 1;
    config.batch_size = 1;
    config.max_seq_len = kv_len + 8;
    config.n_kv_heads = n_kv_heads;
    config.head_dim = head_dim;
    auto kv_cache = llaminar::v2::kernels::KernelFactory::createKVCache(config);
    ASSERT_NE(kv_cache, nullptr);
    auto kv_workspace =
        bindKVCacheWorkspace(*kv_cache, kv_len, /*batch_size=*/1, head_dim);
    ASSERT_NE(kv_workspace, nullptr);
    ASSERT_TRUE(kv_cache->appendWithStream(
        0, 0, history_k_tensor.get(), history_v_tensor.get(), history_len, stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(kv_cache->get_cached_tokens(0, 0), history_len);

    KVCacheAppendStage::Params append_params;
    append_params.device_id = gpu_device_;
    append_params.K = current_k_tensor.get();
    append_params.V = current_v_tensor.get();
    append_params.kv_cache = kv_cache.get();
    append_params.layer_idx = 0;
    append_params.seq_idx = 0;
    append_params.num_tokens = seq_len;
    append_params.batch_size = 1;
    append_params.seq_len = seq_len;
    append_params.head_dim = head_dim;

    AttentionComputeStage::Params attn_params;
    attn_params.device_id = gpu_device_;
    attn_params.Q = q_tensor.get();
    attn_params.K = current_k_tensor.get();
    attn_params.V = current_v_tensor.get();
    attn_params.output = out_tensor.get();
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
    attn_params.mpi_ctx = &mpi_ctx_;

    KVCacheAppendStage append_stage(append_params);
    AttentionComputeStage attn_stage(attn_params);
    append_stage.setGPUStream(stream);
    attn_stage.setGPUStream(stream);

    const WorkspaceRequirements attn_reqs =
        attn_stage.getWorkspaceRequirements(/*m=*/1, /*n=*/n_heads, /*k=*/head_dim);
    DeviceWorkspaceManager attn_workspace(
        gpu_device_, attn_reqs.total_bytes_with_alignment() + 4096);
    ASSERT_TRUE(attn_workspace.allocate(attn_reqs));
    attn_stage.bindWorkspace(&attn_workspace);

    append_stage.updateDynamicParams(/*pos_offset=*/history_len, seq_len);
    attn_stage.updateDynamicParams(/*pos_offset=*/history_len, seq_len);
    ASSERT_TRUE(append_stage.execute(nullptr));
    ASSERT_TRUE(attn_stage.execute(nullptr));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(kv_cache->get_cached_tokens(0, 0), kv_len);

    std::vector<float> cuda_output(q_size, 0.0f);
    ASSERT_EQ(cudaMemcpyAsync(cuda_output.data(), out_tensor->gpu_data_ptr(),
                              q_size * sizeof(float), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    cudaStreamDestroy(stream);

    const double cosine = cosineSimilarity(cuda_output.data(), expected_output.data(), q_size);
    const double l2_error = relativeL2Error(cuda_output.data(), expected_output.data(), q_size);
    const double max_error = maxAbsError(cuda_output.data(), expected_output.data(), q_size);
    printComparisonStats("AttentionStage real Qwen3.5 layer3 FP32 append into FP16 cache",
                         cosine, l2_error, max_error, q_size);
    EXPECT_GE(cosine, 0.999)
        << "real layer-3 decode attention should match PyTorch after FP16 KV rounding";
    EXPECT_LE(l2_error, 0.01)
        << "real layer-3 decode attention relative L2 too high";
#endif
}

TEST_F(Test__CUDAFlashAttentionParity, AttentionStageRoPEOnRead_RealQwen35Layer3FP32IntoFP16Cache)
{
    SKIP_IF_NO_CUDA();

#if !LLAMINAR_CUDA_ATTENTION_PARITY_HAS_CNPY
    GTEST_SKIP() << "cnpy unavailable; Qwen3.5 real-snapshot replay disabled";
#else
    /**
     * @brief Replays the production Qwen3.5 decode attention contract.
     *
     * The rotated-cache test above proves the CUDA decode kernel and the
     * append-to-attention handoff.  The real graph stores normalized but
     * unrotated K rows in the live cache, then AttentionComputeStage applies
     * RoPE while materializing the FP16 attention view.  That extra
     * RoPE-on-read step is a separate coherence boundary, so keep a dedicated
     * real-snapshot regression for it.
     */
    const std::filesystem::path snapshot_dir = "pytorch_qwen35_4b_snapshots";
    const std::filesystem::path history_k_path = snapshot_dir / "layer3_K_NORM.npy";
    const std::filesystem::path history_v_path = snapshot_dir / "layer3_V_PROJECTION.npy";
    const std::filesystem::path current_q_path = snapshot_dir / "decode_step0_layer3_Q_ROPE.npy";
    const std::filesystem::path current_k_path = snapshot_dir / "decode_step0_layer3_K_NORM.npy";
    const std::filesystem::path current_v_path = snapshot_dir / "decode_step0_layer3_V_PROJECTION.npy";
    const std::filesystem::path expected_path = snapshot_dir / "decode_step0_layer3_ATTENTION_CONTEXT.npy";
    if (!std::filesystem::exists(history_k_path) ||
        !std::filesystem::exists(history_v_path) ||
        !std::filesystem::exists(current_q_path) ||
        !std::filesystem::exists(current_k_path) ||
        !std::filesystem::exists(current_v_path) ||
        !std::filesystem::exists(expected_path))
    {
        GTEST_SKIP() << "Qwen3.5 4B PyTorch snapshots are not available";
    }

    constexpr int history_len = 9;
    constexpr int seq_len = 1;
    constexpr int kv_len = history_len + seq_len;
    constexpr int n_heads = 16;
    constexpr int n_kv_heads = 4;
    constexpr int head_dim = 256;
    constexpr float rope_theta = 10000000.0f;
    constexpr float partial_rotary_factor = 0.25f;
    const size_t q_size = static_cast<size_t>(n_heads) * head_dim;
    const size_t kv_cols = static_cast<size_t>(n_kv_heads) * head_dim;
    const size_t history_size = static_cast<size_t>(history_len) * kv_cols;
    const size_t current_size = static_cast<size_t>(seq_len) * kv_cols;

    const auto Q_data = loadNpyFloatSnapshot(current_q_path);
    const auto history_K_data = loadNpyFloatSnapshot(history_k_path);
    const auto history_V_data = loadNpyFloatSnapshot(history_v_path);
    const auto current_K_data = loadNpyFloatSnapshot(current_k_path);
    const auto current_V_data = loadNpyFloatSnapshot(current_v_path);
    const auto expected_output = loadNpyFloatSnapshot(expected_path);
    ASSERT_EQ(Q_data.size(), q_size);
    ASSERT_EQ(history_K_data.size(), history_size);
    ASSERT_EQ(history_V_data.size(), history_size);
    ASSERT_EQ(current_K_data.size(), current_size);
    ASSERT_EQ(current_V_data.size(), current_size);
    ASSERT_EQ(expected_output.size(), q_size);

    auto q_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, q_size},
        DeviceId::cpu());
    auto history_k_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(history_len), kv_cols},
        DeviceId::cpu());
    auto history_v_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(history_len), kv_cols},
        DeviceId::cpu());
    auto current_k_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, kv_cols},
        DeviceId::cpu());
    auto current_v_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, kv_cols},
        DeviceId::cpu());
    auto out_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{size_t{1}, q_size},
        DeviceId::cpu());

    std::copy(Q_data.begin(), Q_data.end(), q_tensor->mutable_data());
    std::copy(history_K_data.begin(), history_K_data.end(), history_k_tensor->mutable_data());
    std::copy(history_V_data.begin(), history_V_data.end(), history_v_tensor->mutable_data());
    std::copy(current_K_data.begin(), current_K_data.end(), current_k_tensor->mutable_data());
    std::copy(current_V_data.begin(), current_V_data.end(), current_v_tensor->mutable_data());

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);

    auto &transfer = TransferEngine::instance();
    ASSERT_TRUE(transfer.uploadFull(q_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(history_k_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(history_v_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(current_k_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(current_v_tensor.get(), gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(out_tensor.get(), gpu_device_, stream).success);

    llaminar::v2::kernels::KVCacheConfig config;
    config.precision = ActivationPrecision::FP16;
    config.device = gpu_device_;
    config.num_layers = 1;
    config.batch_size = 1;
    config.max_seq_len = kv_len + 8;
    config.n_kv_heads = n_kv_heads;
    config.head_dim = head_dim;
    auto kv_cache = llaminar::v2::kernels::KernelFactory::createKVCache(config);
    ASSERT_NE(kv_cache, nullptr);
    auto kv_workspace =
        bindKVCacheWorkspace(*kv_cache, kv_len, /*batch_size=*/1, head_dim);
    ASSERT_NE(kv_workspace, nullptr);
    ASSERT_TRUE(kv_cache->appendWithStream(
        0, 0, history_k_tensor.get(), history_v_tensor.get(), history_len, stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(kv_cache->get_cached_tokens(0, 0), history_len);

    KVCacheAppendStage::Params append_params;
    append_params.device_id = gpu_device_;
    append_params.K = current_k_tensor.get();
    append_params.V = current_v_tensor.get();
    append_params.kv_cache = kv_cache.get();
    append_params.layer_idx = 0;
    append_params.seq_idx = 0;
    append_params.num_tokens = seq_len;
    append_params.batch_size = 1;
    append_params.seq_len = seq_len;
    append_params.head_dim = head_dim;

    AttentionComputeStage::Params attn_params;
    attn_params.device_id = gpu_device_;
    attn_params.Q = q_tensor.get();
    attn_params.K = current_k_tensor.get();
    attn_params.V = current_v_tensor.get();
    attn_params.output = out_tensor.get();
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
    attn_params.mpi_ctx = &mpi_ctx_;

    KVCacheAppendStage append_stage(append_params);
    AttentionComputeStage attn_stage(attn_params);
    append_stage.setGPUStream(stream);
    attn_stage.setGPUStream(stream);

    const WorkspaceRequirements attn_reqs =
        attn_stage.getWorkspaceRequirements(/*m=*/1, /*n=*/n_heads, /*k=*/head_dim);
    DeviceWorkspaceManager attn_workspace(
        gpu_device_, attn_reqs.total_bytes_with_alignment() + 4096);
    ASSERT_TRUE(attn_workspace.allocate(attn_reqs));
    attn_stage.bindWorkspace(&attn_workspace);

    append_stage.updateDynamicParams(/*pos_offset=*/history_len, seq_len);
    attn_stage.updateDynamicParams(/*pos_offset=*/history_len, seq_len);
    ASSERT_TRUE(append_stage.execute(nullptr));
    ASSERT_TRUE(attn_stage.execute(nullptr));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(kv_cache->get_cached_tokens(0, 0), kv_len);

    std::vector<float> cuda_output(q_size, 0.0f);
    ASSERT_EQ(cudaMemcpyAsync(cuda_output.data(), out_tensor->gpu_data_ptr(),
                              q_size * sizeof(float), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    cudaStreamDestroy(stream);

    const double cosine = cosineSimilarity(cuda_output.data(), expected_output.data(), q_size);
    const double l2_error = relativeL2Error(cuda_output.data(), expected_output.data(), q_size);
    const double max_error = maxAbsError(cuda_output.data(), expected_output.data(), q_size);
    printComparisonStats("AttentionStage real Qwen3.5 layer3 RoPE-on-read FP16 cache",
                         cosine, l2_error, max_error, q_size);
    EXPECT_GE(cosine, 0.999)
        << "real layer-3 decode attention should match PyTorch through RoPE-on-read";
    EXPECT_LE(l2_error, 0.01)
        << "real layer-3 RoPE-on-read attention relative L2 too high";
#endif
}

TEST_F(Test__CUDAFlashAttentionParity, FlashDecode_FP32_Long_Parity)
{
    SKIP_IF_NO_CUDA();

    // Longer KV cache - this exercises the split-K Flash Decoding path
    constexpr int kv_len = 512;
    constexpr int n_heads = 14;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 64;
    const size_t q_size = n_heads * head_dim;
    const size_t kv_size = kv_len * n_kv_heads * head_dim;
    const size_t out_size = n_heads * head_dim;

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);
    std::vector<float> cpu_output(out_size, 0.0f);
    std::vector<float> cuda_output(out_size, 0.0f);

    // CPU reference using CPUFlashAttentionKernelT::compute_decode() - apples-to-apples comparison
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    bool cpu_success = cpu_kernel.compute_decode(
        Q_data.data(), K_data.data(), V_data.data(), cpu_output.data(),
        1, kv_len, n_heads, n_kv_heads, head_dim,
        true, kv_len - 1); // causal, position_offset for decode
    ASSERT_TRUE(cpu_success) << "CPU compute_decode failed";

    // CUDA decode
    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> cuda_kernel(cuda_ordinal_);
    auto attention_workspace = bindAttentionWorkspace(cuda_kernel, n_heads, head_dim);
    ASSERT_NE(attention_workspace, nullptr);

    float *d_Q, *d_K, *d_V, *d_output;
    cudaMalloc(&d_Q, q_size * sizeof(float));
    cudaMalloc(&d_K, kv_size * sizeof(float));
    cudaMalloc(&d_V, kv_size * sizeof(float));
    cudaMalloc(&d_output, out_size * sizeof(float));

    ASSERT_TRUE(uploadAttentionInputs(
        d_Q, Q_data.data(), q_size,
        d_K, K_data.data(), kv_size,
        d_V, V_data.data(), kv_size));
    ASSERT_EQ(cudaMemsetAsync(
                  d_output, 0, out_size * sizeof(float), bound_attention_stream_),
              cudaSuccess);

    bool cuda_success = cuda_kernel.compute_decode(
        d_Q, d_K, d_V, d_output,
        1, kv_len, n_heads, n_kv_heads, head_dim,
        true); // causal
    ASSERT_EQ(cudaStreamSynchronize(bound_attention_stream_), cudaSuccess);

    ASSERT_TRUE(cuda_success);

    cudaMemcpy(cuda_output.data(), d_output, out_size * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_output);

    ASSERT_FALSE(hasNaNOrInf(cuda_output.data(), out_size));

    double cosine = cosineSimilarity(cuda_output.data(), cpu_output.data(), out_size);
    double l2_error = relativeL2Error(cuda_output.data(), cpu_output.data(), out_size);
    double max_error = maxAbsError(cuda_output.data(), cpu_output.data(), out_size);

    printComparisonStats("FlashDecode FP32 Long Parity (split-K) vs CPUFlashAttentionKernelT", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.99) << "Cosine similarity too low - split-K reduction may be incorrect";
    EXPECT_LE(l2_error, 0.05) << "L2 error too high";
}

TEST_F(Test__CUDAFlashAttentionParity, FlashDecode_Q81KVCacheConsumption_Parity)
{
    SKIP_IF_NO_CUDA();

    constexpr int kv_len = 128;
    constexpr int n_heads = 14;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 64;

    const size_t q_size = static_cast<size_t>(n_heads) * head_dim;
    const size_t kv_size = static_cast<size_t>(kv_len) * n_kv_heads * head_dim;
    const size_t out_size = static_cast<size_t>(n_heads) * head_dim;

    auto Q_data = randomFP32(q_size);
    auto K_data_fp32 = randomFP32(kv_size);
    auto V_data_fp32 = randomFP32(kv_size);

    std::vector<float> cpu_baseline_output(out_size, 0.0f);
    std::vector<float> cpu_q81_output(out_size, 0.0f);
    std::vector<float> cuda_q81_output(out_size, 0.0f);

    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;

    ASSERT_TRUE(cpu_kernel.compute_decode(
        Q_data.data(), K_data_fp32.data(), V_data_fp32.data(), cpu_baseline_output.data(),
        1, kv_len, n_heads, n_kv_heads, head_dim,
        true, kv_len - 1));

    MPIContext local_mpi_ctx(0, 1, MPI_COMM_WORLD);
    auto kv_cache = std::make_unique<CPURingKVCache<ActivationPrecision::Q8_1>>(
        local_mpi_ctx,
        1,
        1,
        kv_len,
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

    ASSERT_TRUE(cpu_kernel.compute_decode(
        Q_data.data(), K_from_q81, V_from_q81, cpu_q81_output.data(),
        1, kv_len, n_heads, n_kv_heads, head_dim,
        true, kv_len - 1));

    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> cuda_kernel(cuda_ordinal_);
    auto attention_workspace = bindAttentionWorkspace(cuda_kernel, n_heads, head_dim);
    ASSERT_NE(attention_workspace, nullptr);

    float *d_Q = nullptr;
    float *d_K = nullptr;
    float *d_V = nullptr;
    float *d_output = nullptr;
    cudaMalloc(&d_Q, q_size * sizeof(float));
    cudaMalloc(&d_K, kv_size * sizeof(float));
    cudaMalloc(&d_V, kv_size * sizeof(float));
    cudaMalloc(&d_output, out_size * sizeof(float));

    ASSERT_TRUE(uploadAttentionInputs(
        d_Q, Q_data.data(), q_size,
        d_K, K_from_q81, kv_size,
        d_V, V_from_q81, kv_size));
    ASSERT_EQ(cudaMemsetAsync(
                  d_output, 0, out_size * sizeof(float), bound_attention_stream_),
              cudaSuccess);

    bool cuda_success = cuda_kernel.compute_decode(
        d_Q, d_K, d_V, d_output,
        1, kv_len, n_heads, n_kv_heads, head_dim,
        true,
        0);
    ASSERT_EQ(cudaStreamSynchronize(bound_attention_stream_), cudaSuccess);
    ASSERT_TRUE(cuda_success);

    cudaMemcpy(cuda_q81_output.data(), d_output, out_size * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_output);

    ASSERT_FALSE(hasNaNOrInf(cpu_q81_output.data(), out_size));
    ASSERT_FALSE(hasNaNOrInf(cuda_q81_output.data(), out_size));

    const double q81_cuda_cpu_cos = cosineSimilarity(cuda_q81_output.data(), cpu_q81_output.data(), out_size);
    const double q81_cuda_cpu_l2 = relativeL2Error(cuda_q81_output.data(), cpu_q81_output.data(), out_size);

    const double q81_vs_fp32_cos = cosineSimilarity(cpu_q81_output.data(), cpu_baseline_output.data(), out_size);
    const double q81_vs_fp32_l2 = relativeL2Error(cpu_q81_output.data(), cpu_baseline_output.data(), out_size);

    printComparisonStats("FlashDecode Q8_1-consumed CUDA vs CPU", q81_cuda_cpu_cos, q81_cuda_cpu_l2,
                         maxAbsError(cuda_q81_output.data(), cpu_q81_output.data(), out_size), out_size);
    printComparisonStats("FlashDecode Q8_1-consumed CPU vs FP32 baseline", q81_vs_fp32_cos, q81_vs_fp32_l2,
                         maxAbsError(cpu_q81_output.data(), cpu_baseline_output.data(), out_size), out_size);

    EXPECT_GE(q81_cuda_cpu_cos, 0.99) << "CUDA vs CPU parity too low for Q8_1-consumed path";
    EXPECT_LE(q81_cuda_cpu_l2, 0.05) << "CUDA vs CPU L2 too high for Q8_1-consumed path";
    EXPECT_GE(q81_vs_fp32_cos, 0.95) << "Q8_1-consumed drift vs FP32 baseline too high";
    EXPECT_LE(q81_vs_fp32_l2, 0.15) << "Q8_1-consumed L2 drift vs FP32 baseline too high";
}

TEST_F(Test__CUDAFlashAttentionParity, FlashDecode_FP32_VeryLong_Parity)
{
    SKIP_IF_NO_CUDA();

    // Very long KV cache - stress test for split-K with many splits
    constexpr int kv_len = 2048;
    constexpr int n_heads = 14;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 64;
    const size_t q_size = n_heads * head_dim;
    const size_t kv_size = kv_len * n_kv_heads * head_dim;
    const size_t out_size = n_heads * head_dim;

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);
    std::vector<float> cpu_output(out_size, 0.0f);
    std::vector<float> cuda_output(out_size, 0.0f);

    // CPU reference using production CPUFlashAttentionKernelT::compute_decode()
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    bool cpu_success = cpu_kernel.compute_decode(
        Q_data.data(), K_data.data(), V_data.data(), cpu_output.data(),
        1, kv_len, n_heads, n_kv_heads, head_dim, true, kv_len - 1);
    ASSERT_TRUE(cpu_success) << "CPU compute_decode failed";

    // CUDA decode
    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> cuda_kernel(cuda_ordinal_);
    auto attention_workspace = bindAttentionWorkspace(cuda_kernel, n_heads, head_dim);
    ASSERT_NE(attention_workspace, nullptr);

    float *d_Q, *d_K, *d_V, *d_output;
    cudaMalloc(&d_Q, q_size * sizeof(float));
    cudaMalloc(&d_K, kv_size * sizeof(float));
    cudaMalloc(&d_V, kv_size * sizeof(float));
    cudaMalloc(&d_output, out_size * sizeof(float));

    ASSERT_TRUE(uploadAttentionInputs(
        d_Q, Q_data.data(), q_size,
        d_K, K_data.data(), kv_size,
        d_V, V_data.data(), kv_size));
    ASSERT_EQ(cudaMemsetAsync(
                  d_output, 0, out_size * sizeof(float), bound_attention_stream_),
              cudaSuccess);

    bool cuda_success = cuda_kernel.compute_decode(
        d_Q, d_K, d_V, d_output,
        1, kv_len, n_heads, n_kv_heads, head_dim,
        true, 0);
    ASSERT_EQ(cudaStreamSynchronize(bound_attention_stream_), cudaSuccess);

    ASSERT_TRUE(cuda_success);

    cudaMemcpy(cuda_output.data(), d_output, out_size * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_output);

    ASSERT_FALSE(hasNaNOrInf(cuda_output.data(), out_size));

    double cosine = cosineSimilarity(cuda_output.data(), cpu_output.data(), out_size);
    double l2_error = relativeL2Error(cuda_output.data(), cpu_output.data(), out_size);
    double max_error = maxAbsError(cuda_output.data(), cpu_output.data(), out_size);

    printComparisonStats("FlashDecode FP32 VeryLong Parity (kv=2048)", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.99) << "Cosine similarity too low";
    EXPECT_LE(l2_error, 0.05) << "L2 error too high";
}

TEST_F(Test__CUDAFlashAttentionParity, FlashDecode_FP32_MHA_Parity)
{
    SKIP_IF_NO_CUDA();

    // Multi-head attention (not GQA) - n_heads == n_kv_heads
    constexpr int kv_len = 256;
    constexpr int n_heads = 8;
    constexpr int n_kv_heads = 8; // MHA
    constexpr int head_dim = 64;
    const size_t q_size = n_heads * head_dim;
    const size_t kv_size = kv_len * n_kv_heads * head_dim;
    const size_t out_size = n_heads * head_dim;

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);
    std::vector<float> cpu_output(out_size, 0.0f);
    std::vector<float> cuda_output(out_size, 0.0f);

    // CPU reference using production CPUFlashAttentionKernelT::compute_decode()
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    bool cpu_success = cpu_kernel.compute_decode(
        Q_data.data(), K_data.data(), V_data.data(), cpu_output.data(),
        1, kv_len, n_heads, n_kv_heads, head_dim, true, kv_len - 1);
    ASSERT_TRUE(cpu_success) << "CPU compute_decode failed";

    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> cuda_kernel(cuda_ordinal_);
    auto attention_workspace = bindAttentionWorkspace(cuda_kernel, n_heads, head_dim);
    ASSERT_NE(attention_workspace, nullptr);

    float *d_Q, *d_K, *d_V, *d_output;
    cudaMalloc(&d_Q, q_size * sizeof(float));
    cudaMalloc(&d_K, kv_size * sizeof(float));
    cudaMalloc(&d_V, kv_size * sizeof(float));
    cudaMalloc(&d_output, out_size * sizeof(float));

    ASSERT_TRUE(uploadAttentionInputs(
        d_Q, Q_data.data(), q_size,
        d_K, K_data.data(), kv_size,
        d_V, V_data.data(), kv_size));
    ASSERT_EQ(cudaMemsetAsync(
                  d_output, 0, out_size * sizeof(float), bound_attention_stream_),
              cudaSuccess);

    bool cuda_success = cuda_kernel.compute_decode(
        d_Q, d_K, d_V, d_output,
        1, kv_len, n_heads, n_kv_heads, head_dim,
        true, 0);
    ASSERT_EQ(cudaStreamSynchronize(bound_attention_stream_), cudaSuccess);

    ASSERT_TRUE(cuda_success);

    cudaMemcpy(cuda_output.data(), d_output, out_size * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_output);

    ASSERT_FALSE(hasNaNOrInf(cuda_output.data(), out_size));

    double cosine = cosineSimilarity(cuda_output.data(), cpu_output.data(), out_size);
    double l2_error = relativeL2Error(cuda_output.data(), cpu_output.data(), out_size);
    double max_error = maxAbsError(cuda_output.data(), cpu_output.data(), out_size);

    printComparisonStats("FlashDecode FP32 MHA Parity (CPUFlashAttentionKernelT vs CUDA)", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.99);
    EXPECT_LE(l2_error, 0.05);
}

TEST_F(Test__CUDAFlashAttentionParity, FlashDecode_FP32_HeadDim128_Parity)
{
    SKIP_IF_NO_CUDA();

    // Llama-style head_dim=128
    constexpr int kv_len = 256;
    constexpr int n_heads = 8;
    constexpr int n_kv_heads = 8;
    constexpr int head_dim = 128;
    const size_t q_size = n_heads * head_dim;
    const size_t kv_size = kv_len * n_kv_heads * head_dim;
    const size_t out_size = n_heads * head_dim;

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);
    std::vector<float> cpu_output(out_size, 0.0f);
    std::vector<float> cuda_output(out_size, 0.0f);

    // CPU reference using production CPUFlashAttentionKernelT::compute_decode()
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    bool cpu_success = cpu_kernel.compute_decode(
        Q_data.data(), K_data.data(), V_data.data(), cpu_output.data(),
        1, kv_len, n_heads, n_kv_heads, head_dim, true, kv_len - 1);
    ASSERT_TRUE(cpu_success) << "CPU compute_decode failed";

    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> cuda_kernel(cuda_ordinal_);
    auto attention_workspace = bindAttentionWorkspace(cuda_kernel, n_heads, head_dim);
    ASSERT_NE(attention_workspace, nullptr);

    float *d_Q, *d_K, *d_V, *d_output;
    cudaMalloc(&d_Q, q_size * sizeof(float));
    cudaMalloc(&d_K, kv_size * sizeof(float));
    cudaMalloc(&d_V, kv_size * sizeof(float));
    cudaMalloc(&d_output, out_size * sizeof(float));

    ASSERT_TRUE(uploadAttentionInputs(
        d_Q, Q_data.data(), q_size,
        d_K, K_data.data(), kv_size,
        d_V, V_data.data(), kv_size));
    ASSERT_EQ(cudaMemsetAsync(
                  d_output, 0, out_size * sizeof(float), bound_attention_stream_),
              cudaSuccess);

    bool cuda_success = cuda_kernel.compute_decode(
        d_Q, d_K, d_V, d_output,
        1, kv_len, n_heads, n_kv_heads, head_dim,
        true, 0);
    ASSERT_EQ(cudaStreamSynchronize(bound_attention_stream_), cudaSuccess);

    ASSERT_TRUE(cuda_success);

    cudaMemcpy(cuda_output.data(), d_output, out_size * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_output);

    ASSERT_FALSE(hasNaNOrInf(cuda_output.data(), out_size));

    double cosine = cosineSimilarity(cuda_output.data(), cpu_output.data(), out_size);
    double l2_error = relativeL2Error(cuda_output.data(), cpu_output.data(), out_size);
    double max_error = maxAbsError(cuda_output.data(), cpu_output.data(), out_size);

    printComparisonStats("FlashDecode FP32 HeadDim128 Parity", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.99);
    EXPECT_LE(l2_error, 0.05);
}

TEST_F(Test__CUDAFlashAttentionParity, FlashDecode_FP32_NonCausal_Parity)
{
    SKIP_IF_NO_CUDA();

    // Non-causal decode (bidirectional attention)
    constexpr int kv_len = 128;
    constexpr int n_heads = 8;
    constexpr int n_kv_heads = 8;
    constexpr int head_dim = 64;
    const size_t q_size = n_heads * head_dim;
    const size_t kv_size = kv_len * n_kv_heads * head_dim;
    const size_t out_size = n_heads * head_dim;

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);
    std::vector<float> cpu_output(out_size, 0.0f);
    std::vector<float> cuda_output(out_size, 0.0f);

    // CPU reference using production CPUFlashAttentionKernelT::compute_decode()
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    bool cpu_success = cpu_kernel.compute_decode(
        Q_data.data(), K_data.data(), V_data.data(), cpu_output.data(),
        1, kv_len, n_heads, n_kv_heads, head_dim, false); // non-causal
    ASSERT_TRUE(cpu_success) << "CPU compute_decode failed";

    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> cuda_kernel(cuda_ordinal_);
    auto attention_workspace = bindAttentionWorkspace(cuda_kernel, n_heads, head_dim);
    ASSERT_NE(attention_workspace, nullptr);

    float *d_Q, *d_K, *d_V, *d_output;
    cudaMalloc(&d_Q, q_size * sizeof(float));
    cudaMalloc(&d_K, kv_size * sizeof(float));
    cudaMalloc(&d_V, kv_size * sizeof(float));
    cudaMalloc(&d_output, out_size * sizeof(float));

    ASSERT_TRUE(uploadAttentionInputs(
        d_Q, Q_data.data(), q_size,
        d_K, K_data.data(), kv_size,
        d_V, V_data.data(), kv_size));
    ASSERT_EQ(cudaMemsetAsync(
                  d_output, 0, out_size * sizeof(float), bound_attention_stream_),
              cudaSuccess);

    // Note: compute_decode may not support non-causal, but let's test it
    bool cuda_success = cuda_kernel.compute_decode(
        d_Q, d_K, d_V, d_output,
        1, kv_len, n_heads, n_kv_heads, head_dim,
        false, // non-causal
        0);
    ASSERT_EQ(cudaStreamSynchronize(bound_attention_stream_), cudaSuccess);

    ASSERT_TRUE(cuda_success);

    cudaMemcpy(cuda_output.data(), d_output, out_size * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_output);

    ASSERT_FALSE(hasNaNOrInf(cuda_output.data(), out_size));

    double cosine = cosineSimilarity(cuda_output.data(), cpu_output.data(), out_size);
    double l2_error = relativeL2Error(cuda_output.data(), cpu_output.data(), out_size);
    double max_error = maxAbsError(cuda_output.data(), cpu_output.data(), out_size);

    printComparisonStats("FlashDecode FP32 NonCausal Parity", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.99);
    EXPECT_LE(l2_error, 0.05);
}

// ============================================================================
// Head Dimension Tests
// ============================================================================

TEST_F(Test__CUDAFlashAttentionParity, FlashAttn2_HeadDim128)
{
    SKIP_IF_NO_CUDA();

    // Test with head_dim=128 (Llama-style)
    constexpr int seq_len = 32;
    constexpr int n_heads = 8;
    constexpr int n_kv_heads = 8;
    constexpr int head_dim = 128;
    const size_t q_size = seq_len * n_heads * head_dim;
    const size_t kv_size = seq_len * n_kv_heads * head_dim;
    const size_t out_size = seq_len * n_heads * head_dim;

    auto Q_data = randomFP32(q_size);
    auto K_data = randomFP32(kv_size);
    auto V_data = randomFP32(kv_size);
    std::vector<float> cpu_output(out_size, 0.0f);
    std::vector<float> cuda_output(out_size, 0.0f);

    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    bool cpu_success = cpu_kernel.compute(
        Q_data.data(), K_data.data(), V_data.data(), cpu_output.data(),
        seq_len, n_heads, n_kv_heads, head_dim,
        true, -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, -1);
    ASSERT_TRUE(cpu_success);

    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> cuda_kernel(cuda_ordinal_);
    auto attention_workspace = bindAttentionWorkspace(cuda_kernel, n_heads, head_dim);
    ASSERT_NE(attention_workspace, nullptr);

    float *d_Q, *d_K, *d_V, *d_output;
    cudaMalloc(&d_Q, q_size * sizeof(float));
    cudaMalloc(&d_K, kv_size * sizeof(float));
    cudaMalloc(&d_V, kv_size * sizeof(float));
    cudaMalloc(&d_output, out_size * sizeof(float));

    ASSERT_TRUE(uploadAttentionInputs(
        d_Q, Q_data.data(), q_size,
        d_K, K_data.data(), kv_size,
        d_V, V_data.data(), kv_size));
    ASSERT_EQ(cudaMemsetAsync(
                  d_output, 0, out_size * sizeof(float), bound_attention_stream_),
              cudaSuccess);

    bool cuda_success = cuda_kernel.compute(
        d_Q, d_K, d_V, d_output,
        seq_len, n_heads, n_kv_heads, head_dim,
        true, -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, 0);
    ASSERT_EQ(cudaStreamSynchronize(bound_attention_stream_), cudaSuccess);

    ASSERT_TRUE(cuda_success);

    cudaMemcpy(cuda_output.data(), d_output, out_size * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_output);

    ASSERT_FALSE(hasNaNOrInf(cuda_output.data(), out_size));

    double cosine = cosineSimilarity(cuda_output.data(), cpu_output.data(), out_size);
    double l2_error = relativeL2Error(cuda_output.data(), cpu_output.data(), out_size);
    double max_error = maxAbsError(cuda_output.data(), cpu_output.data(), out_size);

    printComparisonStats("FlashAttn2 HeadDim128", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.99);
    EXPECT_LE(l2_error, 0.05);
}

// ============================================================================
// Non-Causal Attention Test
// ============================================================================

TEST_F(Test__CUDAFlashAttentionParity, FlashAttn2_NonCausal)
{
    SKIP_IF_NO_CUDA();

    // Non-causal (bidirectional) attention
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
    std::vector<float> cuda_output(out_size, 0.0f);

    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    bool cpu_success = cpu_kernel.compute(
        Q_data.data(), K_data.data(), V_data.data(), cpu_output.data(),
        seq_len, n_heads, n_kv_heads, head_dim,
        false, // non-causal
        -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, -1);
    ASSERT_TRUE(cpu_success);

    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> cuda_kernel(cuda_ordinal_);
    auto attention_workspace = bindAttentionWorkspace(cuda_kernel, n_heads, head_dim);
    ASSERT_NE(attention_workspace, nullptr);

    float *d_Q, *d_K, *d_V, *d_output;
    cudaMalloc(&d_Q, q_size * sizeof(float));
    cudaMalloc(&d_K, kv_size * sizeof(float));
    cudaMalloc(&d_V, kv_size * sizeof(float));
    cudaMalloc(&d_output, out_size * sizeof(float));

    ASSERT_TRUE(uploadAttentionInputs(
        d_Q, Q_data.data(), q_size,
        d_K, K_data.data(), kv_size,
        d_V, V_data.data(), kv_size));
    ASSERT_EQ(cudaMemsetAsync(
                  d_output, 0, out_size * sizeof(float), bound_attention_stream_),
              cudaSuccess);

    bool cuda_success = cuda_kernel.compute(
        d_Q, d_K, d_V, d_output,
        seq_len, n_heads, n_kv_heads, head_dim,
        false, // non-causal
        -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, 0);
    ASSERT_EQ(cudaStreamSynchronize(bound_attention_stream_), cudaSuccess);

    ASSERT_TRUE(cuda_success);

    cudaMemcpy(cuda_output.data(), d_output, out_size * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_output);

    ASSERT_FALSE(hasNaNOrInf(cuda_output.data(), out_size));

    double cosine = cosineSimilarity(cuda_output.data(), cpu_output.data(), out_size);
    double l2_error = relativeL2Error(cuda_output.data(), cpu_output.data(), out_size);
    double max_error = maxAbsError(cuda_output.data(), cpu_output.data(), out_size);

    printComparisonStats("FlashAttn2 NonCausal", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.99);
    EXPECT_LE(l2_error, 0.05);
}

// ============================================================================
// Causal Masking Verification Test
// ============================================================================

TEST_F(Test__CUDAFlashAttentionParity, FlashAttn2_CausalMasking)
{
    SKIP_IF_NO_CUDA();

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
    std::vector<float> cuda_output(out_size, 0.0f);

    CPUFlashAttentionKernelT<ActivationPrecision::FP32> cpu_kernel;
    bool cpu_success = cpu_kernel.compute(
        Q_data.data(), K_data.data(), V_data.data(), cpu_output.data(),
        seq_len, n_heads, n_kv_heads, head_dim,
        true, // causal
        -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, -1);
    ASSERT_TRUE(cpu_success);

    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> cuda_kernel(cuda_ordinal_);
    auto attention_workspace = bindAttentionWorkspace(cuda_kernel, n_heads, head_dim);
    ASSERT_NE(attention_workspace, nullptr);

    float *d_Q, *d_K, *d_V, *d_output;
    cudaMalloc(&d_Q, q_size * sizeof(float));
    cudaMalloc(&d_K, kv_size * sizeof(float));
    cudaMalloc(&d_V, kv_size * sizeof(float));
    cudaMalloc(&d_output, out_size * sizeof(float));

    ASSERT_TRUE(uploadAttentionInputs(
        d_Q, Q_data.data(), q_size,
        d_K, K_data.data(), kv_size,
        d_V, V_data.data(), kv_size));
    ASSERT_EQ(cudaMemsetAsync(
                  d_output, 0, out_size * sizeof(float), bound_attention_stream_),
              cudaSuccess);

    bool cuda_success = cuda_kernel.compute(
        d_Q, d_K, d_V, d_output,
        seq_len, n_heads, n_kv_heads, head_dim,
        true, // causal
        -1, nullptr, nullptr, nullptr, nullptr, false, &mpi_ctx_, 0);
    ASSERT_EQ(cudaStreamSynchronize(bound_attention_stream_), cudaSuccess);

    ASSERT_TRUE(cuda_success);

    cudaMemcpy(cuda_output.data(), d_output, out_size * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_output);

    ASSERT_FALSE(hasNaNOrInf(cuda_output.data(), out_size));

    double cosine = cosineSimilarity(cuda_output.data(), cpu_output.data(), out_size);
    double l2_error = relativeL2Error(cuda_output.data(), cpu_output.data(), out_size);
    double max_error = maxAbsError(cuda_output.data(), cpu_output.data(), out_size);

    printComparisonStats("FlashAttn2 CausalMasking", cosine, l2_error, max_error, out_size);

    EXPECT_GE(cosine, 0.99);
    EXPECT_LE(l2_error, 0.05);

    // Additional verification: first position should only see V[0]
    // and last position should see weighted average of all V
    float first_pos_val = cuda_output[0];                                 // First element of first position
    float last_pos_val = cuda_output[(seq_len - 1) * n_heads * head_dim]; // First element of last position

    // First position with uniform K should output V[0] = 1.0
    EXPECT_NEAR(first_pos_val, 1.0f, 0.01f) << "First position should only attend to position 0";

    // Last position should have higher value (attending to all positions)
    EXPECT_GT(last_pos_val, first_pos_val) << "Last position should attend to more context";
}

// ============================================================================
// Batch Decoding Test
// ============================================================================

TEST_F(Test__CUDAFlashAttentionParity, FlashDecode_BatchDecoding)
{
    SKIP_IF_NO_CUDA();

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
    std::vector<float> cuda_output(batch_size * out_per_batch, 0.0f);

    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> cuda_kernel(cuda_ordinal_);
    auto attention_workspace = bindAttentionWorkspace(cuda_kernel, n_heads, head_dim);
    ASSERT_NE(attention_workspace, nullptr);

    // Allocate device memory for largest batch element
    float *d_Q, *d_K, *d_V, *d_output;
    cudaMalloc(&d_Q, q_per_batch * sizeof(float));
    cudaMalloc(&d_K, kv_per_batch * sizeof(float));
    cudaMalloc(&d_V, kv_per_batch * sizeof(float));
    cudaMalloc(&d_output, out_per_batch * sizeof(float));

    bool all_success = true;

    // Process each batch element
    for (int b = 0; b < batch_size; b++)
    {
        ASSERT_TRUE(uploadAttentionInputs(
            d_Q, Q_data.data() + b * q_per_batch, q_per_batch,
            d_K, K_data.data() + b * kv_per_batch, kv_per_batch,
            d_V, V_data.data() + b * kv_per_batch, kv_per_batch));
        ASSERT_EQ(cudaMemsetAsync(
                      d_output,
                      0,
                      out_per_batch * sizeof(float),
                      bound_attention_stream_),
                  cudaSuccess);

        // Use compute_decode for single-token decode
        bool success = cuda_kernel.compute_decode(
            d_Q, d_K, d_V, d_output,
            1,      // seq_len = 1 for decode
            kv_len, // kv_len from cache
            n_heads, n_kv_heads, head_dim,
            true, // causal
            0);   // position_offset
        ASSERT_EQ(cudaStreamSynchronize(bound_attention_stream_), cudaSuccess);

        if (!success)
        {
            std::cerr << "Batch " << b << " decode failed" << std::endl;
            all_success = false;
            continue;
        }

        cudaMemcpy(cuda_output.data() + b * out_per_batch, d_output,
                   out_per_batch * sizeof(float), cudaMemcpyDeviceToHost);
    }

    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_output);

    ASSERT_TRUE(all_success) << "All batch decode operations should succeed";
    ASSERT_FALSE(hasNaNOrInf(cuda_output.data(), batch_size * out_per_batch));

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
                float val = cuda_output[b * out_per_batch + h * head_dim + d];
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
        float diff = cuda_output[i] - cuda_output[out_per_batch + i];
        diff_sum += diff * diff;
    }
    EXPECT_GT(diff_sum, 0.0f) << "Different batch inputs should produce different outputs";

    std::cout << "  FlashDecode BatchDecoding: batch_size=" << batch_size
              << ", kv_len=" << kv_len << ", n_heads=" << n_heads
              << ", n_kv_heads=" << n_kv_heads << " - PASSED" << std::endl;
}

// ============================================================================
// Fused Q8_1 Decode Parity Test
// Tests the new fused Q8_1 CUDA kernel (flash_decoding_q8kv_kernel) that reads
// Q8_1 blocks directly in the attention inner loop, eliminating the separate
// dequant-to-FP32-workspace step.
// ============================================================================

TEST_F(Test__CUDAFlashAttentionParity, FlashDecode_FusedQ81_Parity)
{
    SKIP_IF_NO_CUDA();

    constexpr int kv_len = 256;
    constexpr int n_heads = 14;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 64;

    const size_t q_size = static_cast<size_t>(n_heads) * head_dim;
    const size_t kv_size = static_cast<size_t>(kv_len) * n_kv_heads * head_dim;
    const size_t out_size = static_cast<size_t>(n_heads) * head_dim;

    auto Q_data = randomFP32(q_size);
    auto K_data_fp32 = randomFP32(kv_size);
    auto V_data_fp32 = randomFP32(kv_size);

    // CPU FP32 reference output
    std::vector<float> cpu_fp32_output(out_size, 0.0f);
    cpuDecodeAttentionReference(
        Q_data.data(), K_data_fp32.data(), V_data_fp32.data(),
        cpu_fp32_output.data(),
        kv_len, n_heads, n_kv_heads, head_dim,
        true, 0);

    // Quantize K/V to Q8_1
    auto k_q81 = Q8_1Tensor::quantize_from_fp32(
        K_data_fp32.data(), {static_cast<size_t>(kv_len), static_cast<size_t>(n_kv_heads * head_dim)});
    auto v_q81 = Q8_1Tensor::quantize_from_fp32(
        V_data_fp32.data(), {static_cast<size_t>(kv_len), static_cast<size_t>(n_kv_heads * head_dim)});
    ASSERT_NE(k_q81, nullptr);
    ASSERT_NE(v_q81, nullptr);

    // CPU Q8_1 dequant reference (Q8_1→FP32 then FP32 attention)
    const float *K_deq = k_q81->fp32_data();
    const float *V_deq = v_q81->fp32_data();
    std::vector<float> cpu_q81_deq_output(out_size, 0.0f);
    cpuDecodeAttentionReference(
        Q_data.data(), K_deq, V_deq,
        cpu_q81_deq_output.data(),
        kv_len, n_heads, n_kv_heads, head_dim,
        true, 0);

    // Create FP32 Q tensor and output tensor for GPU
    auto Q_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(n_heads), static_cast<size_t>(head_dim)});
    memcpy(Q_tensor->mutable_data(), Q_data.data(), q_size * sizeof(float));

    auto output_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(n_heads), static_cast<size_t>(head_dim)});
    memset(output_tensor->mutable_data(), 0, out_size * sizeof(float));

    // Upload all tensors to GPU
    DeviceId gpu_dev = gpu_device_;
    cudaStream_t stream = nullptr;
    ASSERT_EQ(
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
        cudaSuccess);
    ASSERT_TRUE(Q_tensor->ensureOnDevice(gpu_dev, stream));
    ASSERT_TRUE(k_q81->ensureOnDevice(gpu_dev, stream));
    ASSERT_TRUE(v_q81->ensureOnDevice(gpu_dev, stream));
    ASSERT_TRUE(output_tensor->ensureOnDevice(gpu_dev, stream));

    // Call compute_tensor with Q8_1 K/V — should trigger fused kernel
    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> cuda_kernel(cuda_ordinal_);
    auto attention_workspace =
        bindAttentionWorkspace(cuda_kernel, n_heads, head_dim, stream);
    ASSERT_NE(attention_workspace, nullptr);
    bool success = cuda_kernel.compute_tensor(
        Q_tensor.get(), k_q81.get(), v_q81.get(), output_tensor.get(),
        1, // batch_size
        1, // seq_len (decode)
        kv_len,
        n_heads, n_kv_heads, head_dim,
        true,  // causal
        0,     // window_size
        nullptr, nullptr, nullptr, // workspace, mask, mpi
        cuda_ordinal_);    // device_idx
    ASSERT_TRUE(success) << "Fused Q8_1 CUDA decode kernel failed";

    // Sync GPU→host
    TransferEngine::publishCurrentDeviceWrite(output_tensor, stream);
    const float *cuda_output = output_tensor->data();
    ASSERT_NE(cuda_output, nullptr);

    // Verify no NaN/Inf
    ASSERT_FALSE(hasNaNOrInf(cuda_output, out_size)) << "CUDA fused Q8_1 output has NaN/Inf";

    // Compare CUDA fused Q8_1 vs CPU dequant Q8_1 (should be very close)
    const double fused_vs_deq_cos = cosineSimilarity(cuda_output, cpu_q81_deq_output.data(), out_size);
    const double fused_vs_deq_l2 = relativeL2Error(cuda_output, cpu_q81_deq_output.data(), out_size);

    // Compare CUDA fused Q8_1 vs CPU FP32 baseline
    const double fused_vs_fp32_cos = cosineSimilarity(cuda_output, cpu_fp32_output.data(), out_size);
    const double fused_vs_fp32_l2 = relativeL2Error(cuda_output, cpu_fp32_output.data(), out_size);

    printComparisonStats("FlashDecode Fused Q8_1 CUDA vs CPU dequant Q8_1",
                         fused_vs_deq_cos, fused_vs_deq_l2,
                         maxAbsError(cuda_output, cpu_q81_deq_output.data(), out_size), out_size);
    printComparisonStats("FlashDecode Fused Q8_1 CUDA vs FP32 baseline",
                         fused_vs_fp32_cos, fused_vs_fp32_l2,
                         maxAbsError(cuda_output, cpu_fp32_output.data(), out_size), out_size);

    // Fused kernel vs dequant should be very close (both operate on same Q8_1 data,
    // just different dequant paths — inline vs separate kernel)
    EXPECT_GE(fused_vs_deq_cos, 0.99) << "CUDA fused Q8_1 vs CPU dequant parity too low";
    EXPECT_LE(fused_vs_deq_l2, 0.05) << "CUDA fused Q8_1 vs CPU dequant L2 too high";

    // Q8_1 quantization error vs FP32 baseline (wider tolerance)
    EXPECT_GE(fused_vs_fp32_cos, 0.95) << "CUDA fused Q8_1 vs FP32 baseline drift too high";
    EXPECT_LE(fused_vs_fp32_l2, 0.15) << "CUDA fused Q8_1 vs FP32 baseline L2 too high";

    std::cout << "  FlashDecode Fused Q8_1: kv_len=" << kv_len
              << ", n_heads=" << n_heads << ", n_kv_heads=" << n_kv_heads
              << ", head_dim=" << head_dim << " - PASSED" << std::endl;
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST_F(Test__CUDAFlashAttentionParity, FlashDecode_FusedQ81_HeadDim128_Parity)
{
    SKIP_IF_NO_CUDA();

    // Test with head_dim=128 (Llama-3 style) and longer KV
    constexpr int kv_len = 512;
    constexpr int n_heads = 8;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 128;

    const size_t q_size = static_cast<size_t>(n_heads) * head_dim;
    const size_t kv_size = static_cast<size_t>(kv_len) * n_kv_heads * head_dim;
    const size_t out_size = static_cast<size_t>(n_heads) * head_dim;

    auto Q_data = randomFP32(q_size);
    auto K_data_fp32 = randomFP32(kv_size);
    auto V_data_fp32 = randomFP32(kv_size);

    // CPU FP32 reference
    std::vector<float> cpu_fp32_output(out_size, 0.0f);
    cpuDecodeAttentionReference(
        Q_data.data(), K_data_fp32.data(), V_data_fp32.data(),
        cpu_fp32_output.data(),
        kv_len, n_heads, n_kv_heads, head_dim,
        true, 0);

    // Quantize to Q8_1
    auto k_q81 = Q8_1Tensor::quantize_from_fp32(
        K_data_fp32.data(), {static_cast<size_t>(kv_len), static_cast<size_t>(n_kv_heads * head_dim)});
    auto v_q81 = Q8_1Tensor::quantize_from_fp32(
        V_data_fp32.data(), {static_cast<size_t>(kv_len), static_cast<size_t>(n_kv_heads * head_dim)});
    ASSERT_NE(k_q81, nullptr);
    ASSERT_NE(v_q81, nullptr);

    // Create Q and output tensors
    auto Q_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(n_heads), static_cast<size_t>(head_dim)});
    memcpy(Q_tensor->mutable_data(), Q_data.data(), q_size * sizeof(float));

    auto output_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(n_heads), static_cast<size_t>(head_dim)});
    memset(output_tensor->mutable_data(), 0, out_size * sizeof(float));

    // Upload to GPU
    DeviceId gpu_dev = gpu_device_;
    cudaStream_t stream = nullptr;
    ASSERT_EQ(
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
        cudaSuccess);
    ASSERT_TRUE(Q_tensor->ensureOnDevice(gpu_dev, stream));
    ASSERT_TRUE(k_q81->ensureOnDevice(gpu_dev, stream));
    ASSERT_TRUE(v_q81->ensureOnDevice(gpu_dev, stream));
    ASSERT_TRUE(output_tensor->ensureOnDevice(gpu_dev, stream));

    // Fused Q8_1 decode
    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> cuda_kernel(cuda_ordinal_);
    auto attention_workspace =
        bindAttentionWorkspace(cuda_kernel, n_heads, head_dim, stream);
    ASSERT_NE(attention_workspace, nullptr);
    bool success = cuda_kernel.compute_tensor(
        Q_tensor.get(), k_q81.get(), v_q81.get(), output_tensor.get(),
        1, 1, kv_len,
        n_heads, n_kv_heads, head_dim,
        true, 0,
        nullptr, nullptr, nullptr, cuda_ordinal_);
    ASSERT_TRUE(success) << "Fused Q8_1 CUDA decode (hd=128) failed";

    TransferEngine::publishCurrentDeviceWrite(output_tensor, stream);
    const float *cuda_output = output_tensor->data();
    ASSERT_FALSE(hasNaNOrInf(cuda_output, out_size));

    const double cos = cosineSimilarity(cuda_output, cpu_fp32_output.data(), out_size);
    const double l2 = relativeL2Error(cuda_output, cpu_fp32_output.data(), out_size);

    printComparisonStats("FlashDecode Fused Q8_1 HD128 CUDA vs FP32",
                         cos, l2,
                         maxAbsError(cuda_output, cpu_fp32_output.data(), out_size), out_size);

    EXPECT_GE(cos, 0.95) << "CUDA fused Q8_1 (hd=128) vs FP32 parity too low";
    EXPECT_LE(l2, 0.15) << "CUDA fused Q8_1 (hd=128) L2 too high";

    std::cout << "  FlashDecode Fused Q8_1 HD128: kv_len=" << kv_len
              << ", n_heads=" << n_heads << " - PASSED" << std::endl;
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

/**
 * @brief Direct native FP16 ring attention is byte-identical to contiguous K/V.
 *
 * The production path passes the cache's physical allocation plus canonical
 * device head/count metadata directly to FlashAttention. This regression
 * crosses the ring boundary and compares both decode and suffix-prefill with
 * the same kernel over a contiguous logical copy. Exact equality proves that
 * removing the O(context) gather preserves arithmetic order.
 */
TEST_F(Test__CUDAFlashAttentionParity, NativeFP16RingWrappedDecodeAndPrefillAreByteExact)
{
    SKIP_IF_NO_CUDA();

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
    for (size_t element = 0; element < logical_k.size(); ++element)
    {
        logical_k[element] = fp32_to_fp16(logical_k_fp32[element]);
        logical_v[element] = fp32_to_fp16(logical_v_fp32[element]);
    }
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

    cudaStream_t stream = nullptr;
    ASSERT_EQ(
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
        cudaSuccess);
    auto &transfer = TransferEngine::instance();
    ASSERT_TRUE(transfer.uploadFull(&contiguous_k, gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(&contiguous_v, gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(&ring_k, gpu_device_, stream).success);
    ASSERT_TRUE(transfer.uploadFull(&ring_v, gpu_device_, stream).success);

    int *device_count = nullptr;
    int *device_head = nullptr;
    const int ring_head = (ring_origin + kv_len) % capacity;
    ASSERT_EQ(cudaMalloc(&device_count, sizeof(int)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&device_head, sizeof(int)), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpyAsync(
            device_count, &kv_len, sizeof(int),
            cudaMemcpyHostToDevice, stream),
        cudaSuccess);
    ASSERT_EQ(
        cudaMemcpyAsync(
            device_head, &ring_head, sizeof(int),
            cudaMemcpyHostToDevice, stream),
        cudaSuccess);

    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32>
        kernel(cuda_ordinal_);
    auto workspace = bindAttentionWorkspace(
        kernel, n_heads, head_dim, stream);
    ASSERT_NE(workspace, nullptr);

    for (const int seq_len : {1, 7})
    {
        const auto query = randomFP32(
            static_cast<size_t>(seq_len) * q_cols);
        FP32Tensor q_tensor({static_cast<size_t>(seq_len), q_cols});
        FP32Tensor ring_output({static_cast<size_t>(seq_len), q_cols});
        FP32Tensor contiguous_output({static_cast<size_t>(seq_len), q_cols});
        std::copy(query.begin(), query.end(), q_tensor.mutable_data());
        ASSERT_TRUE(transfer.uploadFull(&q_tensor, gpu_device_, stream).success);
        ASSERT_TRUE(transfer.uploadFull(&ring_output, gpu_device_, stream).success);
        ASSERT_TRUE(transfer.uploadFull(&contiguous_output, gpu_device_, stream).success);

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
            nullptr, nullptr, &mpi_ctx_, cuda_ordinal_));

        ASSERT_TRUE(kernel.prepareDynamicAttnParams(
            kv_len, kv_len - seq_len, /*query_rows=*/1, stream));
        ASSERT_TRUE(kernel.compute_tensor(
            &q_tensor, &contiguous_k, &contiguous_v, &contiguous_output,
            /*batch_size=*/1, seq_len, kv_len,
            n_heads, n_kv_heads, head_dim,
            /*causal=*/true, /*window_size=*/-1,
            nullptr, nullptr, &mpi_ctx_, cuda_ordinal_));
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        const size_t output_bytes =
            static_cast<size_t>(seq_len) * q_cols * sizeof(float);
        std::vector<float> ring_result(
            static_cast<size_t>(seq_len) * q_cols);
        std::vector<float> contiguous_result(ring_result.size());
        ASSERT_EQ(
            cudaMemcpyAsync(
                ring_result.data(), ring_output.gpu_data_ptr(), output_bytes,
                cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(
            cudaMemcpyAsync(
                contiguous_result.data(),
                contiguous_output.gpu_data_ptr(), output_bytes,
                cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_EQ(
            std::memcmp(
                ring_result.data(), contiguous_result.data(), output_bytes),
            0)
            << "direct wrapped ring changed CUDA attention bytes for seq_len="
            << seq_len;
    }

    EXPECT_EQ(cudaFree(device_count), cudaSuccess);
    EXPECT_EQ(cudaFree(device_head), cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

/**
 * @brief Prove additive masks retain their logit units after QK scaling.
 *
 * Dyadic Q/K inputs make WMMA's dot product exact. One-hot value channels
 * expose independent softmax probabilities, including grouped keys, causal
 * tails, underflow, and a fully masked row. All three native KV formats and both
 * production prefill schedules replay captured graphs with poisoned scratch.
 * Comparing only CUDA schedules would miss a bias-scaling defect shared by
 * their score kernel, so the oracle computes logits independently in double.
 */
TEST_F(Test__CUDAFlashAttentionParity, FA2FiniteMaskIndependentProbabilityOracle)
{
    SKIP_IF_NO_CUDA();
    ASSERT_EQ(
        cudaStreamCreateWithFlags(&attention_stream_, cudaStreamNonBlocking),
        cudaSuccess);
    constexpr int rows = 17;
    constexpr int heads = 8;
    constexpr int kv_heads = 2;
    constexpr int partition_size = 256;

    enum class KVFormat { FP32, FP16, BF16 };
    enum class Schedule { Direct, ContextParallel };
    /** @brief Retire each captured executable before its bound allocations. */
    struct CapturedGraph
    {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t executable = nullptr;

        /** @brief Release the executable before the source graph on every exit. */
        ~CapturedGraph()
        {
            if (executable)
                cudaGraphExecDestroy(executable);
            if (graph)
                cudaGraphDestroy(graph);
        }
    };

    for (int width : {64, 128, 256})
    for (int kv : {33, 513})
    for (KVFormat format : {KVFormat::FP32, KVFormat::FP16, KVFormat::BF16})
    for (Schedule schedule : {Schedule::Direct, Schedule::ContextParallel})
    {
        SCOPED_TRACE(
            "width=" + std::to_string(width) + " kv=" + std::to_string(kv) +
            " format=" + std::to_string(static_cast<int>(format)) +
            " schedule=" + std::to_string(static_cast<int>(schedule)));
        const bool packed_native = format != KVFormat::FP32;
        const size_t outputs = static_cast<size_t>(rows) * heads * width;
        const size_t elements = static_cast<size_t>(kv) * kv_heads * width;
        const int partitions = (kv + partition_size - 1) / partition_size;
        const size_t summaries = static_cast<size_t>(rows) * heads * partitions;
        std::vector<float> query(outputs, 0.0f);
        std::vector<float> keys(elements, 0.0f);
        std::vector<float> values(elements, 0.0f);
        for (int row = 0; row < rows; ++row)
        for (int head = 0; head < heads; ++head)
            query[(static_cast<size_t>(row) * heads + head) * width] =
                static_cast<float>(row % 3 - 1) * 0.5f;
        for (int key = 0; key < kv; ++key)
        for (int head = 0; head < kv_heads; ++head)
        {
            const size_t base = (static_cast<size_t>(key) * kv_heads + head) * width;
            keys[base] = static_cast<float>(key % 7 - 3) * 0.25f;
            values[base + key % width] = 1.0f;
        }
        std::vector<uint16_t> keys_packed(elements);
        std::vector<uint16_t> values_packed(elements);
        for (size_t element = 0; element < elements; ++element)
        {
            // These small dyadic inputs are exact in both storage formats.
            keys_packed[element] = format == KVFormat::BF16
                ? static_cast<uint16_t>(std::bit_cast<uint32_t>(keys[element]) >> 16)
                : fp32_to_fp16(keys[element]);
            values_packed[element] = format == KVFormat::BF16
                ? static_cast<uint16_t>(std::bit_cast<uint32_t>(values[element]) >> 16)
                : fp32_to_fp16(values[element]);
        }
        std::vector<float> mask(static_cast<size_t>(rows) * kv);
        std::vector<double> expected(outputs, 0.0);
        for (int row = 0; row < rows; ++row)
        {
            std::vector<double> probabilities(kv, 0.0);
            double total = 0.0;
            for (int key = 0; key < kv; ++key)
            {
                const float bias = row == 5 || key % 23 == 11
                    ? -std::numeric_limits<float>::infinity()
                    : key % 29 == 13 ? -200.0f
                    : static_cast<float>((row + key) % 5 - 2) * 0.75f;
                mask[static_cast<size_t>(row) * kv + key] = bias;
                if (key <= kv - rows + row)
                {
                    const double dot =
                        static_cast<double>(query[static_cast<size_t>(row) * heads * width]) *
                        keys[static_cast<size_t>(key) * kv_heads * width];
                    probabilities[key] = std::exp(dot / std::sqrt(width) + bias);
                    total += probabilities[key];
                }
            }
            if (total == 0.0)
                continue;
            for (int key = 0; key < kv; ++key)
            for (int head = 0; head < heads; ++head)
                expected[(static_cast<size_t>(row) * heads + head) * width + key % width] +=
                    probabilities[key] / total;
        }

        ScopedCUDAAllocation q, k, v, o, bias, partial, maximum, denominator;
        const size_t output_bytes = outputs * sizeof(float);
        const size_t kv_bytes = elements * (packed_native ? sizeof(uint16_t) : sizeof(float));
        const size_t partial_bytes = outputs * partitions * sizeof(float);
        const size_t summary_bytes = summaries * sizeof(float);
        ASSERT_TRUE(q.allocate(output_bytes));
        ASSERT_TRUE(k.allocate(kv_bytes));
        ASSERT_TRUE(v.allocate(kv_bytes));
        ASSERT_TRUE(o.allocate(output_bytes));
        ASSERT_TRUE(bias.allocate(mask.size() * sizeof(float)));
        ASSERT_TRUE(partial.allocate(partial_bytes));
        ASSERT_TRUE(maximum.allocate(summary_bytes));
        ASSERT_TRUE(denominator.allocate(summary_bytes));
        const auto upload = [&](void *destination, const void *source, size_t bytes)
        {
            return cudaMemcpyAsync(
                destination, source, bytes, cudaMemcpyHostToDevice, attention_stream_);
        };
        ASSERT_EQ(upload(q.get(), query.data(), output_bytes), cudaSuccess);
        ASSERT_EQ(upload(k.get(), packed_native ? static_cast<const void *>(keys_packed.data())
                                              : keys.data(), kv_bytes), cudaSuccess);
        ASSERT_EQ(upload(v.get(), packed_native ? static_cast<const void *>(values_packed.data())
                                              : values.data(), kv_bytes), cudaSuccess);
        ASSERT_EQ(upload(bias.get(), mask.data(), mask.size() * sizeof(float)), cudaSuccess);

        const auto launch = [&]()
        {
            const auto native_direct = format == KVFormat::BF16
                ? cudaFlashAttn_prefill_fa2_bf16kv : cudaFlashAttn_prefill_fa2_fp16kv;
            const auto native_context = format == KVFormat::BF16
                ? cudaFlashAttn_prefill_fa2_bf16kv_context_parallel
                : cudaFlashAttn_prefill_fa2_fp16kv_context_parallel;
            if (schedule == Schedule::ContextParallel)
            {
                if (packed_native)
                    return native_context(
                        q.as<float>(), k.get(), v.get(), o.as<float>(),
                        partial.as<float>(), maximum.as<float>(), denominator.as<float>(),
                        1, rows, kv, heads, kv_heads, width, true, -1, kv - rows,
                        nullptr, bias.as<float>(), partition_size, partitions, partitions,
                        0, 0, nullptr, attention_stream_, cuda_ordinal_, 0, 0);
                return cudaFlashAttn_prefill_fa2_context_parallel(
                    q.as<float>(), k.as<float>(), v.as<float>(), o.as<float>(),
                    partial.as<float>(), maximum.as<float>(), denominator.as<float>(),
                    1, rows, kv, heads, kv_heads, width, true, -1, kv - rows,
                    nullptr, bias.as<float>(), partition_size, partitions, partitions,
                    0, 0, nullptr, attention_stream_, cuda_ordinal_, 0, 0);
            }
            if (packed_native)
                return native_direct(
                    q.as<float>(), k.get(), v.get(), o.as<float>(),
                    1, rows, kv, heads, kv_heads, width, true, -1, kv - rows,
                    nullptr, bias.as<float>(), attention_stream_, cuda_ordinal_, 0, 0);
            return cudaFlashAttn_prefill_fa2(
                q.as<float>(), k.as<float>(), v.as<float>(), o.as<float>(),
                1, rows, kv, heads, kv_heads, width, true, -1, kv - rows,
                nullptr, bias.as<float>(), attention_stream_, cuda_ordinal_, 0, 0);
        };
        ASSERT_EQ(launch(), 0);
        ASSERT_EQ(cudaStreamSynchronize(attention_stream_), cudaSuccess);
        CapturedGraph captured;
        ASSERT_EQ(
            cudaStreamBeginCapture(attention_stream_, cudaStreamCaptureModeGlobal),
            cudaSuccess);
        const int status = launch();
        ASSERT_EQ(cudaStreamEndCapture(attention_stream_, &captured.graph), cudaSuccess);
        ASSERT_EQ(status, 0);
        ASSERT_EQ(cudaGraphInstantiate(&captured.executable, captured.graph, 0), cudaSuccess);
        std::vector<float> observed(outputs);
        for (int replay = 0; replay < 2; ++replay)
        {
            // NaN poison must be overwritten even for completely masked rows.
            ASSERT_EQ(cudaMemsetAsync(o.get(), 0xff, output_bytes, attention_stream_), cudaSuccess);
            ASSERT_EQ(cudaMemsetAsync(partial.get(), 0xff, partial_bytes, attention_stream_), cudaSuccess);
            ASSERT_EQ(cudaMemsetAsync(maximum.get(), 0xff, summary_bytes, attention_stream_), cudaSuccess);
            ASSERT_EQ(cudaMemsetAsync(denominator.get(), 0xff, summary_bytes, attention_stream_), cudaSuccess);
            ASSERT_EQ(cudaGraphLaunch(captured.executable, attention_stream_), cudaSuccess);
            ASSERT_EQ(
                cudaMemcpyAsync(observed.data(), o.get(), output_bytes,
                                cudaMemcpyDeviceToHost, attention_stream_), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(attention_stream_), cudaSuccess);
            double maximum_error = 0.0;
            for (size_t element = 0; element < outputs; ++element)
            {
                ASSERT_TRUE(std::isfinite(observed[element]));
                maximum_error = std::max(
                    maximum_error, std::abs(observed[element] - expected[element]));
            }
            EXPECT_LT(maximum_error, 2.0e-6) << "captured replay " << replay;
        }
    }
}

/**
 * @brief Maximum finite FP16 values survive compact, poisoned captured replay.
 *
 * Constant columns have an independent closed-form attention result: every
 * causal weighted average equals that column's native value. Unsafeguarded
 * sixteen-key half accumulation would overflow at 65504. The installed kernel
 * must retain its binary V scaling, FP32 running state and four live summaries.
 * One retained graph crosses large/small device-owned context lengths while
 * unused summary capacity contains NaNs. Only terminal test observation waits.
 */
TEST_F(Test__CUDAFlashAttentionParity,
       SafeguardedFP16TensorPrefillExtremeValuesAndPoisonedCapturedReplay)
{
    SKIP_IF_NO_CUDA();
    constexpr int rows = 512, heads = 8, kv_heads = 1, width = 256;
    constexpr int capacity = 65536, partitions = capacity / 256;
    constexpr size_t guard_elements = 16;
    constexpr float guard = 123.0f;
    const size_t elements = size_t{rows} * heads * width;
    const size_t cache_elements = size_t{capacity} * kv_heads * width;
    const size_t summary_scalars = size_t{rows} * heads * partitions;
    const size_t summary_elements = summary_scalars * width;

    ScopedFA2QueryWarpGroupPolicy query_policy;
    ScopedFA2TileKVPolicy tile_policy;
    ScopedFA2HD256PVWarpPolicy pv_policy;
    query_policy.select(2);
    tile_policy.select(16);
    pv_policy.select(2);
    ASSERT_EQ(cudaStreamCreateWithFlags(&attention_stream_, cudaStreamNonBlocking), cudaSuccess);

    // Every admitted native entry must retain register-owned numerators. This
    // also catches a build-boundary change that introduces RDC call frames in
    // single-device, sharded-TP or replicated-TP head mappings.
    using TensorGeometry = llaminar2::cuda::tensor_prefill::HeadGeometry;
    for (const auto geometry : {TensorGeometry::Local8x1, TensorGeometry::Local12x2,
                               TensorGeometry::Local16x2, TensorGeometry::Local24x4,
                               TensorGeometry::Replicated8x2, TensorGeometry::Replicated12x4})
    {
        SCOPED_TRACE(static_cast<int>(geometry));
        const auto native = llaminar2::cuda::tensor_prefill::kernel(geometry);
        ASSERT_NE(native, nullptr);
        cudaFuncAttributes resources{};
        ASSERT_EQ(cudaFuncGetAttributes(&resources, reinterpret_cast<const void *>(native)), cudaSuccess);
        EXPECT_EQ(resources.localSizeBytes, 0u);
        EXPECT_EQ(resources.maxThreadsPerBlock, llaminar2::cuda::tensor_prefill::kThreads);
    }
    EXPECT_THROW((void)llaminar2::cuda::tensor_prefill::kernel(static_cast<TensorGeometry>(255)), std::invalid_argument);

    /** @brief Retire captured native handles even after a fatal test assertion. */
    struct GraphOwner
    {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t executable = nullptr;
        /** @brief Release executable references before their source graph. */
        ~GraphOwner()
        {
            if (executable) (void)cudaGraphExecDestroy(executable);
            if (graph) (void)cudaGraphDestroy(graph);
        }
    } graph;
    ScopedCUDAAllocation q, k, v, output, partial, maxima, denominators, params;
    ASSERT_TRUE(q.allocate(elements * sizeof(float)));
    ASSERT_TRUE(k.allocate(cache_elements * sizeof(uint16_t)));
    ASSERT_TRUE(v.allocate(cache_elements * sizeof(uint16_t)));
    ASSERT_TRUE(output.allocate((elements + guard_elements) * sizeof(float)));
    ASSERT_TRUE(partial.allocate((summary_elements + guard_elements) * sizeof(float)));
    ASSERT_TRUE(maxima.allocate((summary_scalars + guard_elements) * sizeof(float)));
    ASSERT_TRUE(denominators.allocate((summary_scalars + guard_elements) * sizeof(float)));
    ASSERT_TRUE(params.allocate(sizeof(attention::AttentionDeviceParams)));
    std::vector<float> queries(elements, 0.0f);
    std::vector<uint16_t> keys(cache_elements, 0), values(cache_elements, 0x7bffu);
    std::array<float, guard_elements> guards;
    guards.fill(guard);
    ASSERT_EQ(cudaMemcpyAsync(q.get(), queries.data(), queries.size() * sizeof(float),
                             cudaMemcpyHostToDevice, attention_stream_), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(k.get(), keys.data(), keys.size() * sizeof(uint16_t),
                             cudaMemcpyHostToDevice, attention_stream_), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(v.get(), values.data(), values.size() * sizeof(uint16_t),
                             cudaMemcpyHostToDevice, attention_stream_), cudaSuccess);
    attention::AttentionDeviceParams live{};
    live.kv_len = 8193;
    live.kv_stride = capacity;
    live.position_offset = live.kv_len - rows;
    live.mask_stride = capacity;
    ASSERT_EQ(cudaMemcpyAsync(params.get(), &live, sizeof(live),
                             cudaMemcpyHostToDevice, attention_stream_), cudaSuccess);
    /** @brief Bind all storage and geometry before capture; live state stays on device. */
    const auto launch = [&]() {
        return cudaFlashAttn_prefill_fa2_fp16kv_context_parallel(
            q.as<float>(), k.get(), v.get(), output.as<float>(), partial.as<float>(),
            maxima.as<float>(), denominators.as<float>(), 1, rows, capacity,
            heads, kv_heads, width, true, -1, 0, params.as<attention::AttentionDeviceParams>(),
            nullptr, 256, partitions, 4, 0, 1, nullptr, attention_stream_, cuda_ordinal_, 0, 0);
    };
    ASSERT_EQ(launch(), 0);
    ASSERT_EQ(cudaStreamSynchronize(attention_stream_), cudaSuccess);
    ASSERT_EQ(cudaStreamBeginCapture(attention_stream_, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    ASSERT_EQ(launch(), 0);
    ASSERT_EQ(cudaStreamEndCapture(attention_stream_, &graph.graph), cudaSuccess);
    ASSERT_EQ(cudaGraphInstantiate(&graph.executable, graph.graph, nullptr, nullptr, 0), cudaSuccess);

    size_t count = 0;
    ASSERT_EQ(cudaGraphGetNodes(graph.graph, nullptr, &count), cudaSuccess);
    std::vector<cudaGraphNode_t> nodes(count);
    ASSERT_EQ(cudaGraphGetNodes(graph.graph, nodes.data(), &count), cudaSuccess);
    int tensor_producers = 0;
    for (const auto node : nodes)
    {
        cudaGraphNodeType type;
        ASSERT_EQ(cudaGraphNodeGetType(node, &type), cudaSuccess);
        ASSERT_EQ(type, cudaGraphNodeTypeKernel) << "Captured attention contains non-kernel work";
        cudaKernelNodeParams captured{};
        ASSERT_EQ(cudaGraphKernelNodeGetParams(node, &captured), cudaSuccess);
        cudaFuncAttributes resources{};
        ASSERT_EQ(cudaFuncGetAttributes(&resources, captured.func), cudaSuccess);
        EXPECT_EQ(resources.localSizeBytes, 0u);
        if (captured.sharedMemBytes == 98368)
        {
            ++tensor_producers;
            EXPECT_EQ(captured.func, reinterpret_cast<void *>(llaminar2::cuda::tensor_prefill::kernel(TensorGeometry::Local8x1)));
            EXPECT_EQ(captured.blockDim.x, 256u);
            EXPECT_EQ(captured.gridDim.x, 32u);
            EXPECT_EQ(captured.gridDim.y, 4u);
        }
    }
    ASSERT_EQ(tensor_producers, 1) << "The installed safeguarded FP16 producer did not execute";

    for (const bool alternate_sign : {false, true})
    {
        for (size_t index = 0; index < values.size(); ++index)
            values[index] = alternate_sign && (index % width) % 2 ? 0xfbffu : 0x7bffu;
        ASSERT_EQ(cudaMemcpyAsync(v.get(), values.data(), values.size() * sizeof(uint16_t),
                                 cudaMemcpyHostToDevice, attention_stream_), cudaSuccess);
        std::array<std::vector<float>, 2> previous;
        for (const int visible : {65536, 8193, 65536, 8193})
        {
            SCOPED_TRACE(visible);
            live.kv_len = visible;
            live.position_offset = visible - rows;
            ASSERT_EQ(cudaMemcpyAsync(params.get(), &live, sizeof(live),
                                     cudaMemcpyHostToDevice, attention_stream_), cudaSuccess);
            for (const auto [buffer, extent] : {
                     std::pair{output.as<float>(), elements},
                     std::pair{partial.as<float>(), summary_elements},
                     std::pair{maxima.as<float>(), summary_scalars},
                     std::pair{denominators.as<float>(), summary_scalars}})
            {
                ASSERT_EQ(cudaMemsetAsync(buffer, 0xff, extent * sizeof(float), attention_stream_), cudaSuccess);
                ASSERT_EQ(cudaMemcpyAsync(buffer + extent, guards.data(), sizeof(guards),
                                         cudaMemcpyHostToDevice, attention_stream_), cudaSuccess);
            }
            ASSERT_EQ(cudaGraphLaunch(graph.executable, attention_stream_), cudaSuccess);
            std::vector<float> observed(elements + guard_elements);
            ASSERT_EQ(cudaMemcpyAsync(observed.data(), output.get(), observed.size() * sizeof(float),
                                     cudaMemcpyDeviceToHost, attention_stream_), cudaSuccess);
            std::array<std::array<float, guard_elements>, 3> scratch_guards{};
            const std::array<std::pair<float *, size_t>, 3> scratch{{
                {partial.as<float>(), summary_elements}, {maxima.as<float>(), summary_scalars},
                {denominators.as<float>(), summary_scalars}}};
            for (size_t index = 0; index < scratch.size(); ++index)
                ASSERT_EQ(cudaMemcpyAsync(scratch_guards[index].data(), scratch[index].first + scratch[index].second,
                                         sizeof(guards), cudaMemcpyDeviceToHost, attention_stream_), cudaSuccess);
            float unused_maximum = 0;
            ASSERT_EQ(cudaMemcpyAsync(&unused_maximum, maxima.as<float>() + 4, sizeof(float),
                                     cudaMemcpyDeviceToHost, attention_stream_), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(attention_stream_), cudaSuccess);
            EXPECT_TRUE(std::isnan(unused_maximum)) << "Unused admitted summary capacity was written";
            float maximum_error = 0;
            for (size_t index = 0; index < elements; ++index)
            {
                ASSERT_TRUE(std::isfinite(observed[index])) << index;
                const float expected = alternate_sign && (index % width) % 2 ? -65504.0f : 65504.0f;
                maximum_error = std::max(maximum_error, std::abs(observed[index] - expected));
            }
            // Final partial tiles and FP32 normalization may round by a few
            // ulps. This bound is below two parts per million at FP16 maximum.
            EXPECT_LE(maximum_error, 0.125f);
            for (size_t index = elements; index < observed.size(); ++index) EXPECT_EQ(observed[index], guard);
            for (const auto &bank : scratch_guards) for (const float value : bank) EXPECT_EQ(value, guard);
            auto &prior = previous[visible == capacity ? 0 : 1];
            if (prior.empty()) prior = observed;
            else EXPECT_EQ(std::memcmp(prior.data(), observed.data(), observed.size() * sizeof(float)), 0);
        }
    }
}

/**
 * @brief Larger/partial captured buckets preserve the qualified M512 arithmetic.
 *
 * Each reference chunk executes the installed tensor kernel with the identical
 * absolute query positions and native KV. The final reference chunk is padded
 * in its own allocation; only live rows are compared. Poisoned global guards
 * catch a rounded-up native tile writing outside the admitted query/summary
 * extents. Every sharded and replicated native head entry must actually appear
 * in the larger graph, rather than merely agree numerically by another path.
 */
TEST_F(Test__CUDAFlashAttentionParity, SafeguardedFP16TensorPrefillLargerBucketsMatchM512)
{
    SKIP_IF_NO_CUDA();
    constexpr int width = 256, capacity = 65536, partitions = capacity / 256;
    constexpr int summary_capacity = llaminar2::cuda::tensor_attention_policy::summaryCapacity(capacity);
    constexpr size_t guard_elements = 16;
    constexpr float guard = 123.0f;
    struct Heads { int query, kv, start, repetition; };
    constexpr std::array<Heads, 6> mappings{{
        {8, 1, 0, 0}, {12, 2, 0, 0}, {16, 2, 0, 0},
        {24, 4, 0, 0}, {8, 2, 8, 8}, {12, 4, 12, 6}}};
    ScopedFA2QueryWarpGroupPolicy query_policy;
    ScopedFA2TileKVPolicy tile_policy;
    ScopedFA2HD256PVWarpPolicy pv_policy;
    query_policy.select(2); tile_policy.select(16); pv_policy.select(2);
    ASSERT_EQ(cudaStreamCreateWithFlags(&attention_stream_, cudaStreamNonBlocking), cudaSuccess);
    /** Native graph handles retire before their preallocated operand owners. */
    struct GraphOwner {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        /** Release executable references before the source graph. */
        ~GraphOwner() { if (exec) (void)cudaGraphExecDestroy(exec); if (graph) (void)cudaGraphDestroy(graph); }
    };
    for (const int rows : {513, 1024, 2048, 4096})
    for (const auto heads : mappings)
    {
        SCOPED_TRACE("M=" + std::to_string(rows) + " heads=" + std::to_string(heads.query));
        const size_t row_elements = static_cast<size_t>(heads.query) * width;
        const size_t elements = static_cast<size_t>(rows) * row_elements;
        const size_t reference_elements = 512 * row_elements;
        const size_t kv_elements = size_t{capacity} * heads.kv * width;
        const size_t scalars = static_cast<size_t>(rows) * heads.query * summary_capacity;
        ScopedCUDAAllocation q, q_reference, k, v, output, reference, partial, maxima, denominators, params;
        ASSERT_TRUE(q.allocate(elements * sizeof(float)));
        ASSERT_TRUE(q_reference.allocate(reference_elements * sizeof(float)));
        ASSERT_TRUE(k.allocate(kv_elements * sizeof(uint16_t)));
        ASSERT_TRUE(v.allocate(kv_elements * sizeof(uint16_t)));
        ASSERT_TRUE(output.allocate((elements + guard_elements) * sizeof(float)));
        ASSERT_TRUE(reference.allocate(reference_elements * sizeof(float)));
        ASSERT_TRUE(partial.allocate((scalars * width + guard_elements) * sizeof(float)));
        ASSERT_TRUE(maxima.allocate((scalars + guard_elements) * sizeof(float)));
        ASSERT_TRUE(denominators.allocate((scalars + guard_elements) * sizeof(float)));
        ASSERT_TRUE(params.allocate(sizeof(attention::AttentionDeviceParams)));
        auto queries = randomFP32(elements);
        auto keys_fp32 = randomFP32(kv_elements), values_fp32 = randomFP32(kv_elements);
        std::vector<uint16_t> keys(kv_elements), values(kv_elements);
        for (size_t i = 0; i < kv_elements; ++i) {
            keys[i] = fp32_to_fp16(keys_fp32[i] * 0.25f);
            values[i] = fp32_to_fp16(values_fp32[i] * 0.25f);
        }
        for (float &query : queries) query *= 0.25f;
        ASSERT_EQ(cudaMemcpyAsync(q.get(), queries.data(), elements * sizeof(float), cudaMemcpyHostToDevice, attention_stream_), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(k.get(), keys.data(), keys.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, attention_stream_), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(v.get(), values.data(), values.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, attention_stream_), cudaSuccess);
        /** Capture one complete transaction with immutable operands and one live parameter owner. */
        const auto capture = [&](GraphOwner &owner, int query_rows, float *queries_device, float *result) {
            if (cudaStreamBeginCapture(attention_stream_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
            const int submitted = cudaFlashAttn_prefill_fa2_fp16kv_context_parallel(
                queries_device, k.get(), v.get(), result, partial.as<float>(), maxima.as<float>(), denominators.as<float>(),
                1, query_rows, capacity, heads.query, heads.kv, width, true, -1, 0,
                params.as<attention::AttentionDeviceParams>(), nullptr, 256, partitions, 4, 0, 1, nullptr,
                attention_stream_, cuda_ordinal_, heads.start, heads.repetition);
            const auto ended = cudaStreamEndCapture(attention_stream_, &owner.graph);
            return submitted == 0 && ended == cudaSuccess &&
                cudaGraphInstantiate(&owner.exec, owner.graph, nullptr, nullptr, 0) == cudaSuccess;
        };
        GraphOwner large_graph, reference_graph;
        ASSERT_TRUE(capture(large_graph, rows, q.as<float>(), output.as<float>()));
        ASSERT_TRUE(capture(reference_graph, 512, q_reference.as<float>(), reference.as<float>()));
        const auto selected = llaminar2::cuda::tensor_prefill::selectHeadGeometry({
            .batch_size = 1, .query_rows = rows, .head_dim = width,
            .query_heads = heads.query, .kv_heads = heads.kv, .head_start = heads.start,
            .gqa_repetition = heads.repetition, .kv_format = TensorType::FP16,
            .visibility = attention::AttentionVisibilityPolicy::CausalFullContext});
        ASSERT_TRUE(selected);
        size_t count = 0;
        ASSERT_EQ(cudaGraphGetNodes(large_graph.graph, nullptr, &count), cudaSuccess);
        std::vector<cudaGraphNode_t> nodes(count);
        ASSERT_EQ(cudaGraphGetNodes(large_graph.graph, nodes.data(), &count), cudaSuccess);
        int tensor_nodes = 0;
        for (const auto node : nodes) {
            cudaGraphNodeType type;
            ASSERT_EQ(cudaGraphNodeGetType(node, &type), cudaSuccess);
            ASSERT_EQ(type, cudaGraphNodeTypeKernel);
            cudaKernelNodeParams native{};
            ASSERT_EQ(cudaGraphKernelNodeGetParams(node, &native), cudaSuccess);
            if (native.func != reinterpret_cast<void *>(llaminar2::cuda::tensor_prefill::kernel(*selected))) continue;
            ++tensor_nodes;
            EXPECT_EQ(native.sharedMemBytes, 98368U);
            EXPECT_EQ(native.gridDim.y, static_cast<unsigned>((rows + 127) / 128));
            cudaFuncAttributes resources{};
            ASSERT_EQ(cudaFuncGetAttributes(&resources, native.func), cudaSuccess);
            EXPECT_EQ(resources.localSizeBytes, 0U);
        }
        ASSERT_EQ(tensor_nodes, 1);
        std::array<float, guard_elements> guards; guards.fill(guard);
        std::vector<float> actual(elements + guard_elements), expected(elements), chunk(reference_elements);
        std::vector<float> padded_queries(reference_elements);
        for (const int visible : {8192, 8193, 65536, 8193}) {
            SCOPED_TRACE(visible);
            attention::AttentionDeviceParams live{.kv_len = visible, .kv_stride = capacity,
                .position_offset = visible - rows, .mask_stride = capacity};
            ASSERT_EQ(cudaMemcpyAsync(params.get(), &live, sizeof(live), cudaMemcpyHostToDevice, attention_stream_), cudaSuccess);
            ASSERT_EQ(cudaMemsetAsync(output.get(), 0xff, elements * sizeof(float), attention_stream_), cudaSuccess);
            for (const auto [buffer, extent] : {std::pair{output.as<float>(), elements},
                std::pair{partial.as<float>(), scalars * width}, std::pair{maxima.as<float>(), scalars},
                std::pair{denominators.as<float>(), scalars}})
                ASSERT_EQ(cudaMemcpyAsync(buffer + extent, guards.data(), sizeof(guards), cudaMemcpyHostToDevice, attention_stream_), cudaSuccess);
            ASSERT_EQ(cudaGraphLaunch(large_graph.exec, attention_stream_), cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(actual.data(), output.get(), actual.size() * sizeof(float), cudaMemcpyDeviceToHost, attention_stream_), cudaSuccess);
            std::array<std::array<float, guard_elements>, 3> scratch_guards{};
            const std::array<std::pair<float *, size_t>, 3> scratch{{
                {partial.as<float>(), scalars * width}, {maxima.as<float>(), scalars}, {denominators.as<float>(), scalars}}};
            for (size_t i = 0; i < scratch.size(); ++i)
                ASSERT_EQ(cudaMemcpyAsync(scratch_guards[i].data(), scratch[i].first + scratch[i].second,
                    sizeof(guards), cudaMemcpyDeviceToHost, attention_stream_), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(attention_stream_), cudaSuccess);
            for (int begin = 0; begin < rows; begin += 512) {
                const int live_rows = std::min(512, rows - begin);
                std::fill(padded_queries.begin(), padded_queries.end(), 0.0f);
                std::copy_n(queries.data() + static_cast<size_t>(begin) * row_elements, static_cast<size_t>(live_rows) * row_elements, padded_queries.data());
                live.position_offset = visible - rows + begin;
                ASSERT_EQ(cudaMemcpyAsync(q_reference.get(), padded_queries.data(), padded_queries.size() * sizeof(float), cudaMemcpyHostToDevice, attention_stream_), cudaSuccess);
                ASSERT_EQ(cudaMemcpyAsync(params.get(), &live, sizeof(live), cudaMemcpyHostToDevice, attention_stream_), cudaSuccess);
                ASSERT_EQ(cudaGraphLaunch(reference_graph.exec, attention_stream_), cudaSuccess);
                ASSERT_EQ(cudaMemcpyAsync(chunk.data(), reference.get(), chunk.size() * sizeof(float), cudaMemcpyDeviceToHost, attention_stream_), cudaSuccess);
                ASSERT_EQ(cudaStreamSynchronize(attention_stream_), cudaSuccess);
                std::copy_n(chunk.data(), static_cast<size_t>(live_rows) * row_elements, expected.data() + static_cast<size_t>(begin) * row_elements);
            }
            ASSERT_EQ(std::memcmp(actual.data(), expected.data(), elements * sizeof(float)), 0);
            for (const float value : expected) ASSERT_TRUE(std::isfinite(value));
            for (size_t i = elements; i < actual.size(); ++i) EXPECT_EQ(actual[i], guard);
            for (const auto &bank : scratch_guards) for (const float value : bank) EXPECT_EQ(value, guard);
        }
    }
}

/**
 * @brief A saturated M4096 grid retains the native tensor body in production capture.
 *
 * The actual compute_tensor path admits only 32 physical slots despite a 64K
 * KV envelope. A retained conditional graph consumes a device-owned length,
 * crosses the compact partition boundary, then returns to the short prefix.
 * Compare every output byte with the explicit native numerical transaction;
 * an undersized physical arena must reject before submitting either body.
 */
TEST_F(Test__CUDAFlashAttentionParity, SafeguardedFP16TensorPrefillAutomaticLargeGridUsesCompactArena)
{
    SKIP_IF_NO_CUDA();
    constexpr int rows = 4096, heads = 24, kv_heads = 4, width = 256, capacity = 65536;
    constexpr int logical_partitions = capacity / 256;
    const size_t elements = size_t{rows} * heads * width;
    const size_t kv_elements = size_t{capacity} * kv_heads * width;
    ScopedFA2QueryWarpGroupPolicy query_policy;
    ScopedFA2TileKVPolicy tile_policy;
    ScopedFA2HD256PVWarpPolicy pv_policy;
    query_policy.select(0); tile_policy.select(0); pv_policy.select(0);
    ScopedEnvironmentVariable perf_stats("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();
    ASSERT_EQ(cudaStreamCreateWithFlags(&attention_stream_, cudaStreamNonBlocking), cudaSuccess);
    cudaDeviceProp properties{};
    ASSERT_EQ(cudaGetDeviceProperties(&properties, cuda_ordinal_), cudaSuccess);
    const attention::AttentionExecutionPolicy automatic{
        .prefill_parallel_axis = attention::AttentionPrefillParallelAxis::GeometrySelected};
    const attention::AttentionPrefillCaptureGeometry capture_geometry{
        .batch_size = 1, .query_rows = rows, .local_query_heads = heads, .head_dim = width,
        .kv_capacity = capacity, .execution_policy = automatic, .native_kv_format = TensorType::FP16,
        .visibility = attention::AttentionVisibilityPolicy::CausalFullContext, .visible_kv_heads = kv_heads};
    const auto plan = llaminar2::cuda::fa2_policy::selectFA2PrefillParallelPlan({
        .batch_size = 1, .query_rows = rows, .local_query_heads = heads, .head_dim = width,
        .kv_capacity = capacity, .sm_count = properties.multiProcessorCount,
        .requested_axis = automatic.prefill_parallel_axis, .visible_kv_heads = kv_heads,
        .native_kv_format = TensorType::FP16,
        .visibility = attention::AttentionVisibilityPolicy::CausalFullContext});
    ASSERT_TRUE(plan.valid);
    ASSERT_TRUE(plan.usesDeviceAdaptiveParallelism());
    EXPECT_EQ(plan.summary_capacity, 32);
    EXPECT_EQ(plan.max_context_partitions, logical_partitions);
    ScopedCUDAAllocation q, k, v, output, reference, params, count;
    ASSERT_TRUE(q.allocate(elements * sizeof(float)));
    ASSERT_TRUE(k.allocate(kv_elements * sizeof(uint16_t)));
    ASSERT_TRUE(v.allocate(kv_elements * sizeof(uint16_t)));
    ASSERT_TRUE(output.allocate(elements * sizeof(float)));
    ASSERT_TRUE(reference.allocate(elements * sizeof(float)));
    ASSERT_TRUE(params.allocate(sizeof(attention::AttentionDeviceParams)));
    ASSERT_TRUE(count.allocate(sizeof(int)));
    auto queries = randomFP32(elements), key_values = randomFP32(kv_elements), value_values = randomFP32(kv_elements);
    std::vector<uint16_t> keys(kv_elements), values(kv_elements);
    for (float &value : queries) value *= 0.25f;
    for (size_t i = 0; i < kv_elements; ++i) {
        keys[i] = fp32_to_fp16(key_values[i] * 0.25f);
        values[i] = fp32_to_fp16(value_values[i] * 0.25f);
    }
    ASSERT_EQ(cudaMemcpyAsync(q.get(), queries.data(), elements * sizeof(float), cudaMemcpyHostToDevice, attention_stream_), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(k.get(), keys.data(), keys.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, attention_stream_), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(v.get(), values.data(), values.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, attention_stream_), cudaSuccess);
    GpuTensorView query(q.get(), rows, heads * width, TensorType::FP32, gpu_device_);
    GpuTensorView key(k.get(), capacity, kv_heads * width, TensorType::FP16, gpu_device_);
    GpuTensorView value(v.get(), capacity, kv_heads * width, TensorType::FP16, gpu_device_);
    GpuTensorView result(output.get(), rows, heads * width, TensorType::FP32, gpu_device_);
    llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> kernel(cuda_ordinal_);
    kernel.setGPUStream(attention_stream_);
    auto requirements = kernel.getWorkspaceRequirements(1, heads, width);
    for (const auto [name, bytes] : {
        std::pair{llaminar2::cuda::AttentionWorkspaceBuffers::PARTIAL_OUTPUT, plan.partial_output_bytes},
        std::pair{llaminar2::cuda::AttentionWorkspaceBuffers::PARTIAL_M, plan.partial_m_bytes},
        std::pair{llaminar2::cuda::AttentionWorkspaceBuffers::PARTIAL_L, plan.partial_l_bytes}})
        for (auto &buffer : requirements.buffers) if (buffer.name == name) buffer.size_bytes = bytes;
    const auto compute = [&](auto &selected_kernel) {
        return selected_kernel.compute_tensor(&query, &key, &value, &result, 1, rows, 8192,
            heads, kv_heads, width, true, -1, nullptr, nullptr, &mpi_ctx_, cuda_ordinal_,
            0, heads, kv_heads, 0, automatic);
    };
    auto undersized = requirements;
    for (auto &buffer : undersized.buffers)
        if (buffer.name == llaminar2::cuda::AttentionWorkspaceBuffers::PARTIAL_OUTPUT)
            buffer.size_bytes = plan.partial_output_bytes - sizeof(float);
    {
        DeviceWorkspaceManager small(gpu_device_, undersized.total_bytes_with_alignment() + 4096);
        ASSERT_TRUE(small.allocate(undersized));
        llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32> rejected(cuda_ordinal_);
        rejected.setGPUStream(attention_stream_); rejected.bindWorkspace(&small);
        ASSERT_TRUE(rejected.prepareDynamicAttnParams(8192, 8192 - rows, 1, attention_stream_, capacity));
        EXPECT_FALSE(compute(rejected));
    }
    // The rejection and retained graphs never run concurrently. Retire the
    // small arena before admitting the full production workspace.
    DeviceWorkspaceManager workspace(gpu_device_, requirements.total_bytes_with_alignment() + 4096);
    ASSERT_TRUE(workspace.allocate(requirements));
    kernel.bindWorkspace(&workspace);
    auto *partial = static_cast<float *>(workspace.getBuffer(llaminar2::cuda::AttentionWorkspaceBuffers::PARTIAL_OUTPUT));
    auto *maxima = static_cast<float *>(workspace.getBuffer(llaminar2::cuda::AttentionWorkspaceBuffers::PARTIAL_M));
    auto *denominators = static_cast<float *>(workspace.getBuffer(llaminar2::cuda::AttentionWorkspaceBuffers::PARTIAL_L));
    ASSERT_NE(partial, nullptr);
    ASSERT_NE(maxima, nullptr);
    ASSERT_NE(denominators, nullptr);
    ASSERT_TRUE(kernel.prepareDynamicAttnParams(8192, 8192 - rows, 1, attention_stream_, capacity));
    ASSERT_TRUE(compute(kernel));
    ASSERT_EQ(cudaStreamSynchronize(attention_stream_), cudaSuccess);
    /** Retire captured references before the persistent workspace and operands. */
    struct GraphOwner {
        cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
        /** Release the executable before its source graph. */
        ~GraphOwner() { if (exec) (void)cudaGraphExecDestroy(exec); if (graph) (void)cudaGraphDestroy(graph); }
    } retained;
    {
        GraphCaptureGuard guard;
        ASSERT_EQ(cudaStreamBeginCapture(attention_stream_, cudaStreamCaptureModeGlobal), cudaSuccess);
        ASSERT_TRUE(kernel.prepareDynamicAttnParamsFromDeviceSequenceState(count.as<int>(), rows, 1,
            attention_stream_, capacity, nullptr, capture_geometry));
        ASSERT_TRUE(compute(kernel));
        ASSERT_EQ(cudaStreamEndCapture(attention_stream_, &retained.graph), cudaSuccess);
    }
    ASSERT_EQ(cudaGraphInstantiate(&retained.exec, retained.graph, nullptr, nullptr, 0), cudaSuccess);
    std::vector<float> actual(elements), expected(elements);
    for (const int visible : {8192, 65536, 8193, 8192}) {
        ASSERT_EQ(cudaMemcpyAsync(count.get(), &visible, sizeof(visible), cudaMemcpyHostToDevice, attention_stream_), cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(retained.exec, attention_stream_), cudaSuccess);
        attention::AttentionDeviceParams live{.kv_len = visible, .kv_stride = capacity,
            .position_offset = visible - rows, .mask_stride = capacity};
        ASSERT_EQ(cudaMemcpyAsync(params.get(), &live, sizeof(live), cudaMemcpyHostToDevice, attention_stream_), cudaSuccess);
        // The stream orders the independent reference after the production
        // replay. Poison all shared scratch so the reference has to rebuild its
        // own partials; the two output buffers remain physically distinct.
        ASSERT_EQ(cudaMemsetAsync(partial, 0xff, plan.partial_output_bytes, attention_stream_), cudaSuccess);
        ASSERT_EQ(cudaMemsetAsync(maxima, 0xff, plan.partial_m_bytes, attention_stream_), cudaSuccess);
        ASSERT_EQ(cudaMemsetAsync(denominators, 0xff, plan.partial_l_bytes, attention_stream_), cudaSuccess);
        ASSERT_EQ(cudaFlashAttn_prefill_fa2_fp16kv_context_parallel(q.as<float>(), k.get(), v.get(), reference.as<float>(),
            partial, maxima, denominators, 1, rows, capacity, heads, kv_heads,
            width, true, -1, 0, params.as<attention::AttentionDeviceParams>(), nullptr, 256, logical_partitions,
            4, 0, 1, nullptr, attention_stream_, cuda_ordinal_, 0, 0), 0);
        ASSERT_EQ(cudaMemcpyAsync(actual.data(), output.get(), elements * sizeof(float), cudaMemcpyDeviceToHost, attention_stream_), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(expected.data(), reference.get(), elements * sizeof(float), cudaMemcpyDeviceToHost, attention_stream_), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(attention_stream_), cudaSuccess);
        ASSERT_EQ(std::memcmp(actual.data(), expected.data(), elements * sizeof(float)), 0) << visible;
        for (const float number : actual) ASSERT_TRUE(std::isfinite(number));
    }
    const auto records = PerfStatsCollector::snapshot({"gpu_graph_inventory"});
    EXPECT_TRUE(std::any_of(records.begin(), records.end(), [](const auto &record) {
        return record.name == "cuda_fa2_parallel_plan_selections" &&
            record.tags.at("query_rows") == "4096" && record.tags.at("summary_layout") == "tensor_compact_four" &&
            record.tags.at("summary_capacity") == "32" && record.tags.at("selected_axis") == "device_adaptive";
    }));
}

#else // !HAVE_CUDA

TEST_F(Test__CUDAFlashAttentionParity, SkipWithoutCUDA)
{
    GTEST_SKIP() << "CUDA not available";
}

#endif

#ifdef HAVE_CUDA
/** @test Direct FP32 admission retains exact global GQA mapping, not local divisibility. */
TEST_F(Test__CUDAFlashAttentionParity, Qwen4ExpTP8DirectFP32ReplicatedHeadMapping)
{
    SKIP_IF_NO_CUDA();
    llaminar2::test::proveReplicatedGQADirectGuard<llaminar2::cuda::CUDAFlashAttentionKernelT<ActivationPrecision::FP32>>(gpu_device_);
}
/** @test Actual captured attention stage retains odd local Q3 over the original full two-KV bank. */
TEST_F(Test__CUDAFlashAttentionParity, Qwen4ExpTP8CapturedReplicatedHeadMapping)
{
    SKIP_IF_NO_CUDA();
    for(const int head_start:{0,3,6,9,12,15,18,21})
        for(const int rows:{1,3})
        {
            runCapturedAppendThenAttentionFP16CacheQwen36RoPEOnReadRowsMatchSerialDecode(
                rows,5,3,2,256,"QFN TP8 Q3/fullKV2 original global mapping",ActivationPrecision::FP16,head_start,12);
            if(::testing::Test::HasFatalFailure())return;
        }
}

/** @test GQA-grouped native-KV decode is 0-ULP byte-identical to per-head GQA_SUB=1 across all dtypes, head dims, GQA subgroups, ring wraps, and row modes. */
TEST_F(Test__CUDAFlashAttentionParity, GQAGroupedNativeKVDecodeZeroULPAndEdgeCases)
{
    SKIP_IF_NO_CUDA();
    ASSERT_EQ(cudaSetDevice(cuda_ordinal_), cudaSuccess);
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    auto destroy_stream = [&]() {
        if (stream)
        {
            (void)cudaStreamDestroy(stream);
            stream = nullptr;
        }
    };

    struct CaseSpec
    {
        int n_heads;
        int n_kv_heads;
        int head_dim;
        int kv_len;
        int num_splits;
        int head_start;
        int gqa_n_rep;
        int ring_origin;
        int ring_cap;
    };

    const std::vector<CaseSpec> cases = {
        {12, 1, 256, 595, 27, 0, 0, 0, 0},       // Qwen4Exp blk.48 TP=2 G=12 -> GQA_SUB=12 (27-split)
        {12, 1, 256, 2048, 82, 0, 0, 0, 0},      // Qwen4Exp blk.48 TP=2 G=12 -> GQA_SUB=12 (82-split SM-wave!)
        {8, 1, 256, 2048, 82, 0, 0, 0, 0},       // G=8 HD256 -> GQA_SUB=8 (82-split)
        {6, 1, 256, 595, 27, 0, 0, 0, 0},        // G=6 -> GQA_SUB=6 (27-split)
        {6, 1, 256, 2048, 82, 0, 0, 0, 0},       // G=6 -> GQA_SUB=6 (82-split)
        {3, 2, 256, 595, 16, 3, 12, 0, 0},       // TP=8 replicated shard -> GQA_SUB=3
        {4, 2, 128, 300, 16, 2, 4, 0, 0},        // Misaligned head_start=2 -> GQA_SUB=2
        {2, 1, 64, 17, 4, 1, 12, 0, 0},          // Odd head_start=1 -> GQA_SUB=1
        {12, 1, 256, 1, 82, 0, 0, 0, 0},         // kv_len=1 edge (high split cap)
        {12, 1, 256, 15, 82, 0, 0, 0, 0},        // kv_len < 16 single-split edge
        {12, 1, 256, 16, 82, 0, 0, 0, 0},        // kv_len == 16 boundary
        {8, 2, 128, 2048, 24, 0, 0, 37, 2048},   // Ring wrap G=4 HD128
        {8, 1, 128, 2048, 82, 0, 0, 19, 2048},   // Ring wrap G=8 HD128 82-split
        {6, 1, 64, 512, 16, 0, 0, 509, 512},     // Ring wrap G=6 HD64
        {12, 1, 64, 2048, 82, 0, 0, 77, 2048},   // Ring wrap G=12 HD64 82-split
    };

    std::mt19937 rng(20261211);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

    for (const TensorType cache_type : {TensorType::FP16, TensorType::BF16, TensorType::FP32})
    {
        for (const auto &c : cases)
        {
            const int kv_rows_phys = c.ring_cap > 0 ? c.ring_cap : c.kv_len;
            const size_t q_elems = static_cast<size_t>(c.n_heads) * c.head_dim;
            const size_t kv_elems = static_cast<size_t>(kv_rows_phys) * c.n_kv_heads * c.head_dim;
            std::vector<float> h_Q(q_elems), h_K_f32(kv_elems), h_V_f32(kv_elems);
            for (float &v : h_Q) v = dist(rng);
            for (float &v : h_K_f32) v = dist(rng);
            for (float &v : h_V_f32) v = dist(rng);

            const size_t elem_bytes = (cache_type == TensorType::FP32) ? 4u : 2u;
            std::vector<uint8_t> h_K_raw(kv_elems * elem_bytes), h_V_raw(kv_elems * elem_bytes);
            if (cache_type == TensorType::FP32)
            {
                std::memcpy(h_K_raw.data(), h_K_f32.data(), kv_elems * 4u);
                std::memcpy(h_V_raw.data(), h_V_f32.data(), kv_elems * 4u);
            }
            else if (cache_type == TensorType::FP16)
            {
                auto *kh = reinterpret_cast<uint16_t *>(h_K_raw.data());
                auto *vh = reinterpret_cast<uint16_t *>(h_V_raw.data());
                for (size_t i = 0; i < kv_elems; ++i)
                {
                    kh[i] = fp32_to_fp16(h_K_f32[i]);
                    vh[i] = fp32_to_fp16(h_V_f32[i]);
                }
            }
            else
            {
                auto *kb = reinterpret_cast<uint16_t *>(h_K_raw.data());
                auto *vb = reinterpret_cast<uint16_t *>(h_V_raw.data());
                for (size_t i = 0; i < kv_elems; ++i)
                {
                    uint32_t uk = std::bit_cast<uint32_t>(h_K_f32[i]);
                    uint32_t uv = std::bit_cast<uint32_t>(h_V_f32[i]);
                    kb[i] = static_cast<uint16_t>(uk >> 16);
                    vb[i] = static_cast<uint16_t>(uv >> 16);
                }
            }

            float *d_Q = nullptr, *d_O = nullptr, *d_O_ref = nullptr;
            float *d_Op = nullptr, *d_mp = nullptr, *d_lp = nullptr;
            void *d_K = nullptr, *d_V = nullptr;
            attention::AttentionDeviceParams *d_params = nullptr;
            ASSERT_EQ(cudaMalloc(&d_Q, q_elems * sizeof(float)), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&d_O, q_elems * sizeof(float)), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&d_O_ref, q_elems * sizeof(float)), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&d_Op, static_cast<size_t>(c.n_heads) * c.num_splits * c.head_dim * sizeof(float)), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&d_mp, static_cast<size_t>(c.n_heads) * c.num_splits * sizeof(float)), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&d_lp, static_cast<size_t>(c.n_heads) * c.num_splits * sizeof(float)), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&d_K, h_K_raw.size()), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&d_V, h_V_raw.size()), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&d_params, sizeof(attention::AttentionDeviceParams)), cudaSuccess);

            ASSERT_EQ(cudaMemcpyAsync(d_Q, h_Q.data(), q_elems * sizeof(float), cudaMemcpyHostToDevice, stream), cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(d_K, h_K_raw.data(), h_K_raw.size(), cudaMemcpyHostToDevice, stream), cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(d_V, h_V_raw.data(), h_V_raw.size(), cudaMemcpyHostToDevice, stream), cudaSuccess);
            attention::AttentionDeviceParams h_params{};
            h_params.kv_len = c.kv_len;
            h_params.kv_stride = kv_rows_phys;
            h_params.ring_row_origin = c.ring_origin;
            h_params.ring_row_capacity = c.ring_cap;
            ASSERT_EQ(cudaMemcpyAsync(d_params, &h_params, sizeof(h_params), cudaMemcpyHostToDevice, stream), cudaSuccess);

            auto launch_ordinary = [&](const float *q_ptr, float *o_ptr, int heads, int h_start, int gqa_rep) -> int {
                if (cache_type == TensorType::FP32)
                    return cudaFlashAttn_decode_fp32(
                        q_ptr, static_cast<const float *>(d_K), static_cast<const float *>(d_V), o_ptr,
                        d_Op, d_mp, d_lp, 1, c.kv_len, heads, c.n_kv_heads, c.head_dim,
                        c.num_splits, d_params, stream, cuda_ordinal_, h_start, gqa_rep);
                if (cache_type == TensorType::FP16)
                    return cudaFlashAttn_decode_fp16kv(
                        q_ptr, d_K, d_V, o_ptr, d_Op, d_mp, d_lp, 1, c.kv_len,
                        heads, c.n_kv_heads, c.head_dim, c.num_splits, d_params,
                        stream, cuda_ordinal_, h_start, gqa_rep);
                return cudaFlashAttn_decode_bf16kv(
                    q_ptr, d_K, d_V, o_ptr, d_Op, d_mp, d_lp, 1, c.kv_len,
                    heads, c.n_kv_heads, c.head_dim, c.num_splits, d_params,
                    stream, cuda_ordinal_, h_start, gqa_rep);
            };

            ASSERT_EQ(launch_ordinary(d_Q, d_O, c.n_heads, c.head_start, c.gqa_n_rep), 0);

            // Reference: invoke 1 head at a time (forces GQA_SUB=1) with exact global head index.
            const int eff_gqa = (c.gqa_n_rep > 0) ? c.gqa_n_rep : (c.n_heads / c.n_kv_heads);
            const int base_off = (c.gqa_n_rep > 0) ? c.head_start : 0;
            for (int h = 0; h < c.n_heads; ++h)
            {
                ASSERT_EQ(launch_ordinary(
                    d_Q + static_cast<size_t>(h) * c.head_dim,
                    d_O_ref + static_cast<size_t>(h) * c.head_dim,
                    1, base_off + h, eff_gqa), 0);
            }

            std::vector<float> out_gqa(q_elems), out_ref(q_elems);
            ASSERT_EQ(cudaMemcpyAsync(out_gqa.data(), d_O, q_elems * sizeof(float), cudaMemcpyDeviceToHost, stream), cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(out_ref.data(), d_O_ref, q_elems * sizeof(float), cudaMemcpyDeviceToHost, stream), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

            EXPECT_EQ(std::memcmp(out_gqa.data(), out_ref.data(), q_elems * sizeof(float)), 0)
                << "0-ULP mismatch type=" << static_cast<int>(cache_type)
                << " H=" << c.n_heads << " KVH=" << c.n_kv_heads
                << " D=" << c.head_dim << " kv=" << c.kv_len
                << " hstart=" << c.head_start << " rep=" << c.gqa_n_rep;
            for (float v : out_gqa) ASSERT_TRUE(std::isfinite(v));

            (void)cudaFree(d_Q); (void)cudaFree(d_O); (void)cudaFree(d_O_ref);
            (void)cudaFree(d_Op); (void)cudaFree(d_mp); (void)cudaFree(d_lp);
            (void)cudaFree(d_K); (void)cudaFree(d_V); (void)cudaFree(d_params);
        }
    }

    // SharedKVVerifier M=8 vs serial M=1 (G=12, HD256, FP16, 82-split) 0-ULP check.
    for (int splits_case : {27, 82})
    {
        constexpr int M = 8, H = 12, KVH = 1, D = 256, KV_MAX = 2056;
        const int SPLITS = splits_case;
        const size_t q_elems = static_cast<size_t>(M) * H * D;
        const size_t kv_elems = static_cast<size_t>(KV_MAX) * KVH * D;
        std::vector<float> h_Q(q_elems);
        std::vector<uint16_t> h_K(kv_elems), h_V(kv_elems);
        for (float &v : h_Q) v = dist(rng);
        for (size_t i = 0; i < kv_elems; ++i)
        {
            h_K[i] = fp32_to_fp16(dist(rng));
            h_V[i] = fp32_to_fp16(dist(rng));
        }
        std::vector<attention::AttentionDeviceParams> h_params(M);
        for (int r = 0; r < M; ++r)
        {
            h_params[r].kv_len = 2049 + r;
            h_params[r].kv_stride = KV_MAX;
        }
        float *d_Q = nullptr, *d_O_grp = nullptr, *d_O_ser = nullptr;
        float *d_Op = nullptr, *d_mp = nullptr, *d_lp = nullptr;
        void *d_K = nullptr, *d_V = nullptr;
        attention::AttentionDeviceParams *d_params = nullptr;
        ASSERT_EQ(cudaMalloc(&d_Q, q_elems * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_O_grp, q_elems * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_O_ser, q_elems * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_Op, static_cast<size_t>(M) * H * SPLITS * D * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_mp, static_cast<size_t>(M) * H * SPLITS * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_lp, static_cast<size_t>(M) * H * SPLITS * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_K, kv_elems * sizeof(uint16_t)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_V, kv_elems * sizeof(uint16_t)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_params, M * sizeof(attention::AttentionDeviceParams)), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(d_Q, h_Q.data(), q_elems * sizeof(float), cudaMemcpyHostToDevice, stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(d_K, h_K.data(), kv_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(d_V, h_V.data(), kv_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(d_params, h_params.data(), M * sizeof(attention::AttentionDeviceParams), cudaMemcpyHostToDevice, stream), cudaSuccess);

        ASSERT_EQ(cudaFlashAttn_decode_nativekv_grouped_verifier_rows(
            TensorType::FP16, d_Q, d_K, d_V, d_O_grp, d_Op, d_mp, d_lp,
            M, KV_MAX, H, KVH, D, SPLITS, d_params, stream, cuda_ordinal_, 0, 0), 0);
        for (int r = 0; r < M; ++r)
        {
            ASSERT_EQ(cudaFlashAttn_decode_fp16kv(
                d_Q + static_cast<size_t>(r) * H * D, d_K, d_V,
                d_O_ser + static_cast<size_t>(r) * H * D,
                d_Op, d_mp, d_lp, 1, KV_MAX, H, KVH, D, SPLITS,
                d_params + r, stream, cuda_ordinal_, 0, 0), 0);
        }
        std::vector<float> out_grp(q_elems), out_ser(q_elems);
        ASSERT_EQ(cudaMemcpyAsync(out_grp.data(), d_O_grp, q_elems * sizeof(float), cudaMemcpyDeviceToHost, stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(out_ser.data(), d_O_ser, q_elems * sizeof(float), cudaMemcpyDeviceToHost, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_EQ(std::memcmp(out_grp.data(), out_ser.data(), q_elems * sizeof(float)), 0)
            << "SharedKVVerifier M=8 vs serial M=1 0-ULP mismatch";

        (void)cudaFree(d_Q); (void)cudaFree(d_O_grp); (void)cudaFree(d_O_ser);
        (void)cudaFree(d_Op); (void)cudaFree(d_mp); (void)cudaFree(d_lp);
        (void)cudaFree(d_K); (void)cudaFree(d_V); (void)cudaFree(d_params);
    }

    destroy_stream();
}
#endif

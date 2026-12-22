/**
 * @file Test__ROCmRingKVCache_Comprehensive.cpp
 * @brief Comprehensive edge-case tests for ROCm Ring Buffer KV Cache
 *
 * Brings ROCm KV cache test coverage to parity with the CPU ring KV cache
 * test suite. Covers edge cases not tested in Test__ROCmRingKVCache.cpp:
 *
 * - Metadata accessors (precision, dimensions)
 * - Eviction edge cases (zero eviction, clamp to size, total counter tracking)
 * - Single-token operations (append one, retrieve one)
 * - Multi-sequence clear one / other unaffected
 * - Multiple complete ring wraps (stress)
 * - Empty cache retrieval
 * - IKVCache polymorphism compliance
 * - Evict + append + retrieve sequences
 * - Multi-layer-independent ring wrapping
 * - Linearization counter tracking
 *
 * Target Hardware: AMD MI50 (gfx906 / Vega 20)
 */

#include <gtest/gtest.h>
#include <vector>
#include <random>
#include <cmath>
#include <cstring>

#ifdef HAVE_ROCM
#include <hip/hip_runtime.h>
#include "kernels/rocm/kvcache/ROCmRingKVCache.h"
#include "kernels/rocm/kvcache/ROCmRingKVCacheFactory.h"
#include "kernels/rocm/attention/ROCmFlashAttentionKernelT.h"
#include "kernels/IKVCache.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/device/WorkspaceDescriptor.h"
#include "transfer/TransferEngine.h"
#include "tensors/Tensors.h"
#include "backends/DeviceId.h"
#include "utils/Logger.h"

using namespace llaminar2;

namespace
{
    bool hasROCm()
    {
        int count = 0;
        hipError_t err = hipGetDeviceCount(&count);
        return (err == hipSuccess && count > 0);
    }

    std::vector<float> generateRandomFP32(size_t count, unsigned seed = 42)
    {
        std::vector<float> data(count);
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto &val : data)
            val = dist(rng);
        return data;
    }

    float computeMaxError(const std::vector<float> &a, const std::vector<float> &b)
    {
        float max_err = 0.0f;
        size_t n = std::min(a.size(), b.size());
        for (size_t i = 0; i < n; ++i)
            max_err = std::max(max_err, std::abs(a[i] - b[i]));
        return max_err;
    }

    // RAII wrapper for HIP device memory
    struct HipBuffer
    {
        float *ptr = nullptr;
        HipBuffer(size_t count)
        {
            (void)hipMalloc(&ptr, count * sizeof(float));
        }
        HipBuffer(const std::vector<float> &data)
        {
            (void)hipMalloc(&ptr, data.size() * sizeof(float));
            (void)hipMemcpy(ptr, data.data(), data.size() * sizeof(float), hipMemcpyHostToDevice);
        }
        ~HipBuffer()
        {
            if (ptr)
                (void)hipFree(ptr);
        }
        HipBuffer(const HipBuffer &) = delete;
        HipBuffer &operator=(const HipBuffer &) = delete;
    };

    // RAII wrapper for the explicit stream required by ITensor KV appends.
    struct ScopedHipStream
    {
        hipStream_t stream = nullptr;

        ScopedHipStream()
        {
            EXPECT_EQ(hipStreamCreate(&stream), hipSuccess);
        }

        ~ScopedHipStream()
        {
            if (stream)
                (void)hipStreamDestroy(stream);
        }

        void *opaque() const { return static_cast<void *>(stream); }

        void synchronize() const
        {
            ASSERT_NE(stream, nullptr);
            ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
        }
    };

    /**
     * @brief Appends test payload on an owned explicit stream and waits for completion.
     *
     * @tparam CacheHandle Pointer-like cache handle exposing the typed GPU append API.
     * @tparam KPointer Device pointer type for the K payload.
     * @tparam VPointer Device pointer type for the V payload.
     * @return true when both publication and stream completion succeed.
     */
    template <typename CacheHandle, typename KPointer, typename VPointer>
    bool appendAndSynchronize(
        const CacheHandle &cache,
        int layer,
        int seq_idx,
        KPointer k,
        VPointer v,
        int token_count)
    {
        ScopedHipStream stream;
        const bool appended = cache->append(
            layer, seq_idx, k, v, token_count, stream.stream);
        stream.synchronize();
        return appended;
    }

    /**
     * @brief Owns one setup-time ROCm workspace binding for a cache test.
     *
     * Wrapped ring reads linearize into graph-stable scratch. Production binds
     * that scratch while constructing the graph, so tests which exercise the
     * same path must establish the identical lifetime contract instead of
     * relying on a hot-path allocation. The destructor unbinds the consumer
     * before releasing the manager that owns the referenced device buffers.
     */
    class ScopedROCmWorkspaceBinding
    {
    public:
        ScopedROCmWorkspaceBinding(
            IWorkspaceConsumer &consumer,
            int max_rows,
            int batch_size,
            int feature_size)
            : consumer_(consumer)
        {
            const WorkspaceRequirements requirements =
                consumer_.getWorkspaceRequirements(
                    max_rows,
                    batch_size,
                    feature_size);
            workspace_ = std::make_unique<DeviceWorkspaceManager>(
                DeviceId::rocm(0),
                requirements.total_bytes_with_alignment() + 4096);
            if (!workspace_->allocate(requirements))
            {
                throw std::runtime_error(
                    "Failed to allocate the ROCm KV cache test workspace");
            }
            consumer_.bindWorkspace(workspace_.get());
            if (!consumer_.hasWorkspace())
            {
                throw std::runtime_error(
                    "ROCm KV cache rejected its declared test workspace");
            }
        }

        ~ScopedROCmWorkspaceBinding()
        {
            consumer_.unbindWorkspace();
        }

        ScopedROCmWorkspaceBinding(
            const ScopedROCmWorkspaceBinding &) = delete;
        ScopedROCmWorkspaceBinding &operator=(
            const ScopedROCmWorkspaceBinding &) = delete;

    private:
        IWorkspaceConsumer &consumer_;
        std::unique_ptr<DeviceWorkspaceManager> workspace_;
    };

} // namespace

// =============================================================================
// 1. Metadata Accessors
// =============================================================================

TEST(Test__ROCmRingKVCache_Comprehensive, MetadataAccessors_FP32)
{
    if (!hasROCm())
        GTEST_SKIP() << "ROCm not available";

    auto cache = std::make_unique<ROCmRingKVCache<ActivationPrecision::FP32>>(
        3, 2, 16, 4, 8, 0);
    ASSERT_NE(cache, nullptr);

    EXPECT_EQ(cache->k_precision(), ActivationPrecision::FP32);
    EXPECT_EQ(cache->max_seq_len(), 16);
    EXPECT_EQ(cache->n_layers(), 3);
    EXPECT_EQ(cache->batch_size(), 2);
    EXPECT_EQ(cache->n_kv_heads(), 4);
    EXPECT_EQ(cache->head_dim(), 8);
    EXPECT_EQ(cache->kv_dim(), 32); // 4 * 8
    EXPECT_FALSE(cache->is_sharded());
}

TEST(Test__ROCmRingKVCache_Comprehensive, MetadataAccessors_FP16)
{
    if (!hasROCm())
        GTEST_SKIP() << "ROCm not available";

    auto cache = std::make_unique<ROCmRingKVCache<ActivationPrecision::FP16>>(
        2, 1, 32, 2, 16, 0);
    ASSERT_NE(cache, nullptr);

    EXPECT_EQ(cache->k_precision(), ActivationPrecision::FP16);
    EXPECT_EQ(cache->max_seq_len(), 32);
    EXPECT_EQ(cache->n_layers(), 2);
}

TEST(Test__ROCmRingKVCache_Comprehensive, MetadataAccessors_BF16)
{
    if (!hasROCm())
        GTEST_SKIP() << "ROCm not available";

    auto cache = std::make_unique<ROCmRingKVCache<ActivationPrecision::BF16>>(
        1, 1, 64, 2, 16, 0);
    ASSERT_NE(cache, nullptr);

    EXPECT_EQ(cache->k_precision(), ActivationPrecision::BF16);
}

// =============================================================================
// 2. Empty Cache Retrieval
// =============================================================================

TEST(Test__ROCmRingKVCache_Comprehensive, GetKV_EmptyCache_ReturnsZeroLen)
{
    if (!hasROCm())
        GTEST_SKIP() << "ROCm not available";

    auto cache = std::make_unique<ROCmRingKVCache<ActivationPrecision::FP32>>(
        1, 1, 32, 2, 16, 0);

    EXPECT_EQ(cache->get_cached_tokens(0, 0), 0);

    const void *d_k, *d_v;
    int kv_len = -1;
    bool ok = cache->get_kv_for_attention(0, 0, &d_k, &d_v, &kv_len, 0);
    EXPECT_TRUE(ok);
    EXPECT_EQ(kv_len, 0);
}

// =============================================================================
// 3. Single-Token Append and Retrieve
// =============================================================================

TEST(Test__ROCmRingKVCache_Comprehensive, SingleToken_AppendAndRetrieve)
{
    if (!hasROCm())
        GTEST_SKIP() << "ROCm not available";

    const int kv_dim = 2 * 16;
    auto cache = std::make_unique<ROCmRingKVCache<ActivationPrecision::FP32>>(
        1, 1, 64, 2, 16, 0);

    auto h_K = generateRandomFP32(kv_dim, 42);
    auto h_V = generateRandomFP32(kv_dim, 43);
    HipBuffer d_K(h_K), d_V(h_V);

    ASSERT_TRUE(appendAndSynchronize(cache, 0, 0, d_K.ptr, d_V.ptr, 1));
    EXPECT_EQ(cache->get_cached_tokens(0, 0), 1);
    EXPECT_FALSE(cache->is_wrapped(0, 0));

    const void *d_K_out, *d_V_out;
    int kv_len;
    ASSERT_TRUE(cache->get_kv_for_attention(0, 0, &d_K_out, &d_V_out, &kv_len, 0));
    EXPECT_EQ(kv_len, 1);

    std::vector<float> h_K_out(kv_dim), h_V_out(kv_dim);
    (void)hipMemcpy(h_K_out.data(), d_K_out, kv_dim * sizeof(float), hipMemcpyDeviceToHost);
    (void)hipMemcpy(h_V_out.data(), d_V_out, kv_dim * sizeof(float), hipMemcpyDeviceToHost);

    EXPECT_EQ(computeMaxError(h_K, h_K_out), 0.0f);
    EXPECT_EQ(computeMaxError(h_V, h_V_out), 0.0f);
}

// =============================================================================
// 4. Eviction Edge Cases
// =============================================================================

TEST(Test__ROCmRingKVCache_Comprehensive, Evict_Zero_NoOp)
{
    if (!hasROCm())
        GTEST_SKIP() << "ROCm not available";

    const int kv_dim = 2 * 16;
    auto cache = std::make_unique<ROCmRingKVCache<ActivationPrecision::FP32>>(
        1, 1, 32, 2, 16, 0);

    auto h_K = generateRandomFP32(10 * kv_dim);
    auto h_V = generateRandomFP32(10 * kv_dim);
    HipBuffer d_K(h_K), d_V(h_V);

    ASSERT_TRUE(appendAndSynchronize(cache, 0, 0, d_K.ptr, d_V.ptr, 10));
    EXPECT_EQ(cache->get_cached_tokens(0, 0), 10);

    cache->evict_oldest(0, 0, 0);
    EXPECT_EQ(cache->get_cached_tokens(0, 0), 10);
}

TEST(Test__ROCmRingKVCache_Comprehensive, Evict_ClampedToSize)
{
    if (!hasROCm())
        GTEST_SKIP() << "ROCm not available";

    const int kv_dim = 2 * 16;
    auto cache = std::make_unique<ROCmRingKVCache<ActivationPrecision::FP32>>(
        1, 1, 32, 2, 16, 0);

    auto h_K = generateRandomFP32(5 * kv_dim);
    auto h_V = generateRandomFP32(5 * kv_dim);
    HipBuffer d_K(h_K), d_V(h_V);

    ASSERT_TRUE(appendAndSynchronize(cache, 0, 0, d_K.ptr, d_V.ptr, 5));
    cache->evict_oldest(0, 0, 100); // Evict more than available

    EXPECT_EQ(cache->get_cached_tokens(0, 0), 0);
}

TEST(Test__ROCmRingKVCache_Comprehensive, Evict_SequenceCountTracksAcrossOperations)
{
    if (!hasROCm())
        GTEST_SKIP() << "ROCm not available";

    const int kv_dim = 2 * 16;
    auto cache = std::make_unique<ROCmRingKVCache<ActivationPrecision::FP32>>(
        1, 1, 32, 2, 16, 0);

    auto h_K = generateRandomFP32(20 * kv_dim);
    auto h_V = generateRandomFP32(20 * kv_dim);
    HipBuffer d_K(h_K), d_V(h_V);

    ASSERT_TRUE(appendAndSynchronize(cache, 0, 0, d_K.ptr, d_V.ptr, 20));
    EXPECT_EQ(cache->get_cached_tokens(0, 0), 20);

    cache->evict_oldest(0, 0, 5);
    EXPECT_EQ(cache->get_cached_tokens(0, 0), 15);

    cache->evict_oldest(0, 0, 3);
    EXPECT_EQ(cache->get_cached_tokens(0, 0), 12);
}

TEST(Test__ROCmRingKVCache_Comprehensive, Evict_ThenAppend_DataCorrect)
{
    if (!hasROCm())
        GTEST_SKIP() << "ROCm not available";

    const int kv_dim = 2 * 16;
    const int max_seq = 16;
    auto cache = std::make_unique<ROCmRingKVCache<ActivationPrecision::FP32>>(
        1, 1, max_seq, 2, 16, 0);

    // Fill with 10 tokens
    auto h_K1 = generateRandomFP32(10 * kv_dim, 100);
    auto h_V1 = generateRandomFP32(10 * kv_dim, 200);
    HipBuffer d_K1(h_K1), d_V1(h_V1);
    ASSERT_TRUE(appendAndSynchronize(cache, 0, 0, d_K1.ptr, d_V1.ptr, 10));

    // Evict 5
    cache->evict_oldest(0, 0, 5);
    EXPECT_EQ(cache->get_cached_tokens(0, 0), 5);

    // Append 3 new tokens
    auto h_K2 = generateRandomFP32(3 * kv_dim, 300);
    auto h_V2 = generateRandomFP32(3 * kv_dim, 400);
    HipBuffer d_K2(h_K2), d_V2(h_V2);
    ASSERT_TRUE(appendAndSynchronize(cache, 0, 0, d_K2.ptr, d_V2.ptr, 3));

    EXPECT_EQ(cache->get_cached_tokens(0, 0), 8);

    // Retrieve and verify
    const void *d_K_out, *d_V_out;
    int kv_len;
    ASSERT_TRUE(cache->get_kv_for_attention(0, 0, &d_K_out, &d_V_out, &kv_len, 0));
    EXPECT_EQ(kv_len, 8);

    std::vector<float> h_K_out(8 * kv_dim);
    (void)hipMemcpy(h_K_out.data(), d_K_out, 8 * kv_dim * sizeof(float), hipMemcpyDeviceToHost);

    // First 5 tokens should be T5-T9 from phase 1
    for (int t = 0; t < 5; ++t)
    {
        for (int d = 0; d < kv_dim; ++d)
        {
            EXPECT_FLOAT_EQ(h_K_out[t * kv_dim + d], h_K1[(t + 5) * kv_dim + d])
                << "Mismatch at retained token " << t << " dim " << d;
        }
    }

    // Last 3 tokens should be from phase 2
    for (int t = 0; t < 3; ++t)
    {
        for (int d = 0; d < kv_dim; ++d)
        {
            EXPECT_FLOAT_EQ(h_K_out[(t + 5) * kv_dim + d], h_K2[t * kv_dim + d])
                << "Mismatch at new token " << t << " dim " << d;
        }
    }
}

// =============================================================================
// 5. Multi-Sequence: Clear One, Other Unaffected
// =============================================================================

TEST(Test__ROCmRingKVCache_Comprehensive, MultiSeq_ClearOne_OtherUnaffected)
{
    if (!hasROCm())
        GTEST_SKIP() << "ROCm not available";

    const int n_layers = 2;
    const int batch_size = 3;
    const int kv_dim = 2 * 16;
    auto cache = std::make_unique<ROCmRingKVCache<ActivationPrecision::FP32>>(
        n_layers, batch_size, 32, 2, 16, 0);

    auto h_K = generateRandomFP32(10 * kv_dim);
    auto h_V = generateRandomFP32(10 * kv_dim);
    HipBuffer d_K(h_K), d_V(h_V);

    // Fill all layers and sequences
    for (int layer = 0; layer < n_layers; ++layer)
        for (int seq = 0; seq < batch_size; ++seq)
            ASSERT_TRUE(appendAndSynchronize(
                cache, layer, seq, d_K.ptr, d_V.ptr, 10));

    ScopedHipStream reset_stream;

    // Reset sequence 1 in layer 0.
    ASSERT_TRUE(cache->resetLayerSequenceState(
        0,
        1,
        IKVCache::StateResetContext::testReinitialization(
            reset_stream.opaque())));
    EXPECT_EQ(cache->get_cached_tokens(0, 1), 0);

    // Other sequences in same layer unaffected
    EXPECT_EQ(cache->get_cached_tokens(0, 0), 10);
    EXPECT_EQ(cache->get_cached_tokens(0, 2), 10);

    // Other layer completely unaffected
    for (int seq = 0; seq < batch_size; ++seq)
        EXPECT_EQ(cache->get_cached_tokens(1, seq), 10);
}

// =============================================================================
// 6. Multi-Sequence Independent Wrapping
// =============================================================================

TEST(Test__ROCmRingKVCache_Comprehensive, MultiSeq_IndependentWrapping)
{
    if (!hasROCm())
        GTEST_SKIP() << "ROCm not available";

    const int batch_size = 2;
    const int max_seq = 8;
    const int kv_dim = 2 * 16;
    auto cache = std::make_unique<ROCmRingKVCache<ActivationPrecision::FP32>>(
        1, batch_size, max_seq, 2, 16, 0);

    // Seq 0: fill 5 tokens (no wrap)
    auto h_K0 = generateRandomFP32(5 * kv_dim, 100);
    auto h_V0 = generateRandomFP32(5 * kv_dim, 200);
    HipBuffer d_K0(h_K0), d_V0(h_V0);
    ASSERT_TRUE(appendAndSynchronize(cache, 0, 0, d_K0.ptr, d_V0.ptr, 5));

    // Seq 1: fill 10 tokens (wraps)
    auto h_K1 = generateRandomFP32(10 * kv_dim, 300);
    auto h_V1 = generateRandomFP32(10 * kv_dim, 400);
    HipBuffer d_K1(h_K1), d_V1(h_V1);
    ASSERT_TRUE(appendAndSynchronize(cache, 0, 1, d_K1.ptr, d_V1.ptr, 10));

    // Seq 0: not wrapped, seq 1: wrapped
    EXPECT_EQ(cache->get_cached_tokens(0, 0), 5);
    EXPECT_FALSE(cache->is_wrapped(0, 0));

    EXPECT_EQ(cache->get_cached_tokens(0, 1), 8); // Clamped to max
    EXPECT_TRUE(cache->is_wrapped(0, 1));

    // Verify seq 0 data integrity
    const void *d_k_out, *d_v_out;
    int len;
    ASSERT_TRUE(cache->get_kv_for_attention(0, 0, &d_k_out, &d_v_out, &len, 0));
    EXPECT_EQ(len, 5);

    std::vector<float> k_out(5 * kv_dim);
    (void)hipMemcpy(k_out.data(), d_k_out, 5 * kv_dim * sizeof(float), hipMemcpyDeviceToHost);
    EXPECT_EQ(computeMaxError(h_K0, k_out), 0.0f);
}

// =============================================================================
// 7. Multiple Complete Ring Wraps (Stress)
// =============================================================================

TEST(Test__ROCmRingKVCache_Comprehensive, MultiWrap_StressTest)
{
    if (!hasROCm())
        GTEST_SKIP() << "ROCm not available";

    const int max_seq = 8;
    const int kv_dim = 2 * 16;
    auto cache = std::make_unique<ROCmRingKVCache<ActivationPrecision::FP32>>(
        1, 1, max_seq, 2, 16, 0);
    ScopedROCmWorkspaceBinding workspace(
        *cache,
        max_seq,
        /*batch_size=*/1,
        kv_dim);

    // Wrap around 5 complete times (40 tokens through an 8-slot buffer)
    std::vector<float> last_batch_K;
    HipBuffer d_K(max_seq * kv_dim), d_V(max_seq * kv_dim);

    for (int batch = 0; batch < 10; ++batch)
    {
        auto h_K = generateRandomFP32(4 * kv_dim, 1000 + batch);
        auto h_V = generateRandomFP32(4 * kv_dim, 2000 + batch);
        (void)hipMemcpy(d_K.ptr, h_K.data(), 4 * kv_dim * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_V.ptr, h_V.data(), 4 * kv_dim * sizeof(float), hipMemcpyHostToDevice);

        ASSERT_TRUE(appendAndSynchronize(cache, 0, 0, d_K.ptr, d_V.ptr, 4));

        if (batch == 9)
            last_batch_K = h_K;
    }

    EXPECT_EQ(cache->get_cached_tokens(0, 0), max_seq);

    // Verify the most recent 4 tokens (from last batch) are present
    const void *d_K_out, *d_V_out;
    int kv_len;
    ASSERT_TRUE(cache->get_kv_for_attention(0, 0, &d_K_out, &d_V_out, &kv_len, 0));
    EXPECT_EQ(kv_len, max_seq);

    std::vector<float> h_K_out(max_seq * kv_dim);
    (void)hipMemcpy(h_K_out.data(), d_K_out, max_seq * kv_dim * sizeof(float), hipMemcpyDeviceToHost);

    // The last 4 tokens in output should match the last batch
    for (int t = 0; t < 4; ++t)
    {
        for (int d = 0; d < kv_dim; ++d)
        {
            EXPECT_FLOAT_EQ(h_K_out[(max_seq - 4 + t) * kv_dim + d],
                            last_batch_K[t * kv_dim + d])
                << "Mismatch at position " << (max_seq - 4 + t) << " dim " << d;
        }
    }
}

// =============================================================================
// 8. IKVCache Polymorphism Compliance
// =============================================================================

TEST(Test__ROCmRingKVCache_Comprehensive, IKVCache_PolymorphismCompliance)
{
    if (!hasROCm())
        GTEST_SKIP() << "ROCm not available";

    // Use the factory to get IKVCache pointer
    auto cache_ptr = createROCmRingKVCache(
        ActivationPrecision::FP32, 1, 1, 16, 2, 16, 0);
    IKVCache *cache = cache_ptr.get();

    EXPECT_EQ(cache->max_seq_len(), 16);
    EXPECT_EQ(cache->n_layers(), 1);
    EXPECT_EQ(cache->get_cached_tokens(0, 0), 0);

    // Append via IKVCache interface (ITensor path)
    const int kv_dim = 2 * 16;
    auto k_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{5, static_cast<size_t>(kv_dim)});
    auto v_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{5, static_cast<size_t>(kv_dim)});

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < 5 * kv_dim; ++i)
    {
        k_tensor->mutable_data()[i] = dist(rng);
        v_tensor->mutable_data()[i] = dist(rng);
    }

    // Upload to GPU
    DeviceId rocm_dev = DeviceId::rocm(0);
    k_tensor->ensureOnDevice(rocm_dev);
    v_tensor->ensureOnDevice(rocm_dev);

    // The generic ITensor append path must fail closed unless a caller supplies
    // the execution stream used by the graph/stage path.
    EXPECT_FALSE(cache->append(0, 0, k_tensor.get(), v_tensor.get(), 5));

    ScopedHipStream stream;
    ASSERT_TRUE(cache->appendWithStream(0, 0, k_tensor.get(), v_tensor.get(), 5, stream.opaque()));
    ASSERT_EQ(hipStreamSynchronize(stream.stream), hipSuccess);
    EXPECT_EQ(cache->get_cached_tokens(0, 0), 5);

    // Reset via IKVCache on the same explicit stream as the append.
    ASSERT_TRUE(cache->resetRequestState(
        IKVCache::StateResetContext::testReinitialization(stream.opaque())));
    EXPECT_EQ(cache->get_cached_tokens(0, 0), 0);
}

// =============================================================================
// 9. Multi-Layer Independent Ring Wrapping
// =============================================================================

TEST(Test__ROCmRingKVCache_Comprehensive, MultiLayer_IndependentWrapping)
{
    if (!hasROCm())
        GTEST_SKIP() << "ROCm not available";

    const int n_layers = 3;
    const int max_seq = 8;
    const int kv_dim = 2 * 16;
    auto cache = std::make_unique<ROCmRingKVCache<ActivationPrecision::FP32>>(
        n_layers, 1, max_seq, 2, 16, 0);

    HipBuffer d_K(max_seq * kv_dim), d_V(max_seq * kv_dim);

    // Layer 0: 5 tokens (no wrap)
    auto h_K0 = generateRandomFP32(5 * kv_dim, 100);
    (void)hipMemcpy(d_K.ptr, h_K0.data(), 5 * kv_dim * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_V.ptr, h_K0.data(), 5 * kv_dim * sizeof(float), hipMemcpyHostToDevice);
    ASSERT_TRUE(appendAndSynchronize(cache, 0, 0, d_K.ptr, d_V.ptr, 5));

    // Layer 1: 10 tokens (wraps once)
    auto h_K1 = generateRandomFP32(10 * kv_dim, 200);
    (void)hipMemcpy(d_K.ptr, h_K1.data(), 8 * kv_dim * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_V.ptr, h_K1.data(), 8 * kv_dim * sizeof(float), hipMemcpyHostToDevice);
    ASSERT_TRUE(appendAndSynchronize(cache, 1, 0, d_K.ptr, d_V.ptr, 8));
    (void)hipMemcpy(d_K.ptr, h_K1.data() + 8 * kv_dim, 2 * kv_dim * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_V.ptr, h_K1.data() + 8 * kv_dim, 2 * kv_dim * sizeof(float), hipMemcpyHostToDevice);
    ASSERT_TRUE(appendAndSynchronize(cache, 1, 0, d_K.ptr, d_V.ptr, 2));

    // Layer 2: empty

    EXPECT_EQ(cache->get_cached_tokens(0, 0), 5);
    EXPECT_FALSE(cache->is_wrapped(0, 0));

    EXPECT_EQ(cache->get_cached_tokens(1, 0), 8);
    EXPECT_TRUE(cache->is_wrapped(1, 0));

    EXPECT_EQ(cache->get_cached_tokens(2, 0), 0);
}

// =============================================================================
// 10. Linearization Counter
// =============================================================================

TEST(Test__ROCmRingKVCache_Comprehensive, LinearizationCounter_TracksWraps)
{
    if (!hasROCm())
        GTEST_SKIP() << "ROCm not available";

    const int max_seq = 8;
    const int kv_dim = 2 * 16;
    auto cache = std::make_unique<ROCmRingKVCache<ActivationPrecision::FP32>>(
        1, 1, max_seq, 2, 16, 0);
    ScopedROCmWorkspaceBinding workspace(
        *cache,
        max_seq,
        /*batch_size=*/1,
        kv_dim);

    // Fill partially (not wrapped)
    auto h_data = generateRandomFP32((max_seq - 1) * kv_dim);
    HipBuffer d_K(h_data), d_V(h_data);
    ASSERT_TRUE(appendAndSynchronize(
        cache, 0, 0, d_K.ptr, d_V.ptr, max_seq - 1));
    EXPECT_FALSE(cache->is_wrapped(0, 0));

    const void *dk, *dv;
    int len;
    cache->get_kv_for_attention(0, 0, &dk, &dv, &len, 0);
    int count_after_first = cache->get_linearization_count();

    // Add 2 more tokens to force wrap
    auto h_extra = generateRandomFP32(2 * kv_dim, 999);
    HipBuffer d_extra(h_extra);
    ASSERT_TRUE(appendAndSynchronize(
        cache, 0, 0, d_extra.ptr, d_extra.ptr, 2));
    EXPECT_TRUE(cache->is_wrapped(0, 0));

    cache->get_kv_for_attention(0, 0, &dk, &dv, &len, 0);
    EXPECT_GT(cache->get_linearization_count(), count_after_first)
        << "Linearization counter should increase after wrapped get_kv";

    cache->reset_linearization_counter();
    EXPECT_EQ(cache->get_linearization_count(), 0);
}

// =============================================================================
// 11. Append Exact Capacity (No Wrap)
// =============================================================================

TEST(Test__ROCmRingKVCache_Comprehensive, Append_ExactCapacity_WrapsHeadPointer)
{
    if (!hasROCm())
        GTEST_SKIP() << "ROCm not available";

    const int max_seq = 8;
    const int kv_dim = 2 * 16;
    auto cache = std::make_unique<ROCmRingKVCache<ActivationPrecision::FP32>>(
        1, 1, max_seq, 2, 16, 0);
    ScopedROCmWorkspaceBinding workspace(
        *cache,
        max_seq,
        /*batch_size=*/1,
        kv_dim);

    auto h_K = generateRandomFP32(max_seq * kv_dim, 42);
    auto h_V = generateRandomFP32(max_seq * kv_dim, 43);
    HipBuffer d_K(h_K), d_V(h_V);

    ASSERT_TRUE(appendAndSynchronize(
        cache, 0, 0, d_K.ptr, d_V.ptr, max_seq));
    EXPECT_EQ(cache->get_cached_tokens(0, 0), max_seq);
    // Note: filling to exact capacity wraps the head pointer to position 0,
    // so is_wrapped() returns true. This is by design in the ring buffer.
    // Retrieve and verify data integrity despite head-pointer wrap
    const void *dk, *dv;
    int len;
    ASSERT_TRUE(cache->get_kv_for_attention(0, 0, &dk, &dv, &len, 0));
    EXPECT_EQ(len, max_seq);

    std::vector<float> out(max_seq * kv_dim);
    (void)hipMemcpy(out.data(), dk, max_seq * kv_dim * sizeof(float), hipMemcpyDeviceToHost);
    EXPECT_EQ(computeMaxError(h_K, out), 0.0f);
}

// =============================================================================
// 12. EvictOldestLayer Evicts All Sequences
// =============================================================================

TEST(Test__ROCmRingKVCache_Comprehensive, EvictOldestLayer_AllSequences)
{
    if (!hasROCm())
        GTEST_SKIP() << "ROCm not available";

    const int batch_size = 3;
    const int kv_dim = 2 * 16;
    auto cache = std::make_unique<ROCmRingKVCache<ActivationPrecision::FP32>>(
        1, batch_size, 32, 2, 16, 0);

    auto h_data = generateRandomFP32(10 * kv_dim);
    HipBuffer d_K(h_data), d_V(h_data);

    for (int seq = 0; seq < batch_size; ++seq)
        ASSERT_TRUE(appendAndSynchronize(
            cache, 0, seq, d_K.ptr, d_V.ptr, 10));

    cache->evict_oldest_layer(0, 4);

    for (int seq = 0; seq < batch_size; ++seq)
        EXPECT_EQ(cache->get_cached_tokens(0, seq), 6);
}

// =============================================================================
// 13. FP16 Append and Retrieve
// =============================================================================

TEST(Test__ROCmRingKVCache_Comprehensive, FP16_BasicAppendRetrieve)
{
    if (!hasROCm())
        GTEST_SKIP() << "ROCm not available";

    const int kv_dim = 2 * 32;
    const int num_tokens = 10;
    auto cache = std::make_unique<ROCmRingKVCache<ActivationPrecision::FP16>>(
        1, 1, 32, 2, 32, 0);

    // Generate FP32 data and convert to FP16
    auto h_K_fp32 = generateRandomFP32(num_tokens * kv_dim);

    std::vector<uint16_t> h_K_fp16(num_tokens * kv_dim);
    for (size_t i = 0; i < h_K_fp32.size(); ++i)
    {
        // Simple FP32→FP16 via bit manipulation
        uint32_t bits;
        std::memcpy(&bits, &h_K_fp32[i], 4);
        uint16_t sign = (bits >> 16) & 0x8000;
        int32_t exp = ((bits >> 23) & 0xFF) - 127 + 15;
        uint16_t frac = (bits >> 13) & 0x03FF;
        if (exp <= 0)
            h_K_fp16[i] = sign;
        else if (exp >= 31)
            h_K_fp16[i] = sign | 0x7C00;
        else
            h_K_fp16[i] = sign | (static_cast<uint16_t>(exp) << 10) | frac;
    }

    uint16_t *d_K, *d_V;
    (void)hipMalloc(&d_K, num_tokens * kv_dim * sizeof(uint16_t));
    (void)hipMalloc(&d_V, num_tokens * kv_dim * sizeof(uint16_t));
    (void)hipMemcpy(d_K, h_K_fp16.data(), num_tokens * kv_dim * sizeof(uint16_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_V, h_K_fp16.data(), num_tokens * kv_dim * sizeof(uint16_t), hipMemcpyHostToDevice);

    ASSERT_TRUE(appendAndSynchronize(cache, 0, 0, d_K, d_V, num_tokens));
    EXPECT_EQ(cache->get_cached_tokens(0, 0), num_tokens);

    const void *d_K_out, *d_V_out;
    int kv_len;
    ASSERT_TRUE(cache->get_kv_for_attention(0, 0, &d_K_out, &d_V_out, &kv_len, 0));
    EXPECT_EQ(kv_len, num_tokens);

    std::vector<uint16_t> h_K_out(num_tokens * kv_dim);
    (void)hipMemcpy(h_K_out.data(), d_K_out, num_tokens * kv_dim * sizeof(uint16_t), hipMemcpyDeviceToHost);

    EXPECT_EQ(std::memcmp(h_K_fp16.data(), h_K_out.data(), num_tokens * kv_dim * sizeof(uint16_t)), 0)
        << "FP16 data should be bitwise identical";

    (void)hipFree(d_K);
    (void)hipFree(d_V);
}

// =============================================================================
// 14. Track 6 K4b Replay: Cursor-Bounded Dirty-Backing Poison + Wrap + Truncate + Attention
// =============================================================================

TEST(Test__ROCmRingKVCache_Comprehensive, DirtyBackingPoisonedRingMatchesZeroInitAcrossWrapTruncateAndAttention)
{
    if (!hasROCm())
        GTEST_SKIP() << "ROCm not available";

    const DeviceId device = DeviceId::rocm(0);
    constexpr int n_layers = 1;
    constexpr int batch_size = 1;
    constexpr int max_seq = 32;
    constexpr int n_heads = 4;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 64;
    constexpr int kv_dim = n_kv_heads * head_dim; // 128

    auto floatToFp16 = [](const std::vector<float> &src) {
        std::vector<uint16_t> out(src.size());
        for (size_t i = 0; i < src.size(); ++i)
        {
            const _Float16 h = static_cast<_Float16>(src[i]);
            uint16_t bits = 0;
            std::memcpy(&bits, &h, sizeof(bits));
            out[i] = bits;
        }
        return out;
    };

    // Test both 0xa5 byte-poison AND FP16 quiet-NaN 0x7e00 poison (any stray read immediately triggers NaN!).
    for (const uint16_t poison_word : {static_cast<uint16_t>(0xa5a5u), static_cast<uint16_t>(0x7e00u)})
    {
        auto clean_cache = std::make_unique<ROCmRingKVCache<ActivationPrecision::FP16>>(
            n_layers, batch_size, max_seq, n_kv_heads, head_dim, 0);
        auto poison_cache = std::make_unique<ROCmRingKVCache<ActivationPrecision::FP16>>(
            n_layers, batch_size, max_seq, n_kv_heads, head_dim, 0);

        ScopedROCmWorkspaceBinding clean_ws(*clean_cache, max_seq, batch_size, kv_dim);
        ScopedROCmWorkspaceBinding poison_ws(*poison_cache, max_seq, batch_size, kv_dim);
        ScopedHipStream stream;

        // Explicitly zero clean_cache's physical ring and poison poison_cache's ENTIRE physical ring
        // while cached_tokens == 0, simulating dirty backing memory without zero-init.
        auto fillPhysicalRing = [&](ROCmRingKVCache<ActivationPrecision::FP16> &cache, uint16_t word) {
            ITensor *rk = nullptr;
            ITensor *rv = nullptr;
            const int *d_head = nullptr;
            const int *d_count = nullptr;
            int phys_cap = 0;
            ASSERT_TRUE(cache.get_kv_device_ring_view(0, 0, &rk, &rv, &d_head, &d_count, &phys_cap, stream.opaque()));
            ASSERT_EQ(phys_cap, max_seq);
            ASSERT_NE(rk, nullptr);
            ASSERT_NE(rv, nullptr);
            const size_t total_elems = static_cast<size_t>(max_seq) * kv_dim;
            std::vector<uint16_t> pattern(total_elems, word);
            ASSERT_EQ(hipMemcpyAsync(rk->gpu_data_ptr(), pattern.data(), total_elems * sizeof(uint16_t),
                                     hipMemcpyHostToDevice, stream.stream),
                      hipSuccess);
            ASSERT_EQ(hipMemcpyAsync(rv->gpu_data_ptr(), pattern.data(), total_elems * sizeof(uint16_t),
                                     hipMemcpyHostToDevice, stream.stream),
                      hipSuccess);
            stream.synchronize();
        };

        fillPhysicalRing(*clean_cache, 0x0000u);
        fillPhysicalRing(*poison_cache, poison_word);
        EXPECT_EQ(clean_cache->get_cached_tokens(0, 0), 0);
        EXPECT_EQ(poison_cache->get_cached_tokens(0, 0), 0);

        // Set up live ROCm FlashAttention kernel to verify direct-ring attention over poisoned backing!
        llaminar2::rocm::ROCmFlashAttentionKernelT<ActivationPrecision::FP32> attn_kernel(0);
        attn_kernel.setGPUStream(stream.stream);
        auto attn_reqs = attn_kernel.getWorkspaceRequirements(/*m=*/1, n_heads, head_dim);
        DeviceWorkspaceManager attn_ws(device, std::max(attn_reqs.total_bytes_with_alignment() + 65536, size_t(4u << 20)));
        ASSERT_TRUE(attn_ws.allocate(attn_reqs));
        attn_kernel.bindWorkspace(&attn_ws);

        FP32Tensor q_tensor({1, n_heads, head_dim});
        const auto h_q = generateRandomFP32(static_cast<size_t>(n_heads) * head_dim, 777u ^ poison_word);
        std::memcpy(q_tensor.mutable_data(), h_q.data(), h_q.size() * sizeof(float));
        FP32Tensor out_clean({1, n_heads, head_dim});
        FP32Tensor out_poison({1, n_heads, head_dim});
        auto &transfer = TransferEngine::instance();
        ASSERT_TRUE(transfer.uploadFull(&q_tensor, device, stream.stream).success);
        ASSERT_TRUE(transfer.uploadFull(&out_clean, device, stream.stream).success);
        ASSERT_TRUE(transfer.uploadFull(&out_poison, device, stream.stream).success);
        stream.synchronize();

        auto verifyExactParity = [&](const char *phase_label, int expected_tokens) {
            EXPECT_EQ(clean_cache->get_cached_tokens(0, 0), expected_tokens) << phase_label;
            EXPECT_EQ(poison_cache->get_cached_tokens(0, 0), expected_tokens) << phase_label;

            // 1. Direct get_kv_for_attention / linearize_to bit-exact parity over [0, expected_tokens)
            const void *ck = nullptr, *cv = nullptr, *pk = nullptr, *pv = nullptr;
            int clen = -1, plen = -1;
            ASSERT_TRUE(clean_cache->get_kv_for_attention(0, 0, &ck, &cv, &clen, stream.stream)) << phase_label;
            ASSERT_TRUE(poison_cache->get_kv_for_attention(0, 0, &pk, &pv, &plen, stream.stream)) << phase_label;
            stream.synchronize();
            ASSERT_EQ(clen, expected_tokens) << phase_label;
            ASSERT_EQ(plen, expected_tokens) << phase_label;

            const size_t valid_bytes = static_cast<size_t>(expected_tokens) * kv_dim * sizeof(uint16_t);
            std::vector<uint16_t> h_ck(expected_tokens * kv_dim), h_cv(expected_tokens * kv_dim);
            std::vector<uint16_t> h_pk(expected_tokens * kv_dim), h_pv(expected_tokens * kv_dim);
            ASSERT_EQ(hipMemcpy(h_ck.data(), ck, valid_bytes, hipMemcpyDeviceToHost), hipSuccess);
            ASSERT_EQ(hipMemcpy(h_cv.data(), cv, valid_bytes, hipMemcpyDeviceToHost), hipSuccess);
            ASSERT_EQ(hipMemcpy(h_pk.data(), pk, valid_bytes, hipMemcpyDeviceToHost), hipSuccess);
            ASSERT_EQ(hipMemcpy(h_pv.data(), pv, valid_bytes, hipMemcpyDeviceToHost), hipSuccess);
            EXPECT_EQ(std::memcmp(h_ck.data(), h_pk.data(), valid_bytes), 0)
                << phase_label << " poison=0x" << std::hex << poison_word << " valid ring K differed";
            EXPECT_EQ(std::memcmp(h_cv.data(), h_pv.data(), valid_bytes), 0)
                << phase_label << " poison=0x" << std::hex << poison_word << " valid ring V differed";

            // 2. Prefix-cache exportLogicalBlock bit-exact parity over [0, expected_tokens)
            std::vector<uint16_t> exp_ck(expected_tokens * kv_dim, 0u), exp_cv(expected_tokens * kv_dim, 0u);
            std::vector<uint16_t> exp_pk(expected_tokens * kv_dim, 0u), exp_pv(expected_tokens * kv_dim, 0u);
            IKVCache::KVCacheLogicalBlockDescriptor desc{0, 0, 0, expected_tokens, stream.opaque()};
            ASSERT_TRUE(clean_cache->exportLogicalBlock(desc, exp_ck.data(), exp_cv.data())) << phase_label;
            ASSERT_TRUE(poison_cache->exportLogicalBlock(desc, exp_pk.data(), exp_pv.data())) << phase_label;
            EXPECT_EQ(std::memcmp(exp_ck.data(), exp_pk.data(), valid_bytes), 0) << phase_label << " export K differed";
            EXPECT_EQ(std::memcmp(exp_cv.data(), exp_pv.data(), valid_bytes), 0) << phase_label << " export V differed";

            // 3. Real GPU direct-ring FlashAttention output bit-exact parity (0 differing output bits, all finite!)
            auto runDirectRingAttn = [&](ROCmRingKVCache<ActivationPrecision::FP16> &cache, FP32Tensor &out_t) {
                ITensor *rk = nullptr, *rv = nullptr;
                const int *d_head = nullptr, *d_count = nullptr;
                int phys_cap = 0;
                ASSERT_TRUE(cache.get_kv_device_ring_view(0, 0, &rk, &rv, &d_head, &d_count, &phys_cap, stream.opaque()));
                ASSERT_TRUE(attn_kernel.prepareDynamicAttnParamsFromDeviceSequenceState(
                    d_count, /*seq_len=*/1, /*query_rows=*/1, stream.opaque(),
                    /*kv_stride=*/phys_cap, /*active_query_rows_device=*/nullptr,
                    /*prefill_capture=*/{}, /*device_ring_head=*/d_head, /*ring_capacity=*/phys_cap));
                ASSERT_TRUE(attn_kernel.compute_tensor(
                    &q_tensor, rk, rv, &out_t,
                    /*batch_size=*/1, /*seq_len=*/1, /*kv_len=*/max_seq,
                    n_heads, n_kv_heads, head_dim,
                    /*causal=*/true, /*window_size=*/-1,
                    nullptr, nullptr, nullptr, /*device_idx=*/0));
                stream.synchronize();
            };
            runDirectRingAttn(*clean_cache, out_clean);
            runDirectRingAttn(*poison_cache, out_poison);

            std::vector<float> h_oc(static_cast<size_t>(n_heads) * head_dim);
            std::vector<float> h_op(static_cast<size_t>(n_heads) * head_dim);
            ASSERT_EQ(hipMemcpy(h_oc.data(), out_clean.gpu_data_ptr(), h_oc.size() * sizeof(float), hipMemcpyDeviceToHost), hipSuccess);
            ASSERT_EQ(hipMemcpy(h_op.data(), out_poison.gpu_data_ptr(), h_op.size() * sizeof(float), hipMemcpyDeviceToHost), hipSuccess);
            for (float v : h_op)
                ASSERT_TRUE(std::isfinite(v)) << phase_label << " poison=0x" << std::hex << poison_word << " leaked NaN/Inf into attention!";
            EXPECT_EQ(std::memcmp(h_oc.data(), h_op.data(), h_oc.size() * sizeof(float)), 0)
                << phase_label << " poison=0x" << std::hex << poison_word << " GPU attention output differed";
        };

        auto appendBatch = [&](int count, unsigned seed) {
            const auto hk = floatToFp16(generateRandomFP32(static_cast<size_t>(count) * kv_dim, seed));
            const auto hv = floatToFp16(generateRandomFP32(static_cast<size_t>(count) * kv_dim, seed + 1));
            uint16_t *dk = nullptr, *dv = nullptr;
            ASSERT_EQ(hipMalloc(&dk, hk.size() * sizeof(uint16_t)), hipSuccess);
            ASSERT_EQ(hipMalloc(&dv, hv.size() * sizeof(uint16_t)), hipSuccess);
            ASSERT_EQ(hipMemcpyAsync(dk, hk.data(), hk.size() * sizeof(uint16_t), hipMemcpyHostToDevice, stream.stream), hipSuccess);
            ASSERT_EQ(hipMemcpyAsync(dv, hv.data(), hv.size() * sizeof(uint16_t), hipMemcpyHostToDevice, stream.stream), hipSuccess);
            ASSERT_TRUE(clean_cache->append(0, 0, dk, dv, count, stream.stream));
            ASSERT_TRUE(poison_cache->append(0, 0, dk, dv, count, stream.stream));
            stream.synchronize();
            (void)hipFree(dk);
            (void)hipFree(dv);
        };

        // Phase A: Partial non-wrap (17 of 32 slots written; 15 tail slots remain poisoned!)
        appendBatch(17, 1001);
        verifyExactParity("PhaseA_NonWrap_17", 17);

        // Phase B: Wraparound (+25 tokens -> 42 total written into 32-slot ring; head wraps 31 -> 0 -> 10)
        appendBatch(25, 2001);
        EXPECT_TRUE(poison_cache->is_wrapped(0, 0));
        verifyExactParity("PhaseB_Wraparound_32", 32);

        // Phase C: Speculative truncation (rewind logical cursor 32 -> 19, leaving stale/dirty slots beyond cursor!)
        ASSERT_TRUE(clean_cache->truncateSequence(0, 19, stream.opaque()));
        ASSERT_TRUE(poison_cache->truncateSequence(0, 19, stream.opaque()));
        stream.synchronize();
        verifyExactParity("PhaseC_SpeculativeTruncate_19", 19);

        // Phase D: Continuation append after truncation crossing wrap boundary again (+20 -> wraps to 32)
        appendBatch(20, 3001);
        verifyExactParity("PhaseD_PostTruncateWrap_32", 32);

        // Phase E: Request reset + fresh re-append from unzeroed post-reset backing
        ASSERT_TRUE(clean_cache->resetRequestState(IKVCache::StateResetContext::testReinitialization(stream.opaque())));
        ASSERT_TRUE(poison_cache->resetRequestState(IKVCache::StateResetContext::testReinitialization(stream.opaque())));
        stream.synchronize();
        fillPhysicalRing(*clean_cache, 0x0000u);
        fillPhysicalRing(*poison_cache, poison_word);
        appendBatch(11, 4001);
        verifyExactParity("PhaseE_PostReset_11", 11);
    }
}

#endif // HAVE_ROCM

// =============================================================================
// No ROCm Fallback
// =============================================================================

TEST(Test__ROCmRingKVCache_Comprehensive, NoROCm_Skipped)
{
#ifndef HAVE_ROCM
    SUCCEED() << "HAVE_ROCM not defined, compile-time guard working";
#else
    if (!hasROCm())
        GTEST_SKIP() << "ROCm compiled but no device";
#endif
}

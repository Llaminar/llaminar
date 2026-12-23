/**
 * @file Test__AttentionComputeStage.cpp
 * @brief AttentionComputeStage unit contracts and device-workspace integration proofs.
 * @author David Sanftenberg
 *
 * Tests the new AttentionComputeStage which uses KernelFactory for
 * type-safe attention kernel dispatch. CPU contracts run in Unit; the CUDA and
 * ROCm workspace cases use physical-device properties and are separately
 * registered in ProductionTestPreflight. No model weights are needed.
 */

#include "../../../../utils/PagedKVTestPools.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <numeric>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

#include "backends/DeviceId.h"
#include "execution/compute_stages/ComputeStages.h"
#include "execution/compute_stages/stages/PooledKVAppendStage.h"
#include "execution/compute_stages/stages/PooledKVBlockForward.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "v2/tensors/Tensors.h"
#include "kernels/cpu/attention/CPUFlashAttentionKernelT.h"
#include "kernels/cpu/attention/CPUFP32PagedKVTable.h"
#include "planning/PagedKVInstance.h"
#include "kernels/cpu/rotation/ActivationRotation.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "planning/PhysicalPagePool.h"
#include "v2/tensors/TensorFactory.h"
#include "v2/utils/DebugEnv.h"
#include "v2/utils/MPIContext.h"
#include "kernels/attention/AttentionWorkspaceContract.h"
#include "kernels/attention/AttentionHeadMapping.h"
#include "config/TensorParallelConfig.h"
#include <limits>
#include <omp.h>

#ifdef HAVE_CUDA
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/cuda/attention/CUDAFlashAttentionKernelT.h"
#endif

#ifdef HAVE_ROCM
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "kernels/rocm/attention/ROCmFlashAttentionKernelT.h"
#endif

using namespace llaminar2;

namespace
{
    constexpr float TOLERANCE = 1e-4f;

    /**
     * @brief Temporarily override attention diagnostics and reload DebugEnv.
     *
     * DebugEnv caches parsed values, so changing the process environment alone
     * would make this unit depend on test order.  The helper restores every
     * original value and reloads the cache when it leaves scope.
     */
    class ScopedAttentionDebugEnv
    {
    public:
        explicit ScopedAttentionDebugEnv(
            std::initializer_list<std::pair<const char *, const char *>> values)
        {
            for (const auto &[name, value] : values)
            {
                Entry entry;
                entry.name = name;
                if (const char *old_value = std::getenv(name))
                {
                    entry.had_value = true;
                    entry.old_value = old_value;
                }
                entries_.push_back(std::move(entry));
                ::setenv(name, value, 1);
            }
            mutableDebugEnv().reload();
        }

        ~ScopedAttentionDebugEnv()
        {
            for (const auto &entry : entries_)
            {
                if (entry.had_value)
                    ::setenv(entry.name.c_str(), entry.old_value.c_str(), 1);
                else
                    ::unsetenv(entry.name.c_str());
            }
            mutableDebugEnv().reload();
        }

        ScopedAttentionDebugEnv(const ScopedAttentionDebugEnv &) = delete;
        ScopedAttentionDebugEnv &operator=(const ScopedAttentionDebugEnv &) = delete;

    private:
        struct Entry
        {
            std::string name;
            bool had_value = false;
            std::string old_value;
        };

        std::vector<Entry> entries_;
    };

    class Test__AttentionComputeStage : public ::testing::Test
    {
    protected:
        MPIContext mpi_ctx_{0, 1, MPI_COMM_WORLD};
        DeviceId device_id_ = DeviceId::cpu();

        void SetUp() override {}
        void TearDown() override {}
    };

    /**
     * @brief Cover every prefill bucket from one physical-device family BOM.
     * @param device Backend whose immutable physical properties are queried.
     * @param mpi_ctx Test-owned tensor allocation context.
     *
     * These are pre-binding descriptor queries, not kernel execution. Each
     * maximum-sized CPU operand supplies the real dtype and tensor capacity;
     * each stage declares the active rows it would capture. No large device
     * allocation or model is required to catch intermediate-M scratch peaks.
     */
    void expectPrefillWorkspaceFamilyCoverage(DeviceId device, MPIContext &mpi_ctx)
    {
        TensorFactory factory(mpi_ctx);
        std::vector<std::unique_ptr<ITensor>> queries;
        queries.push_back(factory.createFP32({4096, 24 * 256}, DeviceId::cpu()));
        queries.push_back(factory.createFP16({4096, 24 * 256}));
        queries.push_back(factory.createBF16({4096, 24 * 256}));
        AttentionComputeStage::Params params;
        params.batch_size = 1;
        params.seq_len = 4096;
        params.kv_len = 4096;
        params.n_heads = 24;
        params.n_kv_heads = 4;
        params.head_dim = 256;
        params.device_id = device;
        params.mpi_ctx = &mpi_ctx;
        params.execution_policy.prefill_parallel_axis =
            attention::AttentionPrefillParallelAxis::GeometrySelected;

        // These kernel dtypes share the workspace ABI even though production
        // model activation admission currently permits FP32 only.
        for (const auto &query : queries)
        {
            params.Q = query.get();
            for (const int context : {4096, 16384})
            {
                params.kv_len = context;
                size_t smallest_partial_bytes = 0;
                for (const int limit : {32, 512, 2048, 4096})
                {
                    SCOPED_TRACE(::testing::Message() << device.toString()
                        << " type=" << query->dtype_name()
                        << " context=" << context << " admitted_M=" << limit);
                    params.seq_len = limit;
                    AttentionComputeStage largest(params);
                    const auto family = largest.getWorkspaceRequirements(1, 24, 256);
                    const auto *partials = family.find("attn_partial_output");
                    ASSERT_NE(partials, nullptr);
                    if (limit == 32)
                        smallest_partial_bytes = partials->size_bytes;
                    if (limit == 4096)
                    {
                        // Identical KV capacity does not imply identical query
                        // capacity. A tiny admitted bucket must not reserve
                        // summaries for unadmitted, much wider query grids.
                        EXPECT_LT(smallest_partial_bytes, partials->size_bytes);
                    }
                    for (const int rows : {1, 16, 17, 32, 64, 128, 256, 512,
                                           1024, 1536, 2048, 3072, 4096})
                    {
                        if (rows > limit)
                            continue;
                        SCOPED_TRACE(::testing::Message() << " M=" << rows);
                        params.seq_len = rows;
                        AttentionComputeStage member(params);
                        const auto required = member.getWorkspaceRequirements(1, 24, 256);
                        for (const auto &buffer : required.buffers)
                        {
                            const auto *published = family.find(buffer.name);
                            ASSERT_NE(published, nullptr) << buffer.name;
                            EXPECT_GE(published->size_bytes, buffer.size_bytes) << buffer.name;
                        }
                    }
                }
            }
        }
    }

    /**
     * @brief Minimal KV cache stub for attention metadata contract tests.
     *
     * The lightweight fake keeps host-coherence and diagnostic regressions in
     * the unit suite without requiring CUDA/ROCm devices or allocating real KV
     * storage.
     */
    class FakeCaptureKVCache final : public IKVCache
    {
    public:
        int cached_tokens = 0;
        mutable int cached_token_queries = 0;
        int canonical_device_cached_tokens = 0;
        int canonical_device_ring_head = 0;
        ActivationPrecision k_precision_value = ActivationPrecision::FP16;
        ActivationPrecision v_precision_value = ActivationPrecision::FP16;
        std::optional<DeviceReadStorage> prepared_read_storage;

        /**
         * @brief Return opaque prepared addresses without reading any payload.
         * @param request Immutable query geometry; the fixture supplies one bank.
         * @return Declared descriptor, or no storage until the test prepares it.
         */
        std::optional<DeviceReadStorage> describeDeviceReadStorage(
            const DeviceReadStorageRequest &request) const override
        {
            (void)request;
            return prepared_read_storage;
        }

        ActivationPrecision k_precision() const override { return k_precision_value; }
        ActivationPrecision v_precision() const override { return v_precision_value; }
        int get_cached_tokens(int, int = 0) const override
        {
            ++cached_token_queries;
            return cached_tokens;
        }
        int max_seq_len() const override { return 4096; }
        int n_layers() const override { return 1; }

        bool get_kv(int, int, ITensor **out_k, ITensor **out_v,
                    int *out_kv_len = nullptr) override
        {
            if (out_k)
                *out_k = nullptr;
            if (out_v)
                *out_v = nullptr;
            if (out_kv_len)
                *out_kv_len = cached_tokens;
            return true;
        }

        bool get_kv(int, int, const ITensor **out_k, const ITensor **out_v,
                    int *out_kv_len = nullptr) const override
        {
            if (out_k)
                *out_k = nullptr;
            if (out_v)
                *out_v = nullptr;
            if (out_kv_len)
                *out_kv_len = cached_tokens;
            return true;
        }

        bool append(int, int, const ITensor *, const ITensor *, int) override
        {
            return false;
        }

        bool resetRequestState(const StateResetContext &) override
        {
            cached_tokens = 0;
            return true;
        }
        bool resetSequenceState(int, const StateResetContext &) override
        {
            cached_tokens = 0;
            return true;
        }
        bool resetLayerSequenceState(
            int,
            int,
            const StateResetContext &) override
        {
            cached_tokens = 0;
            return true;
        }
        bool resetLayerState(int, const StateResetContext &) override
        {
            cached_tokens = 0;
            return true;
        }

        /**
         * @brief Expose stable opaque addresses for device-metadata view tests.
         *
         * This CPU-only fake never dereferences these addresses through a GPU
         * backend. AttentionComputeStage merely wraps them in graph-stable
         * non-owning views while building diagnostic metadata. Providing both
         * pointers keeps the fake faithful to the production GPU cache contract:
         * effective-KV diagnostics may observe only the canonical count/head
         * pair, never a host coherence mirror.
         */
        const int *deviceCachedTokenCountPtr(int, int = 0) const override
        {
            return &canonical_device_cached_tokens;
        }

        const int *deviceRingHeadPtr(int, int = 0) const override
        {
            return &canonical_device_ring_head;
        }
    };

    /**
     * @brief Test that AttentionComputeStage can be constructed with valid params
     */
    TEST_F(Test__AttentionComputeStage, Construction)
    {
        TensorFactory factory(mpi_ctx_);

        // Minimal dimensions
        int seq_len = 4;
        int n_heads = 2;
        int n_kv_heads = 2;
        int head_dim = 8;
        size_t hidden_size = n_heads * head_dim;

        // Create tensors
        auto Q = factory.createFP32({static_cast<size_t>(seq_len), hidden_size}, device_id_);
        auto K = factory.createFP32({static_cast<size_t>(seq_len), static_cast<size_t>(n_kv_heads * head_dim)}, device_id_);
        auto V = factory.createFP32({static_cast<size_t>(seq_len), static_cast<size_t>(n_kv_heads * head_dim)}, device_id_);
        auto output = factory.createFP32({static_cast<size_t>(seq_len), hidden_size}, device_id_);

        // Construct stage
        AttentionComputeStage::Params params;
        params.Q = Q.get();
        params.K = K.get();
        params.V = V.get();
        params.output = output.get();
        params.batch_size = 1;
        params.seq_len = seq_len;
        params.kv_len = seq_len;
        params.n_heads = n_heads;
        params.n_kv_heads = n_kv_heads;
        params.head_dim = head_dim;
        params.causal = true;
        params.mpi_ctx = &mpi_ctx_;
        params.device_id = device_id_;

        auto stage = std::make_unique<AttentionComputeStage>(params);
        ASSERT_NE(stage, nullptr);
        EXPECT_EQ(stage->type(), ComputeStageType::ATTENTION);
    }

    /**
     * @brief Reject pre-RoPE cache bytes anywhere except the captured GPU reader.
     *
     * The policy replaces three independently mutable stage fields. These
     * constructor checks make it impossible for a manually assembled CPU stage,
     * cacheless GPU stage to claim that a later
     * operation will transform K.
     */
    TEST_F(Test__AttentionComputeStage, PreRotaryKeyCachePolicyRequiresCacheBackedGPUReader)
    {
        FakeCaptureKVCache cache;
        AttentionComputeStage::Params params;
        params.execution_policy.key_cache = {
            .encoding = attention::AttentionKeyCacheEncoding::
                PreRotaryDeviceTransform,
            .rope_theta = 10000.0f,
            .partial_rotary_factor = 1.0f,
        };
        params.kv_cache = &cache;

        params.device_id = DeviceId::cpu();
        EXPECT_THROW(
            { AttentionComputeStage stage(params); },
            std::invalid_argument);

        params.device_id = DeviceId::cuda(0);
        params.kv_cache = nullptr;
        EXPECT_THROW(
            { AttentionComputeStage stage(params); },
            std::invalid_argument);

        params.kv_cache = &cache;
        EXPECT_NO_THROW({ AttentionComputeStage stage(params); });

        params.execution_policy.key_cache.partial_rotary_factor = 0.0f;
        EXPECT_THROW(
            { AttentionComputeStage stage(params); },
            std::invalid_argument);
    }

    /**
     * @brief Test supportsBackend for CPU backends
     */
    TEST_F(Test__AttentionComputeStage, SupportsBackend_CPU)
    {
        TensorFactory factory(mpi_ctx_);

        int seq_len = 4;
        int n_heads = 2;
        int n_kv_heads = 2;
        int head_dim = 8;
        size_t hidden_size = n_heads * head_dim;

        auto Q = factory.createFP32({static_cast<size_t>(seq_len), hidden_size}, device_id_);
        auto K = factory.createFP32({static_cast<size_t>(seq_len), static_cast<size_t>(n_kv_heads * head_dim)}, device_id_);
        auto V = factory.createFP32({static_cast<size_t>(seq_len), static_cast<size_t>(n_kv_heads * head_dim)}, device_id_);
        auto output = factory.createFP32({static_cast<size_t>(seq_len), hidden_size}, device_id_);

        AttentionComputeStage::Params params;
        params.Q = Q.get();
        params.K = K.get();
        params.V = V.get();
        params.output = output.get();
        params.batch_size = 1;
        params.seq_len = seq_len;
        params.kv_len = seq_len;
        params.n_heads = n_heads;
        params.n_kv_heads = n_kv_heads;
        params.head_dim = head_dim;

        auto stage = std::make_unique<AttentionComputeStage>(params);

        // Should support CPU backends
        EXPECT_TRUE(stage->supportsBackend(ComputeBackendType::CPU));
        EXPECT_TRUE(stage->supportsBackend(ComputeBackendType::CPU));

        // Unknown backends should not be supported
        EXPECT_FALSE(stage->supportsBackend(static_cast<ComputeBackendType>(999)));
    }

    /**
     * @brief Dump metadata must not observe host KV state during graph capture.
     *
     * Snapshot nodes are assembled inside the same recording window as the
     * production attention launch. A host cached-token query there is both an
     * illegal coherence boundary and a stale-state risk. This test performs no
     * GPU work: the thread-local capture guard and counting cache fake prove
     * that capture-time metadata neither observes host state nor substitutes
     * the declarative projection tensor for an unresolved production cache
     * view. Complete immutable descriptors must be prepared before capture;
     * missing storage and address changes fail without consulting host state.
     */
    TEST_F(Test__AttentionComputeStage, GPUDumpInfoNeverQueriesHostKVState)
    {
        ScopedAttentionDebugEnv env({
            {"LLAMINAR_DEBUG_EFFECTIVE_KV_SNAPSHOT", "1"},
            {"LLAMINAR_DEBUG_EFFECTIVE_KV_SNAPSHOT_LAYER", "0"},
        });
        TensorFactory factory(mpi_ctx_);
        constexpr int seq_len = 8;
        constexpr int n_heads = 4;
        constexpr int n_kv_heads = 2;
        constexpr int head_dim = 16;
        const size_t q_cols = n_heads * head_dim;
        const size_t kv_cols = n_kv_heads * head_dim;

        auto Q = factory.createFP32({seq_len, q_cols}, device_id_);
        FakeCaptureKVCache kv_cache;
        kv_cache.cached_tokens = seq_len;
        const size_t physical_kv_rows = static_cast<size_t>(kv_cache.max_seq_len());
        auto K = factory.createFP32({physical_kv_rows, kv_cols}, device_id_);
        auto V = factory.createFP32({physical_kv_rows, kv_cols}, device_id_);
        auto output = factory.createFP32({seq_len, q_cols}, device_id_);

        AttentionComputeStage::Params params;
        params.Q = Q.get();
        params.K = K.get();
        params.V = V.get();
        params.output = output.get();
        params.batch_size = 1;
        params.seq_len = seq_len;
        params.kv_len = seq_len;
        params.n_heads = n_heads;
        params.n_kv_heads = n_kv_heads;
        params.head_dim = head_dim;
        params.kv_cache = &kv_cache;
        params.layer_idx = 0;
        // These host words are opaque identity sentinels, never GPU payloads.
        // Wrapping them as metadata must not allocate, copy or access a device.
        uint16_t opaque_key = 0;
        uint16_t opaque_value = 0;
        uint16_t changed_key = 0;
        for (DeviceId device : {DeviceId::cuda(0), DeviceId::rocm(0)})
        {
            SCOPED_TRACE(device.toString());
            params.device_id = device;
            kv_cache.prepared_read_storage.reset();
            AttentionComputeStage stage(params);
            EXPECT_THROW(stage.buildDumpInfoImpl(), std::runtime_error)
                << "A missing read descriptor must not silently omit outputs";
            kv_cache.prepared_read_storage = IKVCache::DeviceReadStorage{
                &opaque_key, &opaque_value, physical_kv_rows, kv_cols,
                TensorType::FP16, device};
            {
                GraphCaptureGuard capture;
                EXPECT_THROW(stage.buildDumpInfoImpl(), std::runtime_error)
                    << "Descriptor construction must precede graph recording";
            }

            const auto prepared = stage.buildDumpInfoImpl();
            ASSERT_EQ(prepared.outputs.size(), 5u);
            {
                GraphCaptureGuard capture;
                const StageDumpInfo captured = stage.buildDumpInfoImpl();
                ASSERT_EQ(captured.outputs.size(), prepared.outputs.size());
                const auto &effective_k = captured.outputs[1];
                const auto &effective_v = captured.outputs[2];
                EXPECT_STREQ(effective_k.name, "effective_k");
                EXPECT_STREQ(effective_v.name, "effective_v");
                EXPECT_STREQ(effective_k.dtype, "FP16");
                EXPECT_EQ(effective_k.rows, physical_kv_rows);
                EXPECT_EQ(effective_k.cols, kv_cols);
                ASSERT_NE(effective_k.tensor, nullptr);
                ASSERT_NE(effective_v.tensor, nullptr);
                EXPECT_NE(effective_k.tensor, K.get());
                EXPECT_NE(effective_v.tensor, V.get());
                EXPECT_EQ(effective_k.tensor->gpu_data_ptr(), &opaque_key);
                EXPECT_EQ(effective_v.tensor->gpu_data_ptr(), &opaque_value);
            }
            kv_cache.prepared_read_storage->key = &changed_key;
            EXPECT_THROW(stage.buildDumpInfoImpl(), std::runtime_error)
                << "An admitted pointer must not silently follow new storage";
            EXPECT_EQ(kv_cache.cached_token_queries, 0)
                << "Neither preparation nor recording may query host KV state";
        }
    }

    /**
     * @brief Test getDumpInfo returns valid scalar info
     */
    TEST_F(Test__AttentionComputeStage, GetDumpInfo)
    {
        TensorFactory factory(mpi_ctx_);

        int seq_len = 8;
        int n_heads = 4;
        int n_kv_heads = 2;
        int head_dim = 16;
        size_t hidden_size = n_heads * head_dim;

        auto Q = factory.createFP32({static_cast<size_t>(seq_len), hidden_size}, device_id_);
        auto K = factory.createFP32({static_cast<size_t>(seq_len), static_cast<size_t>(n_kv_heads * head_dim)}, device_id_);
        auto V = factory.createFP32({static_cast<size_t>(seq_len), static_cast<size_t>(n_kv_heads * head_dim)}, device_id_);
        auto output = factory.createFP32({static_cast<size_t>(seq_len), hidden_size}, device_id_);

        AttentionComputeStage::Params params;
        params.Q = Q.get();
        params.K = K.get();
        params.V = V.get();
        params.output = output.get();
        params.batch_size = 1;
        params.seq_len = seq_len;
        params.kv_len = seq_len;
        params.n_heads = n_heads;
        params.n_kv_heads = n_kv_heads;
        params.head_dim = head_dim;
        params.causal = true;
        params.window_size = -1;
        params.device_id = device_id_;

        auto stage = std::make_unique<AttentionComputeStage>(params);
        StageDumpInfo info = stage->getDumpInfo();

        // Check scalars captured key dimensions
        EXPECT_FALSE(info.scalars.empty());

        // Find specific scalars
        bool found_seq_len = false;
        bool found_n_heads = false;
        for (const auto &s : info.scalars)
        {
            if (std::string(s.name) == "seq_len")
            {
                found_seq_len = true;
                EXPECT_EQ(static_cast<int>(s.value), seq_len);
            }
            if (std::string(s.name) == "n_heads")
            {
                found_n_heads = true;
                EXPECT_EQ(static_cast<int>(s.value), n_heads);
            }
        }
        EXPECT_TRUE(found_seq_len);
        EXPECT_TRUE(found_n_heads);
    }

    /**
     * @brief Test estimatedFlops calculation
     */
    TEST_F(Test__AttentionComputeStage, EstimatedFlops)
    {
        TensorFactory factory(mpi_ctx_);

        int seq_len = 8;
        int kv_len = 16;
        int n_heads = 4;
        int n_kv_heads = 2;
        int head_dim = 16;
        size_t hidden_size = n_heads * head_dim;

        auto Q = factory.createFP32({static_cast<size_t>(seq_len), hidden_size}, device_id_);
        auto K = factory.createFP32({static_cast<size_t>(kv_len), static_cast<size_t>(n_kv_heads * head_dim)}, device_id_);
        auto V = factory.createFP32({static_cast<size_t>(kv_len), static_cast<size_t>(n_kv_heads * head_dim)}, device_id_);
        auto output = factory.createFP32({static_cast<size_t>(seq_len), hidden_size}, device_id_);

        AttentionComputeStage::Params params;
        params.Q = Q.get();
        params.K = K.get();
        params.V = V.get();
        params.output = output.get();
        params.batch_size = 1;
        params.seq_len = seq_len;
        params.kv_len = kv_len;
        params.n_heads = n_heads;
        params.n_kv_heads = n_kv_heads;
        params.head_dim = head_dim;

        auto stage = std::make_unique<AttentionComputeStage>(params);
        size_t flops = stage->estimatedFlops();

        // FLOPs should be:
        // Q@K^T: 2 * batch * n_heads * seq_len * kv_len * head_dim = 2*1*4*8*16*16 = 16384
        // softmax: ~4 * batch * n_heads * seq_len * kv_len = 4*1*4*8*16 = 2048
        // scores@V: 2 * batch * n_heads * seq_len * kv_len * head_dim = 16384
        // Total: 16384 + 2048 + 16384 = 34816
        size_t expected_qk = 2ULL * 1 * n_heads * seq_len * kv_len * head_dim;
        size_t expected_softmax = 4ULL * 1 * n_heads * seq_len * kv_len;
        size_t expected_sv = expected_qk;
        size_t expected_total = expected_qk + expected_softmax + expected_sv;

        EXPECT_EQ(flops, expected_total);
    }

    /**
     * @brief Test basic execute with FP32 tensors
     *
     * This test verifies that AttentionComputeStage::execute() can successfully
     * dispatch to the underlying attention kernel via KernelFactory.
     */
    TEST_F(Test__AttentionComputeStage, Execute_FP32_Basic)
    {
        TensorFactory factory(mpi_ctx_);

        // Small attention problem
        int seq_len = 2;
        int n_heads = 2;
        int n_kv_heads = 2;
        int head_dim = 4;
        size_t hidden_size = n_heads * head_dim;

        // Create tensors
        auto Q = factory.createFP32({static_cast<size_t>(seq_len), hidden_size}, device_id_);
        auto K = factory.createFP32({static_cast<size_t>(seq_len), static_cast<size_t>(n_kv_heads * head_dim)}, device_id_);
        auto V = factory.createFP32({static_cast<size_t>(seq_len), static_cast<size_t>(n_kv_heads * head_dim)}, device_id_);
        auto output = factory.createFP32({static_cast<size_t>(seq_len), hidden_size}, device_id_);

        // Initialize with simple values
        float *Q_data = Q->mutable_data();
        float *K_data = K->mutable_data();
        float *V_data = V->mutable_data();
        float *out_data = output->mutable_data();

        size_t total_q = seq_len * hidden_size;
        size_t total_kv = seq_len * n_kv_heads * head_dim;

        // Initialize Q, K, V with small values to avoid numerical issues
        for (size_t i = 0; i < total_q; ++i)
        {
            Q_data[i] = 0.1f * (i % 4);
        }
        for (size_t i = 0; i < total_kv; ++i)
        {
            K_data[i] = 0.1f * ((i + 1) % 4);
            V_data[i] = 0.1f * ((i + 2) % 4);
        }
        for (size_t i = 0; i < total_q; ++i)
        {
            out_data[i] = -999.0f; // Sentinel value
        }

        // Create workspace for attention scores
        auto workspace_scores = factory.createFP32(
            {static_cast<size_t>(n_heads * seq_len), static_cast<size_t>(seq_len)},
            device_id_);

        // Configure stage params
        AttentionComputeStage::Params params;
        params.Q = Q.get();
        params.K = K.get();
        params.V = V.get();
        params.output = output.get();
        params.batch_size = 1;
        params.seq_len = seq_len;
        params.kv_len = seq_len;
        params.n_heads = n_heads;
        params.n_kv_heads = n_kv_heads;
        params.head_dim = head_dim;
        params.causal = true;
        params.window_size = -1;
        params.workspace_scores = workspace_scores.get();
        params.mpi_ctx = &mpi_ctx_;
        params.device_id = device_id_;

        // Create and execute stage
        auto stage = std::make_unique<AttentionComputeStage>(params);

        // Execute with no device context (CPU execution)
        bool success = stage->execute(nullptr);
        EXPECT_TRUE(success) << "AttentionComputeStage::execute() should succeed";

        // Verify output was modified (not sentinel values)
        bool output_modified = false;
        for (size_t i = 0; i < total_q; ++i)
        {
            if (std::abs(out_data[i] - (-999.0f)) > 1e-6f)
            {
                output_modified = true;
                break;
            }
        }
        EXPECT_TRUE(output_modified) << "Output should be modified after execution";

        // Verify output is finite
        for (size_t i = 0; i < total_q; ++i)
        {
            EXPECT_TRUE(std::isfinite(out_data[i])) << "Output[" << i << "] = " << out_data[i] << " should be finite";
        }
    }

    /** @test The common guard accepts odd global mappings and rejects malformed bounds without integer overflow. */
    TEST(AttentionHeadMapping, OriginalGlobalIntervalsAndMalformedBounds)
    {
        for (const int start : {0, 3, 6, 9, 12, 15, 18, 21})
            EXPECT_TRUE(attention::isValidHeadMapping({3, 2, start, 12}));
        // Unequal GQA partitions can straddle the global KV group boundary.
        EXPECT_TRUE(attention::isValidHeadMapping({5, 2, 5, 7}));
        EXPECT_TRUE(attention::isValidHeadMapping({4, 2, 0, 0}));
        EXPECT_FALSE(attention::isValidHeadMapping({3, 2, 0, 0}));
        EXPECT_FALSE(attention::isValidHeadMapping({3, 2, 22, 12}));
        EXPECT_FALSE(attention::isValidHeadMapping({1, 2, 24, 12}));
        EXPECT_FALSE(attention::isValidHeadMapping({3, 2, -1, 12}));
        EXPECT_FALSE(attention::isValidHeadMapping({3, 2, 0, -1}));
        EXPECT_FALSE(attention::isValidHeadMapping({0, 2, 0, 12}));
        EXPECT_FALSE(attention::isValidHeadMapping({3, 0, 0, 12}));
        constexpr int largest = std::numeric_limits<int>::max();
        EXPECT_TRUE(attention::isValidHeadMapping({largest, 2, largest, largest}));
        EXPECT_FALSE(attention::isValidHeadMapping({largest, 1, largest, largest}));
    }

    /** @test Actual CPU stages retain original24Q/2KV semantics for every TP2/4/8 interval and reverse order. */
    TEST_F(Test__AttentionComputeStage, Execute_FP32_QwenReplicatedKVExactGlobalIntervals)
    {
        TensorFactory factory(mpi_ctx_);
        constexpr int dimension = 256;
        for (const int degree : {2, 4, 8})
            for (const bool reversed : {false, true})
            {
                std::vector<DeviceId> order;
                for (int participant = 0; participant < degree; ++participant)
                    order.push_back(DeviceId::cuda(participant)); // Metadata only: execution below is CPU.
                if (reversed) std::reverse(order.begin(), order.end());
                const auto assignment = TensorParallelConfig::equalSplit(degree, 24, 2, 1024, 32000, order);
                ASSERT_TRUE(assignment.validate()) << assignment.validationError();
                for (const auto &local : assignment.assignments())
                    for (const int rows : {1, 9})
                    {
                        SCOPED_TRACE(::testing::Message() << " degree=" << degree << " participant="
                            << local.local_rank << " start=" << local.head_start << " rows=" << rows
                            << " reversed=" << reversed);
                        const int kv_rows = rows == 1 ? 7 : rows;
                        const auto query_width = static_cast<std::size_t>(local.head_count * dimension);
                        const auto kv_width = static_cast<std::size_t>(local.kv_head_count * dimension);
                        auto query = factory.createFP32({static_cast<std::size_t>(rows), query_width}, device_id_);
                        auto key = factory.createFP32({static_cast<std::size_t>(kv_rows), kv_width}, device_id_);
                        auto value = factory.createFP32({static_cast<std::size_t>(kv_rows), kv_width}, device_id_);
                        auto result = factory.createFP32({static_cast<std::size_t>(rows), query_width}, device_id_);
                        std::fill_n(query->mutable_data(), query->numel(), 0.0f);
                        std::fill_n(key->mutable_data(), key->numel(), 0.0f);
                        std::fill_n(result->mutable_data(), result->numel(), -91.0f);
                        // Constant, distinct original KV values make the oracle
                        // independent of the production head-mapping function.
                        for (int row = 0; row < kv_rows; ++row)
                            for (int head = 0; head < local.kv_head_count; ++head)
                                std::fill_n(value->mutable_data() + static_cast<std::size_t>(row) * kv_width
                                    + head * dimension, dimension, static_cast<float>(local.kv_head_start + head + 1));
                        AttentionComputeStage::Params params;
                        params.Q = query.get(); params.K = key.get(); params.V = value.get();
                        params.output = result.get(); params.seq_len = rows; params.kv_len = kv_rows;
                        params.batch_size = 1; params.n_heads = local.head_count;
                        params.n_kv_heads = local.kv_head_count; params.head_dim = dimension;
                        params.head_start = local.head_start;
                        params.gqa_n_rep = degree == 2 ? 0 : 12;
                        params.causal = true; params.mpi_ctx = &mpi_ctx_; params.device_id = device_id_;
                        AttentionComputeStage stage(params);
                        ASSERT_TRUE(stage.execute(nullptr));
                        for (int row = 0; row < rows; ++row)
                            for (int head = 0; head < local.head_count; ++head)
                                for (int d = 0; d < dimension; ++d)
                                    EXPECT_NEAR(result->data()[static_cast<std::size_t>(row) * query_width + head * dimension + d],
                                        static_cast<float>((local.head_start + head) / 12 + 1), 2e-5f);
                    }
            }
    }

    /** @test A missing global ratio or out-of-range original Q interval cannot publish CPU output. */
    TEST_F(Test__AttentionComputeStage, Execute_FP32_ReplicatedKVRejectsMalformedMappingBeforeOutput)
    {
        TensorFactory factory(mpi_ctx_);
        auto query = factory.createFP32({1, 3 * 256}, device_id_);
        auto key = factory.createFP32({1, 2 * 256}, device_id_);
        auto value = factory.createFP32({1, 2 * 256}, device_id_);
        auto result = factory.createFP32({1, 3 * 256}, device_id_);
        std::fill_n(query->mutable_data(), query->numel(), 0.0f);
        std::fill_n(key->mutable_data(), key->numel(), 0.0f);
        std::fill_n(value->mutable_data(), value->numel(), 1.0f);
        for (const auto &mapping : std::vector<attention::HeadMappingGeometry>{{3, 2, 0, 0},
                {3, 2, 22, 12}, {3, 2, -1, 12}, {3, 2, 0, -1}})
        {
            std::fill_n(result->mutable_data(), result->numel(), -91.0f);
            AttentionComputeStage::Params params;
            params.Q = query.get(); params.K = key.get(); params.V = value.get(); params.output = result.get();
            params.batch_size = 1; params.seq_len = 1; params.kv_len = 1;
            params.n_heads = mapping.local_query_heads; params.n_kv_heads = mapping.visible_kv_heads;
            params.head_dim = 256; params.head_start = mapping.head_start; params.gqa_n_rep = mapping.replicated_gqa_n_rep;
            params.causal = true; params.mpi_ctx = &mpi_ctx_; params.device_id = device_id_;
            AttentionComputeStage stage(params);
            EXPECT_FALSE(stage.execute(nullptr));
            EXPECT_TRUE(std::all_of(result->data(), result->data() + result->numel(),
                [](float v) { return v == -91.0f; }));
        }
    }

    /**
     * @brief Test execute with GQA (n_kv_heads < n_heads)
     */
    TEST_F(Test__AttentionComputeStage, Execute_FP32_GQA)
    {
        TensorFactory factory(mpi_ctx_);

        // GQA configuration: 4 query heads, 2 KV heads (ratio 2:1)
        int seq_len = 4;
        int n_heads = 4;
        int n_kv_heads = 2;
        int head_dim = 8;
        size_t hidden_size = n_heads * head_dim;

        auto Q = factory.createFP32({static_cast<size_t>(seq_len), hidden_size}, device_id_);
        auto K = factory.createFP32({static_cast<size_t>(seq_len), static_cast<size_t>(n_kv_heads * head_dim)}, device_id_);
        auto V = factory.createFP32({static_cast<size_t>(seq_len), static_cast<size_t>(n_kv_heads * head_dim)}, device_id_);
        auto output = factory.createFP32({static_cast<size_t>(seq_len), hidden_size}, device_id_);

        // Initialize with random-ish values
        float *Q_data = Q->mutable_data();
        float *K_data = K->mutable_data();
        float *V_data = V->mutable_data();

        for (size_t i = 0; i < Q->numel(); ++i)
            Q_data[i] = 0.05f * ((i * 7) % 11 - 5);
        for (size_t i = 0; i < K->numel(); ++i)
            K_data[i] = 0.05f * ((i * 13) % 11 - 5);
        for (size_t i = 0; i < V->numel(); ++i)
            V_data[i] = 0.05f * ((i * 17) % 11 - 5);

        auto workspace_scores = factory.createFP32(
            {static_cast<size_t>(n_heads * seq_len), static_cast<size_t>(seq_len)},
            device_id_);

        AttentionComputeStage::Params params;
        params.Q = Q.get();
        params.K = K.get();
        params.V = V.get();
        params.output = output.get();
        params.batch_size = 1;
        params.seq_len = seq_len;
        params.kv_len = seq_len;
        params.n_heads = n_heads;
        params.n_kv_heads = n_kv_heads;
        params.head_dim = head_dim;
        params.causal = true;
        params.workspace_scores = workspace_scores.get();
        params.mpi_ctx = &mpi_ctx_;
        params.device_id = device_id_;

        auto stage = std::make_unique<AttentionComputeStage>(params);
        bool success = stage->execute(nullptr);
        EXPECT_TRUE(success) << "GQA attention should succeed";

        // Verify output is valid
        float *out_data = output->mutable_data();
        for (size_t i = 0; i < output->numel(); ++i)
        {
            EXPECT_TRUE(std::isfinite(out_data[i])) << "GQA output[" << i << "] should be finite";
        }
    }

    TEST_F(Test__AttentionComputeStage, ContinuationCausalMaskMatchesFullPrefillForQwen35GQA)
    {
        TensorFactory factory(mpi_ctx_);

        constexpr int total_len = 9;
        constexpr int prefix_len = 4;
        constexpr int suffix_len = total_len - prefix_len;
        constexpr int n_heads = 8;
        constexpr int n_kv_heads = 2;
        constexpr int head_dim = 256;
        constexpr size_t q_cols = static_cast<size_t>(n_heads * head_dim);
        constexpr size_t kv_cols = static_cast<size_t>(n_kv_heads * head_dim);

        auto Q_full = factory.createFP32({total_len, q_cols}, device_id_);
        auto K_full = factory.createFP32({total_len, kv_cols}, device_id_);
        auto V_full = factory.createFP32({total_len, kv_cols}, device_id_);
        auto O_full = factory.createFP32({total_len, q_cols}, device_id_);
        auto Q_suffix = factory.createFP32({suffix_len, q_cols}, device_id_);
        auto O_suffix = factory.createFP32({suffix_len, q_cols}, device_id_);

        float *q_full = Q_full->mutable_data();
        float *k_full = K_full->mutable_data();
        float *v_full = V_full->mutable_data();
        for (size_t i = 0; i < Q_full->numel(); ++i)
            q_full[i] = std::sin(static_cast<float>(i % 251) * 0.013f) * 0.05f;
        for (size_t i = 0; i < K_full->numel(); ++i)
            k_full[i] = std::cos(static_cast<float>(i % 257) * 0.011f) * 0.05f;
        for (size_t i = 0; i < V_full->numel(); ++i)
            v_full[i] = std::sin(static_cast<float>(i % 263) * 0.017f) * 0.05f;

        std::copy(q_full + static_cast<size_t>(prefix_len) * q_cols,
                  q_full + static_cast<size_t>(total_len) * q_cols,
                  Q_suffix->mutable_data());

        AttentionComputeStage::Params full_params;
        full_params.Q = Q_full.get();
        full_params.K = K_full.get();
        full_params.V = V_full.get();
        full_params.output = O_full.get();
        full_params.batch_size = 1;
        full_params.seq_len = total_len;
        full_params.kv_len = total_len;
        full_params.n_heads = n_heads;
        full_params.n_kv_heads = n_kv_heads;
        full_params.head_dim = head_dim;
        full_params.causal = true;
        full_params.device_id = device_id_;
        full_params.mpi_ctx = &mpi_ctx_;

        AttentionComputeStage full_stage(full_params);
        ASSERT_TRUE(full_stage.execute(nullptr));

        AttentionComputeStage::Params suffix_params = full_params;
        suffix_params.Q = Q_suffix.get();
        suffix_params.output = O_suffix.get();
        suffix_params.seq_len = suffix_len;
        suffix_params.kv_len = total_len;
        suffix_params.position_offset = prefix_len;

        AttentionComputeStage suffix_stage(suffix_params);
        ASSERT_TRUE(suffix_stage.execute(nullptr));

        const float *full_out = O_full->data() + static_cast<size_t>(prefix_len) * q_cols;
        const float *suffix_out = O_suffix->data();
        float max_diff = 0.0f;
        for (size_t i = 0; i < static_cast<size_t>(suffix_len) * q_cols; ++i)
        {
            max_diff = std::max(max_diff, std::abs(full_out[i] - suffix_out[i]));
        }

        EXPECT_LT(max_diff, 2e-5f)
            << "Continuation causal position offset must match one-shot causal attention "
               "for suffix rows";
    }

    /**
     * @brief Test factory method createAttentionCompute
     */
    TEST_F(Test__AttentionComputeStage, FactoryMethod)
    {
        TensorFactory factory(mpi_ctx_);

        int seq_len = 4;
        int n_heads = 2;
        int n_kv_heads = 2;
        int head_dim = 8;
        size_t hidden_size = n_heads * head_dim;

        auto Q = factory.createFP32({static_cast<size_t>(seq_len), hidden_size}, device_id_);
        auto K = factory.createFP32({static_cast<size_t>(seq_len), static_cast<size_t>(n_kv_heads * head_dim)}, device_id_);
        auto V = factory.createFP32({static_cast<size_t>(seq_len), static_cast<size_t>(n_kv_heads * head_dim)}, device_id_);
        auto output = factory.createFP32({static_cast<size_t>(seq_len), hidden_size}, device_id_);

        AttentionComputeStage::Params params;
        params.Q = Q.get();
        params.K = K.get();
        params.V = V.get();
        params.output = output.get();
        params.batch_size = 1;
        params.seq_len = seq_len;
        params.kv_len = seq_len;
        params.n_heads = n_heads;
        params.n_kv_heads = n_kv_heads;
        params.head_dim = head_dim;

        // Use factory method
        auto stage = ComputeStageFactory::createAttentionCompute(params);
        ASSERT_NE(stage, nullptr);
        EXPECT_EQ(stage->type(), ComputeStageType::ATTENTION);
    }

    /**
     * @brief Local attention geometry must win over smaller and larger hints.
     *
     * A two-rank Qwen2 graph executes seven of fourteen Q heads per rank.
     * Taking max(global hint, local heads) inflated its runtime scratch beyond
     * the correctly admitted local BOM. Sweep TP degrees and worker counts:
     * CPU split cardinality depends on both, including non-divisible teams.
     * No kernel is launched and no GPU or model is required.
     */
    TEST_F(Test__AttentionComputeStage, CPUWorkspaceUsesExactParticipantGeometry)
    {
        /** Restore caller OpenMP policy even when an assertion exits early. */
        struct ThreadPolicyScope
        {
            int original = omp_get_max_threads();
            /** Restore the process test thread's inherited worker budget. */
            ~ThreadPolicyScope() { omp_set_num_threads(original); }
        } thread_policy;
        TensorFactory factory(mpi_ctx_);
        constexpr int global_heads = 14;
        constexpr int head_dim = 64;
        for (const int workers : {1, 3, 7, 28, 56})
        {
            omp_set_num_threads(workers);
            for (int tp = 1; tp <= 8; ++tp)
            {
                const int local_heads = (global_heads + tp - 1) / tp;
                auto Q = factory.createFP32(
                    {1u, static_cast<size_t>(local_heads * head_dim)}, device_id_);
                AttentionComputeStage::Params params;
                params.device_id = device_id_;
                params.Q = Q.get();
                params.n_heads = local_heads;
                params.n_kv_heads = 1;
                params.head_dim = head_dim;
                params.batch_size = 1;
                AttentionComputeStage stage(params);
                const auto expected = attention_workspace::cpuParallelRequirements({
                    .compact_query_rows = attention::kMaxGroupedVerifierAttentionRows,
                    .local_query_heads = local_heads,
                    .head_dim = head_dim,
                    .worker_count = workers,
                });
                for (const int rows : {1, 9, 16, 512})
                {
                    for (const int hinted_heads : {0, local_heads / 2, global_heads})
                    {
                        SCOPED_TRACE(::testing::Message()
                                     << "workers=" << workers << " tp=" << tp
                                     << " rows=" << rows << " hinted_heads=" << hinted_heads);
                        const auto actual = stage.getWorkspaceRequirements(
                            rows, hinted_heads, head_dim);
                        ASSERT_EQ(actual.buffers.size(), expected.buffers.size());
                        for (const auto &buffer : expected.buffers)
                        {
                            const auto *found = actual.find(buffer.name);
                            ASSERT_NE(found, nullptr);
                            EXPECT_EQ(found->size_bytes, buffer.size_bytes);
                        }
                        EXPECT_EQ(actual.total_bytes_with_alignment(),
                                  expected.total_bytes_with_alignment());
                    }
                }
                // CPU workspace is independent of prompt length: query
                // ownership uses worker storage, and geometry-selected context
                // ownership never exceeds the admitted fewer-than-workers wave.
                params.seq_len = 512;
                AttentionComputeStage prompt_stage(params);
                const auto prompt_actual = prompt_stage.getWorkspaceRequirements(512, global_heads, head_dim);
                ASSERT_NE(prompt_actual.find(attention_workspace::kCPUCanonicalScores), nullptr);
                EXPECT_EQ(prompt_actual.total_bytes_with_alignment(), expected.total_bytes_with_alignment());

                // Generic tensor-width hints are not attention head dimensions.
                EXPECT_EQ(stage.getWorkspaceRequirements(1, global_heads, global_heads * head_dim)
                              .total_bytes_with_alignment(),
                          expected.total_bytes_with_alignment());
            }
        }
    }

#ifdef HAVE_ROCM
    TEST_F(Test__AttentionComputeStage, ROCmWorkspaceRequirementsCoverStageShapeAndGroupedVerifierRows)
    {
        // Native descriptor planning consumes the same admitted physical facts
        // as production startup; keep this out of the device-free SetUp path.
        initializeROCmHardwareMetadata();
        expectPrefillWorkspaceFamilyCoverage(DeviceId::rocm(0), mpi_ctx_);
        TensorFactory factory(mpi_ctx_);

        /*
         * Regressions for Qwen3.5 MoE long-context MTP: graph-level hints can
         * describe eight heads while this stage executes sixteen, and the same
         * one-request graph later executes up to four verifier rows.  Split
         * decode scratch must cover both maxima. The production descriptor
         * planner queries physical-device properties, so this is a model-free
         * Integration proof even though it does not launch attention kernels.
         */
        constexpr int seq_len = 1;
        constexpr int kv_len = 513;
        constexpr int stage_heads = 16;
        constexpr int hinted_heads = 8;
        constexpr int n_kv_heads = 2;
        constexpr int head_dim = 256;
        constexpr int default_decode_splits = 8;
        constexpr int grouped_verifier_rows = 4;

        auto Q = factory.createFP32(
            {static_cast<size_t>(seq_len), static_cast<size_t>(stage_heads * head_dim)},
            DeviceId::cpu());
        auto K = factory.createFP32(
            {static_cast<size_t>(kv_len), static_cast<size_t>(n_kv_heads * head_dim)},
            DeviceId::cpu());
        auto V = factory.createFP32(
            {static_cast<size_t>(kv_len), static_cast<size_t>(n_kv_heads * head_dim)},
            DeviceId::cpu());
        auto output = factory.createFP32(
            {static_cast<size_t>(seq_len), static_cast<size_t>(stage_heads * head_dim)},
            DeviceId::cpu());

        AttentionComputeStage::Params params;
        params.Q = Q.get();
        params.K = K.get();
        params.V = V.get();
        params.output = output.get();
        params.batch_size = 1;
        params.seq_len = seq_len;
        params.kv_len = kv_len;
        params.n_heads = stage_heads;
        params.n_kv_heads = n_kv_heads;
        params.head_dim = head_dim;
        params.causal = false;
        params.device_id = DeviceId::rocm(0);
        params.mpi_ctx = &mpi_ctx_;

        AttentionComputeStage stage(params);
        WorkspaceRequirements reqs = stage.getWorkspaceRequirements(
            /*m=*/seq_len,
            /*n=*/hinted_heads,
            /*k=*/head_dim);

        const auto *partial_output = reqs.find(rocm::AttentionWorkspaceBuffers::PARTIAL_OUTPUT);
        const auto *partial_m = reqs.find(rocm::AttentionWorkspaceBuffers::PARTIAL_M);
        const auto *partial_l = reqs.find(rocm::AttentionWorkspaceBuffers::PARTIAL_L);
        ASSERT_NE(partial_output, nullptr);
        ASSERT_NE(partial_m, nullptr);
        ASSERT_NE(partial_l, nullptr);

        const size_t expected_partial_output = static_cast<size_t>(grouped_verifier_rows) *
                                               static_cast<size_t>(stage_heads) *
                                               static_cast<size_t>(default_decode_splits) *
                                               static_cast<size_t>(head_dim) *
                                               sizeof(float);
        const size_t expected_partial_meta = static_cast<size_t>(grouped_verifier_rows) *
                                             static_cast<size_t>(stage_heads) *
                                             static_cast<size_t>(default_decode_splits) *
                                             sizeof(float);
        const size_t old_underallocated_partial_output = static_cast<size_t>(seq_len) *
                                                         static_cast<size_t>(hinted_heads) *
                                                         static_cast<size_t>(default_decode_splits) *
                                                         static_cast<size_t>(head_dim) *
                                                         sizeof(float);

        EXPECT_GE(partial_output->size_bytes, expected_partial_output);
        EXPECT_GE(partial_m->size_bytes, expected_partial_meta);
        EXPECT_GE(partial_l->size_bytes, expected_partial_meta);
        EXPECT_GT(partial_output->size_bytes, old_underallocated_partial_output)
            << "Attention workspace must cover both the stage's real head count "
               "and the maximum grouped verifier row span";

        // An unrelated global-model hint must not enlarge this local member.
        const auto oversized_hint = stage.getWorkspaceRequirements(
            seq_len, stage_heads * 8, head_dim * 8);
        ASSERT_EQ(oversized_hint.buffers.size(), reqs.buffers.size());
        for (const auto &buffer : reqs.buffers)
        {
            const auto *found = oversized_hint.find(buffer.name);
            ASSERT_NE(found, nullptr);
            EXPECT_EQ(found->size_bytes, buffer.size_bytes);
        }
    }
#endif

#ifdef HAVE_CUDA
    TEST_F(Test__AttentionComputeStage, CUDAWorkspaceRequirementsCoverStageShapeAndGroupedVerifierRows)
    {
        // Native descriptor planning consumes the same admitted physical facts
        // as production startup; keep this out of the device-free SetUp path.
        initializeCUDAHardwareMetadata();
        expectPrefillWorkspaceFamilyCoverage(DeviceId::cuda(0), mpi_ctx_);
        TensorFactory factory(mpi_ctx_);

        /*
         * Mirror the ROCm production-shape proof for CUDA.  CUDA uses a larger
         * conservative split bound, but it has the same M=2..4 verifier-row
         * lifetime and must not depend on an unrelated graph hint happening to
         * request a multi-row workspace first.
         */
        constexpr int seq_len = 1;
        constexpr int kv_len = 513;
        constexpr int stage_heads = 16;
        constexpr int hinted_heads = 8;
        constexpr int n_kv_heads = 2;
        constexpr int head_dim = 256;
        constexpr int max_decode_splits = 32;
        constexpr int grouped_verifier_rows = 4;

        auto Q = factory.createFP32(
            {static_cast<size_t>(seq_len), static_cast<size_t>(stage_heads * head_dim)},
            DeviceId::cpu());
        auto K = factory.createFP32(
            {static_cast<size_t>(kv_len), static_cast<size_t>(n_kv_heads * head_dim)},
            DeviceId::cpu());
        auto V = factory.createFP32(
            {static_cast<size_t>(kv_len), static_cast<size_t>(n_kv_heads * head_dim)},
            DeviceId::cpu());
        auto output = factory.createFP32(
            {static_cast<size_t>(seq_len), static_cast<size_t>(stage_heads * head_dim)},
            DeviceId::cpu());

        AttentionComputeStage::Params params;
        params.Q = Q.get();
        params.K = K.get();
        params.V = V.get();
        params.output = output.get();
        params.batch_size = 1;
        params.seq_len = seq_len;
        params.kv_len = kv_len;
        params.n_heads = stage_heads;
        params.n_kv_heads = n_kv_heads;
        params.head_dim = head_dim;
        params.causal = false;
        params.device_id = DeviceId::cuda(0);
        params.mpi_ctx = &mpi_ctx_;

        AttentionComputeStage stage(params);
        WorkspaceRequirements reqs = stage.getWorkspaceRequirements(
            /*m=*/seq_len,
            /*n=*/hinted_heads,
            /*k=*/head_dim);

        const auto *partial_output = reqs.find(cuda::AttentionWorkspaceBuffers::PARTIAL_OUTPUT);
        const auto *partial_m = reqs.find(cuda::AttentionWorkspaceBuffers::PARTIAL_M);
        const auto *partial_l = reqs.find(cuda::AttentionWorkspaceBuffers::PARTIAL_L);
        ASSERT_NE(partial_output, nullptr);
        ASSERT_NE(partial_m, nullptr);
        ASSERT_NE(partial_l, nullptr);

        const size_t expected_partial_output =
            static_cast<size_t>(grouped_verifier_rows) *
            static_cast<size_t>(stage_heads) *
            static_cast<size_t>(max_decode_splits) *
            static_cast<size_t>(head_dim) * sizeof(float);
        const size_t expected_partial_meta =
            static_cast<size_t>(grouped_verifier_rows) *
            static_cast<size_t>(stage_heads) *
            static_cast<size_t>(max_decode_splits) * sizeof(float);

        EXPECT_GE(partial_output->size_bytes, expected_partial_output);
        EXPECT_GE(partial_m->size_bytes, expected_partial_meta);
        EXPECT_GE(partial_l->size_bytes, expected_partial_meta);

        // Mirror the local-geometry ownership proof on the CUDA backend.
        const auto oversized_hint = stage.getWorkspaceRequirements(
            seq_len, stage_heads * 8, head_dim * 8);
        ASSERT_EQ(oversized_hint.buffers.size(), reqs.buffers.size());
        for (const auto &buffer : reqs.buffers)
        {
            const auto *found = oversized_hint.find(buffer.name);
            ASSERT_NE(found, nullptr);
            EXPECT_EQ(found->size_bytes, buffer.size_bytes);
        }
    }
#endif

} // namespace

namespace
{
/** @brief A PMA-backed packed fixture with exact per-layer storage and startup seats. */
struct PackedAttentionFixture
{
    using Section = PhysicalPagePool::FrameSection;
    const DeviceId device = DeviceId::cpu();
    const CPUStoragePlacement placement = CPUStoragePlacement::local();
    const int heads, dimension, block;
    const std::size_t width;
    MPIContext mpi{0, 1, MPI_COMM_WORLD};
    TensorFactory factory{mpi};
    CPUDeviceContext context{device};
    std::shared_ptr<PhysicalMemoryAuthority> authority;
    std::shared_ptr<PhysicalPagePool> pool;
    std::shared_ptr<CPUFP32PagedKVTable> table;
    std::vector<std::unique_ptr<PooledKVBlockForward>> forwards;

    PackedAttentionFixture(int block_size, int kv_heads = 2, int head_dim = 8,
                           std::size_t layers = 3, std::size_t seats = 1,
                           std::size_t frames = 32, std::size_t blocks = 16)
        : heads(kv_heads), dimension(head_dim), block(block_size),
          width(static_cast<std::size_t>(heads) * dimension)
    {
        const auto pool_geometry = test::testPool(frames,
            test::kvPage(block, heads, dimension, KVStorageFormat::FP32, layers), seats * 2 + 2, blocks);
        const CPUFP32PagedKVTableGeometry table_geometry{blocks, 2 * seats + 2, 4, block, 2 * frames + 4};
        const auto bytes = PhysicalPagePool::physicalBytes(pool_geometry, device, placement) +
            CPUFP32PagedKVTable::physicalBytes(table_geometry, device, placement) +
            seats * PooledKVBlockForward::physicalBytes(blocks, 0, device, placement);
        PhysicalMemoryPlanBuilder builder;
        builder.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
            PhysicalMemoryOwner::KVCache, bytes);
        authority = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(builder.build()), 0);
        pool = authority->createCPUPagePool(device, pool_geometry, placement);
        table = CPUFP32PagedKVTable::create(authority, device, table_geometry, placement);
        for (std::size_t slot = 0; slot < seats; ++slot)
        {
            auto forward = std::make_unique<PooledKVBlockForward>(*pool, *table, device, placement,
                blocks, static_cast<int>(slot), heads, dimension);
            forward->open(100 + slot);
            forwards.push_back(std::move(forward));
        }
    }

    /** @brief Pass an exact projection slice through the original graph append stage. */
    bool append(PooledKVBlockForward &forward, int layer, int rows,
                std::span<const float> keys, std::span<const float> values)
    {
        auto K = factory.createFP32({static_cast<std::size_t>(rows), width}, device);
        auto V = factory.createFP32({static_cast<std::size_t>(rows), width}, device);
        std::memcpy(K->mutable_data(), keys.data(), keys.size_bytes());
        std::memcpy(V->mutable_data(), values.data(), values.size_bytes());
        PooledKVAppendStage::Params params;
        params.device_id = device;
        params.K = K.get();
        params.V = V.get();
        params.forward = &forward;
        params.layer_idx = layer;
        params.live_rows = rows;
        return PooledKVAppendStage(params).execute(&context);
    }

    /** @brief Bind ordered live forwards to a real CPU attention stage. */
    AttentionComputeStage::Params attention(ITensor &q, ITensor &out,
        int live, int kv, int layer, std::vector<PooledKVBlockForward *> members) const
    {
        AttentionComputeStage::Params params;
        params.device_id = device;
        params.Q = &q;
        params.output = &out;
        params.batch_size = static_cast<int>(members.size());
        params.seq_len = live;
        params.kv_len = kv;
        params.n_heads = heads;
        params.n_kv_heads = heads;
        params.head_dim = dimension;
        params.causal = true;
        params.window_size = -1;
        params.mpi_ctx = &mpi;
        params.pooled_forwards = std::move(members);
        params.pooled_layer = layer;
        return params;
    }
};

/** @brief Run one packed request through append, attention and atomic layer consumption. */
void checkPackedSequence(PackedAttentionFixture &fx, std::span<const int> extents)
{
    auto &forward = *fx.forwards.front();
    const int tokens = std::accumulate(extents.begin(), extents.end(), 0);
    const auto count = tokens * fx.width;
    const auto slices = fx.pool->geometry().page.sections.size();
    std::vector<std::vector<float>> keys(slices, std::vector<float>(count)), values = keys, queries = keys;
    std::mt19937 random(101);
    std::uniform_real_distribution<float> sample(-0.5f, 0.5f);
    for (auto *data : {&keys, &values, &queries})
        for (auto &slice : *data)
            for (auto &coordinate : slice)
                coordinate = sample(random);
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> control;
    int at = 0;
    for (const int rows : extents)
    {
        SCOPED_TRACE(at);
        const auto old_ref = forward.publication().ref;
        ASSERT_TRUE(forward.prepare(rows));
        const auto start = at * fx.width;
        const auto width = rows * fx.width;
        auto Q = fx.factory.createFP32({static_cast<std::size_t>(rows), fx.width}, fx.device);
        auto out = fx.factory.createFP32({static_cast<std::size_t>(rows), fx.width}, fx.device);
        for (std::size_t layer = 0; layer < slices; ++layer)
        {
            ASSERT_TRUE(fx.append(forward, static_cast<int>(layer), rows,
                std::span(keys[layer]).subspan(start, width), std::span(values[layer]).subspan(start, width)));
            std::memcpy(Q->mutable_data(), queries[layer].data() + start, width * sizeof(float));
            auto params = fx.attention(*Q, *out, rows, at + rows, static_cast<int>(layer), {&forward});
            ASSERT_TRUE(AttentionComputeStage(params).execute(&fx.context));
            EXPECT_EQ(forward.publication().ref, old_ref);
            EXPECT_EQ(forward.position(), at);
            std::vector<float> expected(fx.width);
            for (int row = 0; row < rows; ++row)
            {
                const int pos = at + row;
                ASSERT_TRUE(control.compute_decode(queries[layer].data() + pos * fx.width,
                    keys[layer].data(), values[layer].data(), expected.data(), 1, pos + 1,
                    fx.heads, fx.heads, fx.dimension, true, pos));
                const auto *actual = out->fp32_data() + row * fx.width;
                if (rows == 1)
                    EXPECT_EQ(std::memcmp(actual, expected.data(), fx.width * sizeof(float)), 0);
                else
                    for (std::size_t element = 0; element < fx.width; ++element)
                        EXPECT_NEAR(actual[element], expected[element], 1e-6f);
            }
        }
        ASSERT_TRUE(forward.ready());
        forward.commit();
        at += rows;
        const auto &publication = forward.publication();
        ASSERT_TRUE(publication.live());
        EXPECT_EQ(forward.position(), at);
        for (std::size_t layer = 0; layer < slices; ++layer)
        {
            const auto view = publication.snapshot.view({layer});
            ASSERT_EQ(view.rows(), at);
            for (int row = 0; row < at; ++row)
            {
                EXPECT_EQ(std::memcmp(view.key(row, 0), keys[layer].data() + row * fx.width,
                    fx.width * sizeof(float)), 0);
                EXPECT_EQ(std::memcmp(view.value(row, 0), values[layer].data() + row * fx.width,
                    fx.width * sizeof(float)), 0);
            }
        }
    }
}
} // namespace

/** @test Multi-row prefill then page-edge decode through the original append and attention stages. */
TEST(PooledStageConsumption, PooledAppendAndAttentionMatchContiguousControl)
{
    PackedAttentionFixture fx(4);
    const std::array extents{3, 1, 1, 3, 1};
    checkPackedSequence(fx, extents);
}

/** @test A geometrically large page admits an exact prefill append without copying unused rows. */
TEST(PooledStageConsumption, PlanShapedPrefillAppendCommits)
{
    PackedAttentionFixture fx(64);
    const std::array extents{9, 7, 1};
    checkPackedSequence(fx, extents);
}

/** @test Conflicting pooled mode inputs cannot consume or replace a staged layer. */
TEST(PooledStageConsumption, PooledModeRejectsRotationAndDeviceRows)
{
    PackedAttentionFixture fx(4);
    auto &forward = *fx.forwards.front();
    auto Q = fx.factory.createFP32({1, fx.width}, fx.device);
    auto out = fx.factory.createFP32({1, fx.width}, fx.device);
    std::vector<float> data(fx.width, 0.5f);
    std::memcpy(Q->mutable_data(), data.data(), fx.width * sizeof(float));
    ASSERT_TRUE(forward.prepare(1));
    ASSERT_TRUE(fx.append(forward, 0, 1, data, data));
    const auto valid = fx.attention(*Q, *out, 1, 1, 0, {&forward});
    auto rotation_params = valid;
    ActivationRotation rotation(static_cast<int>(fx.width), 8);
    rotation_params.kv_rotation = &rotation;
    EXPECT_FALSE(AttentionComputeStage(rotation_params).execute(&fx.context));
    auto transform_params = valid;
    int32_t row = 0;
    transform_params.active_query_rows_device = &row;
    EXPECT_FALSE(AttentionComputeStage(transform_params).execute(&fx.context));
    EXPECT_EQ(std::memcmp(Q->fp32_data(), data.data(), fx.width * sizeof(float)), 0);
    EXPECT_FALSE(forward.publication().live());
    ASSERT_TRUE(AttentionComputeStage(valid).execute(&fx.context));
    forward.cancel();
}

/** @test Reject duplicate group operands without consuming either seat; correct order still works. */
TEST(PooledStageConsumption, GroupedOperandsMustBeDistinct)
{
    PackedAttentionFixture fx(4, 2, 8, 1, 3);
    auto Q = fx.factory.createFP32({3, fx.width}, fx.device);
    auto out = fx.factory.createFP32({3, fx.width}, fx.device);
    std::vector<float> keys(fx.width, 0.25f), values(fx.width);
    std::vector<float> queries(3 * fx.width, 0.125f);
    std::memcpy(Q->mutable_data(), queries.data(), queries.size() * sizeof(float));
    for (std::size_t i = 0; i < fx.forwards.size(); ++i)
    {
        auto &forward = *fx.forwards[i];
        ASSERT_TRUE(forward.prepare(1));
        std::fill(values.begin(), values.end(), static_cast<float>(i + 1));
        ASSERT_TRUE(fx.append(forward, 0, 1, keys, values));
    }
    auto *a = fx.forwards[0].get(), *b = fx.forwards[1].get(), *c = fx.forwards[2].get();
    auto bad = fx.attention(*Q, *out, 1, 1, 0, {a, b, a});
    const auto refused = [&]() {
        try { return !AttentionComputeStage(bad).execute(&fx.context); }
        catch (const std::logic_error &) { return true; }
    };
    EXPECT_TRUE(refused());
    EXPECT_FALSE(a->ready());
    EXPECT_FALSE(b->ready());
    auto good = fx.attention(*Q, *out, 1, 1, 0, {c, a, b});
    ASSERT_TRUE(AttentionComputeStage(good).execute(&fx.context));
    const std::array expected{3.0f, 1.0f, 2.0f};
    for (std::size_t row = 0; row < expected.size(); ++row)
        for (std::size_t element = 0; element < fx.width; ++element)
            EXPECT_FLOAT_EQ(out->fp32_data()[row * fx.width + element], expected[row]);
    for (const auto &forward : fx.forwards)
    {
        ASSERT_TRUE(forward->ready());
        forward->commit();
        EXPECT_EQ(forward->position(), 1);
    }
}

/** @test Neither physical pressure nor an incomplete layer set can advance the root. */
TEST(PooledStepGuard, BlockPressureAndIncompleteLayerSetDoNotPublish)
{
    PackedAttentionFixture fx(4, 2, 8, 3, 1, 2, 2);
    auto &forward = *fx.forwards.front();
    auto pin = fx.pool->tryAdmit(2);
    ASSERT_TRUE(pin);
    EXPECT_FALSE(forward.prepare(5));
    EXPECT_FALSE(forward.publication().live());
    EXPECT_EQ(forward.position(), 0);
    pin.reset();
    ASSERT_TRUE(forward.prepare(5));
    std::vector<float> keys(5 * fx.width, 0.03125f), values(keys.size(), 0.125f);
    ASSERT_TRUE(fx.append(forward, 0, 5, keys, values));
    ASSERT_TRUE(forward.consumeLayer({0}, [](const auto &) { return true; }));
    EXPECT_FALSE(forward.ready());
    EXPECT_THROW(forward.commit(), std::logic_error);
    EXPECT_FALSE(forward.publication().live());
    forward.cancel();
    ASSERT_TRUE(forward.prepare(5));
    for (int layer = 0; layer < 3; ++layer)
    {
        ASSERT_TRUE(fx.append(forward, layer, 5, keys, values));
        ASSERT_TRUE(forward.consumeLayer({static_cast<std::size_t>(layer)}, [](const auto &) { return true; }));
    }
    forward.commit();
    EXPECT_EQ(forward.position(), 5);
}

/** @test Never substitute an oversized projection or a page-local physical layout for live extents. */
TEST(PooledMatrix, OddCountsPageEdgesAndLongDecodePreserveBytes)
{
    for (const int block : {1, 3, 8})
    {
        SCOPED_TRACE(block);
        PackedAttentionFixture fx(block, 3, 16, 3, 1, /*frames=*/32, /*blocks=*/24);
        const std::array extents{3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
        checkPackedSequence(fx, extents);
    }
}

/** @test A pinned old root retains its bytes when a newer block uses a lower physical index. */
TEST(PooledMatrix, PermutedPhysicalFramesKeepLogicalPageOrder)
{
    PackedAttentionFixture fx(4);
    auto &forward = *fx.forwards.front();
    auto blocker = fx.pool->tryAdmit(1);
    ASSERT_TRUE(blocker);
    const auto low_frame = blocker->assignFrame();
    const auto append_block = [&](float marker) {
        ASSERT_TRUE(forward.prepare(4));
        for (std::size_t layer = 0; layer < fx.pool->geometry().page.sections.size(); ++layer)
        {
            std::vector<float> keys(4 * fx.width, marker + layer), values(keys.size(), -marker);
            ASSERT_TRUE(fx.append(forward, static_cast<int>(layer), 4, keys, values));
            ASSERT_TRUE(forward.consumeLayer({layer}, [](const auto &) { return true; }));
        }
        forward.commit();
    };
    ASSERT_NO_FATAL_FAILURE(append_block(10.0f));
    const auto old_frame = forward.publication().snapshot.pageAt(0)->frameIdentity();
    auto pinned = forward.publication().snapshot.tryBorrow();
    ASSERT_TRUE(pinned);
    blocker.reset();
    ASSERT_NO_FATAL_FAILURE(append_block(20.0f));
    const auto &current = forward.publication().snapshot;
    ASSERT_EQ(current.pageCount(), 2u);
    EXPECT_GT(old_frame.index, low_frame.index);
    EXPECT_EQ(current.pageAt(0)->frameIdentity(), old_frame);
    EXPECT_EQ(current.pageAt(1)->frameIdentity().index, low_frame.index);
    for (std::size_t layer = 0; layer < fx.pool->geometry().page.sections.size(); ++layer)
    {
        const auto previous = pinned->view({layer});
        const auto now = current.view({layer});
        EXPECT_EQ(previous.rows(), 4);
        EXPECT_EQ(now.rows(), 8);
        EXPECT_EQ(previous.key(3, 0)[0], 10.0f + layer);
        EXPECT_EQ(now.key(3, 0)[0], 10.0f + layer);
        EXPECT_EQ(now.key(4, 0)[0], 20.0f + layer);
    }
}

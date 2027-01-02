/**
 * @file Test__CUDAEmbeddingGroupedVerifier.cpp
 * @brief CUDA production-path embedding batch-invariance and residency proof.
 *
 * Every supported quantized embedding table is prepared through the same
 * model-owned PreparedEmbeddingWeights API used by graph construction. Token
 * IDs are uploaded once by the fixture and then supplied to the kernel as a
 * device pointer. For every certified runtime M, one grouped lookup is compared
 * byte-for-byte against M production M=1 lookups on the same explicit stream.
 *
 * The route counter is part of the assertion: equality alone is insufficient
 * if a test accidentally exercises host token upload or non-prepared weights.
 */

#include <gtest/gtest.h>

#include "backends/BackendManager.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "kernels/KernelFactory.h"
#include "transfer/TransferEngine.h"
#include "kernels/common/NativeEmbeddingLayout.h"
#include "kernels/cuda/ops/CUDAEmbeddingKernelT.h"
#include "kernels/cuda/ops/CUDADSparkDraftInput.h"
#include "tensors/Tensors.h"
#include "tensors/TensorSlice.h"
#include "utils/DebugEnv.h"
#include "utils/PerfStatsCollector.h"
#include "../../../utils/EmbeddingVerifierFormats.h"
#include "../../../utils/Q8KEmbeddingSourceScaleFixture.h"
#include "../../../utils/VerifierRowTestInventory.h"

#ifdef HAVE_CUDA
#include <cuda_runtime.h>
#endif

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using namespace llaminar2;
using namespace llaminar2::test;
using namespace llaminar::v2::kernels;

#ifdef HAVE_CUDA
namespace
{
    /** @brief Explicit non-default stream with deterministic lifetime. */
    class ScopedCudaStream
    {
    public:
        bool create()
        {
            return cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) == cudaSuccess;
        }

        ~ScopedCudaStream()
        {
            if (stream_)
                (void)cudaStreamDestroy(stream_);
        }

        cudaStream_t get() const { return stream_; }

    private:
        cudaStream_t stream_ = nullptr;
    };

    /** @brief Small RAII wrapper for test-owned CUDA buffers. */
    class CudaAllocation
    {
    public:
        bool allocate(size_t bytes)
        {
            return cudaMalloc(&pointer_, bytes) == cudaSuccess;
        }

        ~CudaAllocation()
        {
            if (pointer_)
                (void)cudaFree(pointer_);
        }

        void *get() const { return pointer_; }

    private:
        void *pointer_ = nullptr;
    };

    /** @brief Enable and isolate structured route counters for one test. */
    class ScopedPerfStats
    {
    public:
        ScopedPerfStats()
        {
            const char *old = std::getenv("LLAMINAR_PERF_STATS_SUMMARY");
            if (old)
            {
                had_old_value_ = true;
                old_value_ = old;
            }
            setenv("LLAMINAR_PERF_STATS_SUMMARY", "1", 1);
            mutableDebugEnv().reload();
            PerfStatsCollector::reset();
        }

        ~ScopedPerfStats()
        {
            if (had_old_value_)
                setenv("LLAMINAR_PERF_STATS_SUMMARY", old_value_.c_str(), 1);
            else
                unsetenv("LLAMINAR_PERF_STATS_SUMMARY");
            mutableDebugEnv().reload();
            PerfStatsCollector::reset();
        }

    private:
        bool had_old_value_ = false;
        std::string old_value_;
    };

    /** @brief Emit a precise diagnostic for the first FP32 byte mismatch. */
    void expectByteExact(
        const std::vector<float> &grouped,
        const std::vector<float> &serial,
        const std::string &context)
    {
        ASSERT_EQ(grouped.size(), serial.size()) << context;
        if (std::memcmp(grouped.data(), serial.data(), grouped.size() * sizeof(float)) == 0)
            return;

        for (size_t index = 0; index < grouped.size(); ++index)
        {
            if (std::memcmp(&grouped[index], &serial[index], sizeof(float)) != 0)
            {
                uint32_t grouped_bits = 0;
                uint32_t serial_bits = 0;
                std::memcpy(&grouped_bits, &grouped[index], sizeof(grouped_bits));
                std::memcpy(&serial_bits, &serial[index], sizeof(serial_bits));
                ADD_FAILURE() << context << " first mismatch at element " << index
                              << " grouped=" << grouped[index]
                              << " serial=" << serial[index]
                              << " grouped_bits=0x" << std::hex << grouped_bits
                              << " serial_bits=0x" << serial_bits << std::dec;
                return;
            }
        }
    }

    /** @brief Require the prepared, device-token grouped CUDA route. */
    void expectGroupedCounter(
        const char *weight_format,
        int verifier_rows,
        int d_model,
        const char *weight_route)
    {
        bool found = false;
        for (const auto &record : PerfStatsCollector::snapshot(
                 {"kernel.cuda_embedding_grouped_verifier_rows_calls"}))
        {
            auto tagEquals = [&](const char *name, const std::string &expected)
            {
                const auto it = record.tags.find(name);
                return it != record.tags.end() && it->second == expected;
            };
            found = found ||
                    (tagEquals("weight_format", weight_format) &&
                     tagEquals("verifier_rows", std::to_string(verifier_rows)) &&
                     tagEquals("d_model", std::to_string(d_model)) &&
                     tagEquals("weight_route", weight_route) &&
                     tagEquals("token_source", "device") &&
                     tagEquals("invocation_policy", "single_grouped_launch") &&
                     record.value == 1.0);
        }
        EXPECT_TRUE(found)
            << "CUDA embedding did not publish the required grouped route for "
            << weight_format << " M=" << verifier_rows << "\n"
            << PerfStatsCollector::summaryString(
                   {"kernel.cuda_embedding_grouped_verifier_rows_calls"}, 20);
    }

    /**
     * @brief Exercise one table format through grouped and serial production calls.
     */
    enum class SourceView { Direct, NestedVocabularyShard };

    /** @brief Release only this test's retained native graph after its stream joins. */
    struct CapturedEmbeddingGraph
    {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t executable = nullptr;
        ~CapturedEmbeddingGraph()
        {
            if (executable) (void)cudaGraphExecDestroy(executable);
            if (graph) (void)cudaGraphDestroy(graph);
        }
    };

    /** @brief Compare a direct or wrapped source on its real captured device path. */
    void runFormat(
        const EmbeddingVerifierFormatCase &format,
        uint32_t seed,
        cudaStream_t stream,
        SourceView source_view = SourceView::Direct,
        int only_rows = 0)
    {
        constexpr int vocab_size = 67;
        constexpr int d_model = 256;
        constexpr int max_rows = kGroupedVerifierRuntimeRows.back();
        const DeviceId device = DeviceId::cuda(0);
        std::array<int, max_rows> tokens{};
        for (int row = 0; row < max_rows; ++row)
            tokens[static_cast<size_t>(row)] = (3 + row * 17) % vocab_size;
        tokens[1] = vocab_size - 1;

        auto embedding_table = format.create({vocab_size, d_model}, seed);
        ASSERT_NE(embedding_table, nullptr);
        ASSERT_STREQ(tensorTypeName(embedding_table->native_type()), format.label);

        // The independent oracle is the original Tensor's source dequantizer,
        // never a copied GPU decoder or the former secondary Q8 representation.
        std::vector<float> source_reference(vocab_size * d_model);
        embedding_table->to_fp32(source_reference.data());
        const int vocab_offset = source_view == SourceView::NestedVocabularyShard ? 17 : 0;
        if (source_view == SourceView::NestedVocabularyShard)
        {
            // The backing table is already a vocabulary shard. Nested wrappers
            // preserve its bytes and cannot create an INT8 unpack capability.
            SliceMetadata metadata;
            metadata.mode = SliceMode::ROW_PARALLEL;
            metadata.original_rows = vocab_size + vocab_offset;
            metadata.original_cols = d_model;
            metadata.slice_start = vocab_offset;
            metadata.slice_end = vocab_offset + vocab_size;
            metadata.inner_is_presliced = true;
            embedding_table = std::make_unique<TensorSlice>(std::move(embedding_table), metadata);
            embedding_table = std::make_unique<TensorSlice>(std::move(embedding_table), metadata);
            for (auto &token : tokens) token += vocab_offset;
            // Valid tokens owned by neighboring vocabulary shards must publish
            // zero here, while the final local source row remains observable.
            tokens[0] = vocab_offset - 1;
            tokens[1] = vocab_offset + vocab_size;
            tokens[2] = vocab_offset + vocab_size - 1;
        }
        ASSERT_EQ(NativeEmbeddingLayout::supports(embedding_table->native_type()),
                  format.prepared_native_quantized);

        std::shared_ptr<PreparedEmbeddingHandle> prepared;
        if (format.prepared_native_quantized)
        {
            const auto source_layout = NativeEmbeddingLayout::forSource(
                embedding_table->native_type(), vocab_size, d_model);
            auto upload_staging = TransferEngine::instance().allocatePinnedHostBuffer(
                source_layout.byte_size, device);
            prepared = KernelFactory::prepareEmbeddingHandleLocal(
                embedding_table.get(), d_model, device, upload_staging.get(),
                vocab_offset, vocab_size + vocab_offset);
            ASSERT_NE(prepared, nullptr) << format.label;
            ASSERT_NE(prepared->weights, nullptr) << format.label;
            ASSERT_NE(prepared->weights->device_data, nullptr) << format.label;
            ASSERT_EQ(prepared->weights->layout,
                NativeEmbeddingLayout::forSource(embedding_table->native_type(), vocab_size, d_model));
        }
        else
        {
            ASSERT_TRUE(embedding_table->ensureOnDevice(device, stream));
        }

        CudaAllocation device_tokens;
        ASSERT_TRUE(device_tokens.allocate(tokens.size() * sizeof(int)));
        ASSERT_EQ(
            cudaMemcpyAsync(
                device_tokens.get(),
                tokens.data(),
                tokens.size() * sizeof(int),
                cudaMemcpyHostToDevice,
                stream),
            cudaSuccess);

        CUDAEmbeddingKernelT kernel(0);
        kernel.setGPUStream(stream);
        kernel.setVocabRange(vocab_offset, vocab_size);
        kernel.setAllowOutOfRangeTokenIds(source_view == SourceView::NestedVocabularyShard);
        if (prepared)
            kernel.setPreparedEmbeddingHandle(prepared.get());

        DeviceWorkspaceManager workspace(device, 4096);
        const auto requirements = kernel.getWorkspaceRequirements(max_rows, vocab_size, d_model);
        ASSERT_EQ(requirements.buffers.size(), 1u);
        ASSERT_EQ(requirements.buffers.front().name, EmbeddingWorkspaceBuffers::TOKEN_IDS);
        ASSERT_TRUE(workspace.allocate(requirements));
        kernel.bindWorkspace(&workspace);

        std::vector<int> row_counts(kGroupedVerifierRuntimeRows.begin(), kGroupedVerifierRuntimeRows.end());
        if (only_rows > 0) row_counts = {only_rows};
        for (int verifier_rows : row_counts)
        {
            SCOPED_TRACE(std::string(format.label) + " M=" + std::to_string(verifier_rows));
            FP32Tensor grouped_output(
                {static_cast<size_t>(verifier_rows), static_cast<size_t>(d_model)});
            FP32Tensor one_row_output({1u, static_cast<size_t>(d_model)});
            ASSERT_TRUE(grouped_output.allocateOnDevice(device, stream));
            ASSERT_TRUE(one_row_output.allocateOnDevice(device, stream));

            PerfStatsCollector::reset();
            kernel.setDynamicDeviceTokenIds(device_tokens.get(), verifier_rows);
            CapturedEmbeddingGraph captured;
            const bool capture = source_view == SourceView::NestedVocabularyShard;
            std::optional<GraphCaptureGuard> capture_guard;
            if (capture) capture_guard.emplace();
            if (capture)
                ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                          cudaSuccess);
            const bool applied = kernel.apply_tensor(
                embedding_table.get(), nullptr, verifier_rows, d_model, &grouped_output, nullptr, 0);
            // End recording before asserting so a rejected operation cannot
            // leave the stream recording during test-fixture destruction.
            if (capture)
                ASSERT_EQ(cudaStreamEndCapture(stream, &captured.graph), cudaSuccess);
            ASSERT_TRUE(applied);
            capture_guard.reset();
            if (capture)
            {
                ASSERT_EQ(cudaGraphInstantiate(&captured.executable, captured.graph,
                          nullptr, nullptr, 0), cudaSuccess);
                ASSERT_EQ(cudaGraphLaunch(captured.executable, stream), cudaSuccess);
            }

            std::vector<float> grouped(
                static_cast<size_t>(verifier_rows) * d_model);
            std::vector<float> serial(grouped.size());
            ASSERT_EQ(
                cudaMemcpyAsync(
                    grouped.data(),
                    grouped_output.gpu_data_ptr(),
                    grouped.size() * sizeof(float),
                    cudaMemcpyDeviceToHost,
                    stream),
                cudaSuccess);

            auto *token_base = static_cast<int *>(device_tokens.get());
            for (int row = 0; row < verifier_rows; ++row)
            {
                kernel.setDynamicDeviceTokenIds(token_base + row, 1);
                ASSERT_TRUE(kernel.apply_tensor(
                    embedding_table.get(), nullptr, 1, d_model, &one_row_output, nullptr, 0));
                ASSERT_EQ(
                    cudaMemcpyAsync(
                        serial.data() + static_cast<size_t>(row) * d_model,
                        one_row_output.gpu_data_ptr(),
                        static_cast<size_t>(d_model) * sizeof(float),
                        cudaMemcpyDeviceToHost,
                        stream),
                    cudaSuccess);
            }

            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            expectByteExact(grouped, serial, std::string(format.label) + " CUDA embedding");
            std::vector<float> expected(grouped.size(), 0.f);
            for (int row = 0; row < verifier_rows; ++row)
                if (tokens[row] >= vocab_offset && tokens[row] < vocab_offset + vocab_size)
                    std::memcpy(expected.data() + row * d_model,
                                source_reference.data() + (tokens[row] - vocab_offset) * d_model,
                                d_model * sizeof(float));
            // Q4_K/Q5_K source subtract versus add-of-negative can differ only
            // in signed zero. Retain exact nonzero bits and all floating bytes.
            const bool source_signed_zero = embedding_table->native_type() == TensorType::Q4_K ||
                                            embedding_table->native_type() == TensorType::Q5_K;
            for (size_t i = 0; i < grouped.size(); ++i)
            {
                if (source_signed_zero && grouped[i] == 0.f && expected[i] == 0.f) continue;
                ASSERT_EQ(std::memcmp(&grouped[i], &expected[i], sizeof(float)), 0)
                    << format.label << " original-source element=" << i
                    << " actual=" << grouped[i] << " expected=" << expected[i];
            }
            expectGroupedCounter(
                format.label,
                verifier_rows,
                d_model,
                format.gpu_weight_route);
        }
    }
} // namespace

class Test__CUDAEmbeddingGroupedVerifier : public ::testing::Test
{
protected:
    void SetUp() override
    {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0)
            GTEST_SKIP() << "No CUDA device available";
        ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
        ASSERT_NE(getCUDABackend(), nullptr);
    }
};

/** @brief Sweep every embedding codebook through real prepared/device-owned execution. */
TEST_F(Test__CUDAEmbeddingGroupedVerifier,
       AllWeightFormatsDeviceTokensRuntimeMMatchSerialDecodeBytes)
{
    ScopedCudaStream stream;
    ASSERT_TRUE(stream.create());
    ScopedPerfStats perfstats;

    uint32_t seed = 8100;
    for (const auto &format : embeddingVerifierFormats())
    {
        SCOPED_TRACE(format.label);
        runFormat(format, seed++, stream.get());
    }
}

/**
 * @brief Each original source format publishes the exact draft input with one captured CUDA compute node.
 * @details The retained graph must reread the actual predecessor/history on a
 * large-to-small-to-large frontier sequence. Compare the gather byte-for-byte
 * with the same prepared table's original production embedding and verify the
 * HC repeats, arena guards and integer token/position publications separately.
 */
TEST_F(Test__CUDAEmbeddingGroupedVerifier, DraftInputSourceContract)
{
    using namespace deepseek4;
    ScopedCudaStream stream;
    ASSERT_TRUE(stream.create());
    const DeviceId device = DeviceId::cuda(0);
    constexpr int vocab = 17, hidden = 256, rows = 5, hc = 4, limit = 128, noise = 13;
    uint32_t seed = 11520;
    for (const auto &format : embeddingVerifierFormats())
    {
        SCOPED_TRACE(format.label);
        auto table = format.create({vocab, hidden}, seed++);
        ASSERT_NE(table, nullptr);
        std::shared_ptr<PreparedEmbeddingHandle> prepared;
        if (format.prepared_native_quantized)
        {
            const auto layout = NativeEmbeddingLayout::forSource(table->native_type(), vocab, hidden);
            auto staging = TransferEngine::instance().allocatePinnedHostBuffer(layout.byte_size, device);
            prepared = KernelFactory::prepareEmbeddingHandleLocal(table.get(), hidden, device, staging.get(), 0, vocab);
            ASSERT_NE(prepared, nullptr);
            ASSERT_NE(prepared->weights, nullptr);
        }
        else
            ASSERT_TRUE(table->ensureOnDevice(device, stream.get()));

        CudaAllocation words, gathered, expanded;
        ASSERT_TRUE(words.allocate((2 + 2 * rows) * sizeof(int)));
        ASSERT_TRUE(gathered.allocate((rows * hidden + 1) * sizeof(float)));
        ASSERT_TRUE(expanded.allocate((rows * hc * hidden + 1) * sizeof(float)));
        auto *const control = static_cast<int *>(words.get());
        auto *const embedding = static_cast<float *>(gathered.get());
        auto *const trunk = static_cast<float *>(expanded.get());
        const auto *const weights = prepared ? prepared->weights.get() : nullptr;
        CUDADSparkDraftInput binding{
            .inputs = {.blockRows = rows, .contextLimit = limit, .vocab = vocab, .noiseToken = noise,
                       .committedFrontier = control, .anchor = control + 1, .positions = control + 2,
                       .tokens = control + 2 + rows},
            .hidden = hidden, .hc = hc, .embeddingSource = weights ? weights->device_data : table->gpu_data_ptr(),
            .sourceType = table->native_type(), .packedLayout = weights ? weights->layout : NativeEmbeddingLayout{},
            .tables = weights ? weights->iq_tables : NativeEmbeddingIQTables{}, .embedding = embedding, .trunk = trunk};
        EXPECT_THROW(runCUDADSparkDraftInput(binding, nullptr), std::invalid_argument);
        auto conflicting = binding;
        conflicting.inputs.tokens = conflicting.inputs.positions;
        EXPECT_THROW(runCUDADSparkDraftInput(conflicting, stream.get()), std::invalid_argument);

        CUDAEmbeddingKernelT original(0);
        original.setGPUStream(stream.get());
        original.setVocabRange(0, vocab);
        original.setPreparedEmbeddingHandle(prepared.get());
        DeviceWorkspaceManager workspace(device, 4096);
        ASSERT_TRUE(workspace.allocate(original.getWorkspaceRequirements(rows, vocab, hidden)));
        original.bindWorkspace(&workspace);
        original.setDynamicDeviceTokenIds(binding.inputs.tokens, rows);
        FP32Tensor originalOutput({rows, hidden}, device);
        TransferEngine::allocateDeviceStorage(&originalOutput, device);

        CapturedEmbeddingGraph capture;
        ASSERT_EQ(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal), cudaSuccess);
        runCUDADSparkDraftInput(binding, stream.get());
        ASSERT_EQ(cudaStreamEndCapture(stream.get(), &capture.graph), cudaSuccess);
        std::size_t nodes = 0;
        ASSERT_EQ(cudaGraphGetNodes(capture.graph, nullptr, &nodes), cudaSuccess);
        ASSERT_EQ(nodes, 1u);
        cudaGraphNode_t node{};
        ASSERT_EQ(cudaGraphGetNodes(capture.graph, &node, &nodes), cudaSuccess);
        cudaKernelNodeParams launch{};
        ASSERT_EQ(cudaGraphKernelNodeGetParams(node, &launch), cudaSuccess);
        EXPECT_EQ(launch.gridDim.x, static_cast<unsigned>(rows));
        EXPECT_EQ(launch.blockDim.x, static_cast<unsigned>(hidden));
        ASSERT_EQ(cudaGraphInstantiate(&capture.executable, capture.graph, nullptr, nullptr, 0), cudaSuccess);

        for (const std::array<int, 2> seedState : {std::array{limit - rows, 16}, std::array{3, 5}, std::array{limit - rows, 16}})
        {
            std::array<int, 2 + 2 * rows> seenWords{};
            std::vector<float> gatheredValues(rows * hidden + 1), expandedValues(rows * hc * hidden + 1);
            std::vector<float> ordinary(rows * hidden);
            const float guard = -321.0f;
            ASSERT_EQ(cudaMemcpyAsync(control, seedState.data(), sizeof(seedState), cudaMemcpyHostToDevice, stream.get()), cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(embedding + ordinary.size(), &guard, sizeof(guard), cudaMemcpyHostToDevice, stream.get()), cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(trunk + ordinary.size() * hc, &guard, sizeof(guard), cudaMemcpyHostToDevice, stream.get()), cudaSuccess);
            ASSERT_EQ(cudaGraphLaunch(capture.executable, stream.get()), cudaSuccess);
            ASSERT_TRUE(original.apply_tensor(table.get(), nullptr, rows, hidden, &originalOutput, nullptr, 0));
            ASSERT_EQ(cudaMemcpyAsync(seenWords.data(), control, sizeof(seenWords), cudaMemcpyDeviceToHost, stream.get()), cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(gatheredValues.data(), embedding, gatheredValues.size() * sizeof(float), cudaMemcpyDeviceToHost, stream.get()), cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(expandedValues.data(), trunk, expandedValues.size() * sizeof(float), cudaMemcpyDeviceToHost, stream.get()), cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(ordinary.data(), originalOutput.gpu_data_ptr(), ordinary.size() * sizeof(float), cudaMemcpyDeviceToHost, stream.get()), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

            EXPECT_EQ(seenWords[0], seedState[0]);
            EXPECT_EQ(seenWords[1], seedState[1]);
            for (int row = 0; row < rows; ++row)
            {
                EXPECT_EQ(seenWords[2 + row], seedState[0] + row);
                EXPECT_EQ(seenWords[2 + rows + row], row == 0 ? seedState[1] : noise);
                for (int repeat = 0; repeat < hc; ++repeat)
                    EXPECT_EQ(std::memcmp(&expandedValues[(row * hc + repeat) * hidden], &ordinary[row * hidden],
                                         hidden * sizeof(float)), 0);
            }
            EXPECT_EQ(gatheredValues.back(), guard);
            EXPECT_EQ(expandedValues.back(), guard);
            gatheredValues.pop_back();
            expectByteExact(gatheredValues, ordinary, "draft input gather");
        }
    }
}

/** @brief Every format preserves its representation through captured TP wrappers. */
TEST_F(Test__CUDAEmbeddingGroupedVerifier, NestedVocabularySlicesPreserveCapturedRepresentation)
{
    ScopedCudaStream stream;
    ASSERT_TRUE(stream.create());
    ScopedPerfStats perfstats;
    uint32_t seed = 9200;
    for (const auto &format : embeddingVerifierFormats())
    {
        SCOPED_TRACE(format.label);
        runFormat(format, seed++, stream.get(), SourceView::NestedVocabularyShard);
    }
}

/**
 * @brief Reproduce secondary embedding-scale rounding against original source values.
 * @details All quantized codebooks use captured M8 lookup through nested native
 * source slices. The oracle is each untouched Tensor's independent dequantizer;
 * opposite vocabulary-shard tokens must zero and the last local row must survive.
 */
TEST_F(Test__CUDAEmbeddingGroupedVerifier, SourceQuantizationMetadataIsNotRoundedAgain)
{
    ScopedCudaStream stream;
    ASSERT_TRUE(stream.create());
    ScopedPerfStats perfstats;
    uint32_t seed = 193700;
    for (const auto &format : embeddingVerifierFormats())
        if (format.prepared_native_quantized)
            runFormat(format, seed++, stream.get(), SourceView::NestedVocabularyShard, 8);
    // The M16 nested-shard token window reads every signed scale edge; the
    // helper compares all values with original Tensor::to_fp32, then checks
    // captured grouped bytes against serial M1 on the same explicit stream.
    runFormat(q8KEmbeddingSourceScaleEdges(), 0, stream.get(),
              SourceView::NestedVocabularyShard, 16);
}

/** @brief Prove the removed lazy workspace-repack route cannot execute. */
TEST_F(Test__CUDAEmbeddingGroupedVerifier,
       QuantizedExecutionRequiresMatchingPreparedDeviceWeights)
{
    constexpr int vocab_size = 17;
    constexpr int d_model = 256;
    const DeviceId device = DeviceId::cuda(0);
    auto embedding_table = TestTensorFactory::createQ4_0Random({vocab_size, d_model}, 99);

    ScopedCudaStream stream;
    ASSERT_TRUE(stream.create());
    CUDAEmbeddingKernelT kernel(0);
    kernel.setGPUStream(stream.get());
    DeviceWorkspaceManager workspace(device, 4096);
    const auto requirements = kernel.getWorkspaceRequirements(1, vocab_size, d_model);
    ASSERT_EQ(requirements.buffers.size(), 1u);
    ASSERT_TRUE(workspace.allocate(requirements));
    kernel.bindWorkspace(&workspace);

    const int token = 3;
    CudaAllocation device_token;
    ASSERT_TRUE(device_token.allocate(sizeof(token)));
    ASSERT_EQ(cudaMemcpyAsync(device_token.get(), &token, sizeof(token), cudaMemcpyHostToDevice,
                              stream.get()),
              cudaSuccess);
    kernel.setDynamicDeviceTokenIds(device_token.get(), 1);

    FP32Tensor output({1u, static_cast<size_t>(d_model)});
    ASSERT_TRUE(output.allocateOnDevice(device, stream.get()));
    EXPECT_FALSE(kernel.apply_tensor(
        embedding_table.get(), nullptr, 1, d_model, &output, nullptr, 0));
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
}

/**
 * @brief Counted CUDA embedding replay covers every format, sizes its grid to
 *        `d_model` (zero idle blocks), matches source dequantization bitwise on
 *        `[0, live)`, and leaves tail output rows `[live, capacity)` untouched
 *        even when tail token IDs contain poisoned out-of-range values.
 */
TEST_F(Test__CUDAEmbeddingGroupedVerifier, CountedLivePrefixPreservesTailAndMatchesFixedBitwise)
{
    ScopedCudaStream stream;
    ASSERT_TRUE(stream.create());
    const DeviceId device = DeviceId::cuda(0);
    constexpr int vocab_size = 67;
    constexpr int d_model = 512;
    constexpr int capacity = 32;
    constexpr float kTailSentinel = -777.25f;

    CudaAllocation device_tokens, device_live;
    ASSERT_TRUE(device_tokens.allocate(capacity * sizeof(int)));
    ASSERT_TRUE(device_live.allocate(sizeof(int32_t)));

    uint32_t seed = 31415u;
    for (const auto &format : embeddingVerifierFormats())
    {
        SCOPED_TRACE(format.label);
        auto embedding_table = format.create({vocab_size, d_model}, seed++);
        ASSERT_NE(embedding_table, nullptr);
        std::vector<float> source_reference(static_cast<size_t>(vocab_size) * d_model);
        embedding_table->to_fp32(source_reference.data());

        std::shared_ptr<PreparedEmbeddingHandle> prepared;
        if (format.prepared_native_quantized)
        {
            const auto source_layout = NativeEmbeddingLayout::forSource(
                embedding_table->native_type(), vocab_size, d_model);
            auto upload_staging = TransferEngine::instance().allocatePinnedHostBuffer(
                source_layout.byte_size, device);
            prepared = KernelFactory::prepareEmbeddingHandleLocal(
                embedding_table.get(), d_model, device, upload_staging.get(), 0, vocab_size);
            ASSERT_NE(prepared, nullptr);
        }
        else
        {
            ASSERT_TRUE(embedding_table->ensureOnDevice(device, stream.get()));
        }

        CUDAEmbeddingKernelT kernel(0);
        kernel.setGPUStream(stream.get());
        kernel.setVocabRange(0, vocab_size);
        if (prepared)
            kernel.setPreparedEmbeddingHandle(prepared.get());

        DeviceWorkspaceManager workspace(device, 4096);
        ASSERT_TRUE(workspace.allocate(kernel.getWorkspaceRequirements(capacity, vocab_size, d_model)));
        kernel.bindWorkspace(&workspace);

        FP32Tensor output({static_cast<size_t>(capacity), static_cast<size_t>(d_model)});
        ASSERT_TRUE(output.allocateOnDevice(device, stream.get()));

        kernel.setDynamicDeviceTokenIds(device_tokens.get(), capacity);
        kernel.setDynamicLiveRowsDevice(static_cast<const int32_t *>(device_live.get()));

        CapturedEmbeddingGraph captured;
        {
            GraphCaptureGuard capture_guard;
            ASSERT_EQ(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal), cudaSuccess);
            const bool ok = kernel.apply_tensor(
                embedding_table.get(), nullptr, capacity, d_model, &output, nullptr, 0);
            ASSERT_EQ(cudaStreamEndCapture(stream.get(), &captured.graph), cudaSuccess);
            ASSERT_TRUE(ok);
        }

        // Prove striped column-wide launch sizing: 1 node, gridDim.x == ceil(d_model / 256), bounded row stripes (never capacity-scaled).
        std::size_t nodes = 0;
        ASSERT_EQ(cudaGraphGetNodes(captured.graph, nullptr, &nodes), cudaSuccess);
        ASSERT_EQ(nodes, 1u);
        cudaGraphNode_t node{};
        ASSERT_EQ(cudaGraphGetNodes(captured.graph, &node, &nodes), cudaSuccess);
        cudaKernelNodeParams launch{};
        ASSERT_EQ(cudaGraphKernelNodeGetParams(node, &launch), cudaSuccess);
        EXPECT_EQ(launch.gridDim.x, static_cast<unsigned>((d_model + 255) / 256));
        EXPECT_EQ(launch.gridDim.y, 8u);
        EXPECT_EQ(launch.gridDim.z, 1u);
        EXPECT_EQ(launch.blockDim.x, 256u);

        ASSERT_EQ(cudaGraphInstantiate(&captured.executable, captured.graph, nullptr, nullptr, 0), cudaSuccess);

        const std::vector<float> sentinel_rows(static_cast<size_t>(capacity) * d_model, kTailSentinel);
        std::vector<float> actual(sentinel_rows.size());
        for (const int32_t live : {16, 1, 9, 32, 7})
        {
            std::array<int, capacity> host_tokens{};
            for (int row = 0; row < capacity; ++row)
                host_tokens[static_cast<size_t>(row)] =
                    row < live ? ((row * 13 + live * 5) % vocab_size) : (row % 2 == 0 ? -999999 : 9999999);
            ASSERT_EQ(cudaMemcpyAsync(device_tokens.get(), host_tokens.data(),
                                      host_tokens.size() * sizeof(int), cudaMemcpyHostToDevice, stream.get()),
                      cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(device_live.get(), &live, sizeof(live), cudaMemcpyHostToDevice, stream.get()),
                      cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(output.gpu_data_ptr(), sentinel_rows.data(),
                                      sentinel_rows.size() * sizeof(float), cudaMemcpyHostToDevice, stream.get()),
                      cudaSuccess);
            ASSERT_EQ(cudaGraphLaunch(captured.executable, stream.get()), cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(actual.data(), output.gpu_data_ptr(),
                                      actual.size() * sizeof(float), cudaMemcpyDeviceToHost, stream.get()),
                      cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

            std::vector<float> expected_prefix(static_cast<size_t>(live) * d_model);
            for (int row = 0; row < live; ++row)
            {
                const int tok = host_tokens[static_cast<size_t>(row)];
                std::memcpy(expected_prefix.data() + static_cast<size_t>(row) * d_model,
                            source_reference.data() + static_cast<size_t>(tok) * d_model,
                            static_cast<size_t>(d_model) * sizeof(float));
            }
            std::vector<float> actual_prefix(actual.begin(), actual.begin() + static_cast<std::ptrdiff_t>(live) * d_model);
            expectByteExact(actual_prefix, expected_prefix,
                            std::string(format.label) + " counted live=" + std::to_string(live));
            for (size_t idx = static_cast<size_t>(live) * d_model; idx < actual.size(); ++idx)
                ASSERT_EQ(actual[idx], kTailSentinel) << format.label << " tail overwritten at " << idx;
        }
    }
}
#else
TEST(Test__CUDAEmbeddingGroupedVerifier, CUDAUnavailable)
{
    GTEST_SKIP() << "CUDA support is not compiled";
}
#endif

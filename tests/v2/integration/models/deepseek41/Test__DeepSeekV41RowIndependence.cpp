/**
 * @file Test__DeepSeekV41RowIndependence.cpp
 * @brief Every dense engine projection and the routed experts of the release model give a row the same bytes alone and inside
 * any chunk.
 *
 * The tiny engine test proves this for whole forwards, but its matrices are too small for the blocking and the matrix
 * units that the release shapes use. This test runs the shapes themselves.
 */
#include "execution/compute_stages/stages/MoEExpertComputeStage.h"
#include "kernels/deepseek41/DeepSeekV41PreAttention.h"
#include "mocks/MockComputeStage.h"
#include "tensors/Tensors.h"
#include "utils/CPUExpertStageTestAdmission.h"
#include "utils/CPUProjectionTestWorkspace.h"

#include <gtest/gtest.h>
#include <omp.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <random>

using namespace llaminar2;
using namespace llaminar2::test;

namespace
{
struct Shape
{
    const char *role;
    int inputs, outputs;
};
constexpr Shape kShapes[] = {{"attn_q_a", 5120, 1280}, {"attn_q_b", 1280, 32768}, {"attn_kv", 5120, 512}, {"attn_output_b", 8192, 5120},
                             {"indexer.attn_k", 512, 128}, {"indexer.attn_q_b", 1280, 4096}, {"indexer.proj", 5120, 32}, {"engram_kv", 6144, 25600}};

std::shared_ptr<TensorBase> weight(TensorType type, const Shape &shape)
{
    const auto count = static_cast<std::size_t>(shape.inputs) * static_cast<std::size_t>(shape.outputs);
    const std::vector<std::size_t> dims{static_cast<std::size_t>(shape.outputs), static_cast<std::size_t>(shape.inputs)};
    std::mt19937 random(7);
    if (type == TensorType::Q8_0)
    {
        std::vector<std::uint8_t> raw(count / 32 * sizeof(Q8_0Block));
        for (std::size_t at = 0; at + 4 <= raw.size(); at += 4) { const auto word = random(); std::memcpy(raw.data() + at, &word, 4); }
        for (auto *block = reinterpret_cast<Q8_0Block *>(raw.data()), *end = block + count / 32; block != end; ++block)
        {
            block->d = static_cast<std::uint16_t>(0x1000 + random() % 1024);
            for (auto &code : block->qs) code = std::max<std::int8_t>(code, -127);
        }
        return std::make_shared<Q8_0Tensor>(dims, raw);
    }
    // Mantissas are random, exponents span a factor of eight: sums then depend on their order.
    const auto value = [&] { const auto bits = static_cast<std::uint32_t>(random()); return (bits & 0x807FFFFFu) | ((120u + (bits >> 23) % 4u) << 23); };
    if (type == TensorType::BF16)
    {
        std::vector<std::uint16_t> raw(count);
        for (auto &v : raw) v = static_cast<std::uint16_t>(value() >> 16);
        return std::make_shared<BF16Tensor>(dims, raw);
    }
    auto tensor = std::make_shared<FP32Tensor>(dims);
    for (std::size_t i = 0; i < count; ++i) tensor->mutable_data()[i] = std::bit_cast<float>(value());
    return tensor;
}
} // namespace

class DeepSeekV41RowIndependence : public ::testing::TestWithParam<TensorType>
{
};

TEST_P(DeepSeekV41RowIndependence, ReleaseShapesGiveARowTheSameBytesAloneAndInAChunk)
{
    constexpr int kRows = 67;
    for (const auto &shape : kShapes)
    {
        SCOPED_TRACE(shape.role);
        const auto matrix = weight(GetParam(), shape);
        const auto engine = matrix->createGemm();
        ASSERT_TRUE(engine);
        const auto rows = static_cast<std::size_t>(kRows), inputs = static_cast<std::size_t>(shape.inputs), outputs = static_cast<std::size_t>(shape.outputs);
        const auto input = std::make_shared<FP32Tensor>(std::vector{rows, inputs});
        std::mt19937 random(11);
        std::normal_distribution<float> normal;
        for (std::size_t i = 0; i < rows * inputs; ++i) input->mutable_data()[i] = normal(random);
        const auto alone = std::make_shared<FP32Tensor>(std::vector{rows, outputs}), chunk = std::make_shared<FP32Tensor>(std::vector{rows, outputs});
        const auto *consumer = dynamic_cast<const IWorkspaceConsumer *>(engine.get());
        const auto needs = consumer ? consumer->getWorkspaceRequirements(kRows, shape.outputs, shape.inputs) : WorkspaceRequirements{};
        CPUProjectionTestWorkspace workspace(kRows, shape.inputs, needs);
        const auto project = [&](TensorBase &out, int first, int count) {
            const auto at = static_cast<std::size_t>(first), n = static_cast<std::size_t>(count);
            const auto from = input->create_view({n, inputs}, at * inputs), to = out.create_view({n, outputs}, at * outputs);
            deepseek41::cpuProject({.engine = engine.get(), .input = from.get(), .output = to.get(), .inputs = shape.inputs, .outputs = shape.outputs}, count,
                                   workspace.get());
        };
        for (int row = 0; row < kRows; ++row) project(*alone, row, 1);
        for (const int size : {2, 3, 16, kRows})
        {
            std::fill_n(chunk->mutable_data(), rows * outputs, -1.0f);
            for (int first = 0; first < kRows; first += size) project(*chunk, first, std::min(size, kRows - first));
            for (int row = 0; row < kRows; ++row)
                ASSERT_EQ(std::memcmp(chunk->data() + static_cast<std::size_t>(row) * outputs, alone->data() + static_cast<std::size_t>(row) * outputs, outputs * 4), 0)
                    << "chunks of " << size << ", row " << row;
        }
    }
}

/**
 * @brief A routed row has its decode bytes in every prompt chunk, although prefill schedules the MXFP4 experts differently.
 * @details The chunks give the experts groups of one row, of a few rows, and beyond one 64-row strip.
 */
TEST(DeepSeekV41RoutedExperts, ReleaseShapesGiveARowItsDecodeBytesInAChunk)
{
    constexpr int kRows = 131, kHidden = 5120, kIntermediate = 2304, kExperts = 3, kRoutes = 2;
    constexpr auto rows = static_cast<std::size_t>(kRows), hidden = static_cast<std::size_t>(kHidden), routes = static_cast<std::size_t>(kRoutes);
    std::mt19937 random(23);
    const auto matrix = [&](int outputs, int inputs) {
        std::vector<std::uint8_t> raw(static_cast<std::size_t>(outputs) * static_cast<std::size_t>(inputs) / MXFP4Block::BLOCK_SIZE * sizeof(MXFP4Block));
        for (auto &byte : raw) byte = static_cast<std::uint8_t>(random());
        // Block exponents span a factor of eight: sums then depend on their order.
        for (auto *block = reinterpret_cast<MXFP4Block *>(raw.data()), *end = block + raw.size() / sizeof(MXFP4Block); block != end; ++block)
            block->e = static_cast<std::uint8_t>(118 + random() % 4);
        return std::make_shared<MXFP4Tensor>(std::vector{static_cast<std::size_t>(outputs), static_cast<std::size_t>(inputs)}, raw);
    };
    const auto tensor = [&](std::size_t columns) { return std::make_shared<FP32Tensor>(std::vector{rows, columns}); };
    const auto input = tensor(hidden), experts = tensor(routes), weights = tensor(routes);
    std::normal_distribution<float> normal;
    for (std::size_t i = 0; i < rows * hidden; ++i) input->mutable_data()[i] = normal(random);
    for (std::size_t row = 0; row < rows; ++row)
    {
        // Expert 0 gets nearly every row, the other two share the second route.
        experts->mutable_data()[row * routes] = row % 16 ? 0.f : 1.f;
        experts->mutable_data()[row * routes + 1] = 2.f;
        weights->mutable_data()[row * routes] = 1.1f;
        weights->mutable_data()[row * routes + 1] = 0.4f;
    }
    MoEExpertComputeStage::Params all;
    all.device_id = DeviceId::cpu();
    all.input = input.get();
    all.routing_indices = experts.get();
    all.routing_weights = weights.get();
    all.cpu_router_q8_input_publication = CPURouterQ8InputPublicationPolicy::PublishTransportedRows;
    all.d_model = kHidden;
    all.expert_intermediate = kIntermediate;
    all.num_experts = kExperts;
    all.top_k = kRoutes;
    all.seq_len = kRows;
    all.swiglu_activation = ExpertSwiGLUActivationPolicy::fromOperandLimit(10.f);
    for (int expert = 0; expert < kExperts; ++expert)
    {
        all.expert_gate_views.push_back(matrix(kIntermediate, kHidden));
        all.expert_up_views.push_back(matrix(kIntermediate, kHidden));
        all.expert_down_views.push_back(matrix(kHidden, kIntermediate));
    }
    const auto store = admitCPUExpertStageForTest(all, PhysicalMemoryOwner::PrimaryModelWeights);
    ASSERT_TRUE(MoEExpertComputeStage::prepareExpertGemmEngines(all));
    ExpertGemmRegistry registry;
    publishCPUExpertStageRegistryForTest(all, registry);
    llaminar2::testing::MockDeviceContext context(DeviceId::cpu(), ComputeBackendType::CPU);
    const auto run = [&](FP32Tensor &output, int first, int count, MoEOverlayServicePhaseHint phase) {
        const auto at = static_cast<std::size_t>(first), n = static_cast<std::size_t>(count);
        const auto in = input->create_view({n, hidden}, at * hidden), out = output.create_view({n, hidden}, at * hidden);
        const auto ids = experts->create_view({n, routes}, at * routes), scales = weights->create_view({n, routes}, at * routes);
        auto params = all;
        params.input = in.get();
        params.output = out.get();
        params.routing_indices = ids.get();
        params.routing_weights = scales.get();
        params.seq_len = count;
        params.service_phase = phase;
        MoEExpertComputeStage stage(params);
        const CPUStageTestWorkspace workspace(stage, count);
        return stage.execute(&context);
    };
    const auto decoded = tensor(hidden), chunk = tensor(hidden);
    for (int row = 0; row < kRows; ++row) ASSERT_TRUE(run(*decoded, row, 1, MoEOverlayServicePhaseHint::Decode));
    ASSERT_TRUE(std::any_of(decoded->data(), decoded->data() + rows * hidden, [](float v) { return v != 0.f; }));
    for (const int size : {1, 2, 9, 16, 67, kRows})
    {
        std::fill_n(chunk->mutable_data(), rows * hidden, -1.0f);
        for (int first = 0; first < kRows; first += size)
            ASSERT_TRUE(run(*chunk, first, std::min(size, kRows - first), MoEOverlayServicePhaseHint::Prefill));
        for (std::size_t row = 0; row < rows; ++row)
            ASSERT_EQ(std::memcmp(chunk->data() + row * hidden, decoded->data() + row * hidden, hidden * 4), 0) << "chunks of " << size << ", row " << row;
    }
}

std::string typeName(const ::testing::TestParamInfo<TensorType> &info) { return tensorTypeName(info.param); }
INSTANTIATE_TEST_SUITE_P(Encodings, DeepSeekV41RowIndependence, ::testing::Values(TensorType::FP32, TensorType::BF16, TensorType::Q8_0), typeName);

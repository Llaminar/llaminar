/**
 * @file Test__DeepSeekV41RowIndependence.cpp
 * @brief Every dense projection of the release model gives a row the same bytes alone and inside any chunk.
 *
 * The tiny engine test proves this for whole forwards, but its matrices are too small for the blocking and the matrix
 * units that the release shapes use. This test runs the shapes themselves.
 */
#include "kernels/deepseek41/DeepSeekV41PreAttention.h"
#include "tensors/Tensors.h"
#include "utils/CPUProjectionTestWorkspace.h"

#include <gtest/gtest.h>
#include <omp.h>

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
    bool mixer = false; ///< Stays FP32 in the released file.
};
constexpr Shape kShapes[] = {{"attn_q_a", 5120, 1280}, {"attn_q_b", 1280, 32768}, {"attn_kv", 5120, 512}, {"attn_output_b", 8192, 5120},
                             {"indexer.attn_k", 512, 128}, {"indexer.attn_q_b", 1280, 4096}, {"indexer.proj", 5120, 32}, {"engram_kv", 6144, 25600},
                             {"hc_fn", 20480, 24, true}};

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
        const auto matrix = weight(shape.mixer ? TensorType::FP32 : GetParam(), shape);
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

std::string typeName(const ::testing::TestParamInfo<TensorType> &info) { return tensorTypeName(info.param); }
INSTANTIATE_TEST_SUITE_P(Encodings, DeepSeekV41RowIndependence, ::testing::Values(TensorType::FP32, TensorType::BF16, TensorType::Q8_0), typeName);

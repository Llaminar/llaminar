/**
 * @file Test__PublishedActivationQ8.cpp
 * @brief A norm or gate that also writes INT8 rows writes what the separate quantizer wrote.
 *
 * Each producer runs twice on the same input: alone, followed by the quantizer that it replaces, and with
 * publication in a captured graph that is replayed. FP32 output, codes, scales and block sums must have the same bytes.
 */
#include "kernels/common/GatedNormActivation.h"
#include "kernels/common/PublishedActivationQ8.h"
#include "kernels/common/RouterQ8Launch.h"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <vector>

extern "C"
{
    bool cudaOps_fused_residual_rmsnorm_fp32(const float *, const float *, const float *, float *, float *, int, int, float, int, void *,
        const llaminar2::ActivationQ8Target *);
    bool cudaGDN_gated_rmsnorm(const float *, const float *, const float *, float *, int, int, int, int, float, bool,
        llaminar2::GatedNormActivation, int, void *, const llaminar2::ActivationQ8Target *);
    bool cudaGDN_attention_output_gate(const float *, const float *, float *, int, int, void *, const llaminar2::ActivationQ8Target *);
    bool cudaQuantGemm_quantizeActivationsBlockwiseWithSums(const float *, std::int8_t *, float *, std::int32_t *, int, int, int, void *);
}

namespace
{
using namespace llaminar2;

void check(cudaError_t status) { if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status)); }

template <class T> struct Buffer
{
    T *device = nullptr;
    std::size_t count;
    explicit Buffer(std::size_t n) : count(n) { check(cudaMalloc(&device, n * sizeof(T))); fill(0); }
    explicit Buffer(const std::vector<T> &from) : Buffer(from.size()) { check(cudaMemcpy(device, from.data(), count * sizeof(T), cudaMemcpyHostToDevice)); }
    ~Buffer() { cudaFree(device); }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    void fill(int byte) { check(cudaMemset(device, byte, count * sizeof(T))); }
    std::vector<T> read() const { std::vector<T> v(count); check(cudaMemcpy(v.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
};
template <class T> bool sameBytes(const Buffer<T> &a, const Buffer<T> &b)
{
    const auto x = a.read(), y = b.read();
    return x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(T)) == 0;
}

struct Shape { int rows, columns; };
class Test__PublishedActivationQ8 : public testing::TestWithParam<Shape>
{
protected:
    Shape s = GetParam();
    cudaStream_t stream{};
    std::mt19937 random{11};

    void SetUp() override { check(cudaStreamCreate(&stream)); }
    void TearDown() override { cudaStreamDestroy(stream); }

    std::vector<float> values(std::size_t n, float sigma)
    {
        std::normal_distribution<float> d(0.0f, sigma);
        std::vector<float> v(n);
        for (auto &x : v) x = d(random);
        // Blocks of zeros and one large value are the cases where the scale is special.
        for (std::size_t i = 64; i < std::min<std::size_t>(96, n); ++i) v[i] = 0.0f;
        if (n > 40) v[40] = 1e4f;
        return v;
    }

    /** @brief The same for the format of routers and experts, whose own quantizer rounds the scale to 16 bits. */
    void compareExpertFormat(const std::function<bool(float *, const ActivationQ8Target *)> &run)
    {
        const std::size_t n = std::size_t(s.rows) * s.columns;
        Buffer<float> output(n), scales(n / 32), expected_output(n), expected_scales(n / 32);
        Buffer<std::int8_t> codes(n), expected_codes(n);
        ASSERT_TRUE(run(expected_output.device, nullptr));
        ASSERT_TRUE(cudaMoE_publish_original_hidden_q8_rows(expected_output.device, expected_codes.device, expected_scales.device, s.rows, s.columns, 0, stream, nullptr));
        const ActivationQ8Target target{codes.device, scales.device, nullptr, s.rows, s.columns, ActivationQ8Format::Expert};
        ASSERT_TRUE(run(output.device, &target));
        check(cudaStreamSynchronize(stream));
        EXPECT_TRUE(sameBytes(output, expected_output));
        EXPECT_TRUE(sameBytes(codes, expected_codes));
        EXPECT_TRUE(sameBytes(scales, expected_scales));
        // Nobody reads block sums of the dense format either when the weights have no zero point.
        ActivationQ8Target dense{codes.device, scales.device, nullptr, s.rows, s.columns};
        ASSERT_TRUE(run(output.device, &dense));
        check(cudaStreamSynchronize(stream));
    }

    /** @param run Launches the producer: output, and where to publish or null. */
    void compare(const std::function<bool(float *, const ActivationQ8Target *)> &run)
    {
        const std::size_t n = std::size_t(s.rows) * s.columns;
        Buffer<float> output(n), scales(n / 32), expected_output(n), expected_scales(n / 32);
        Buffer<std::int8_t> codes(n), expected_codes(n);
        Buffer<std::int32_t> sums(n / 32), expected_sums(n / 32);
        ASSERT_TRUE(run(expected_output.device, nullptr));
        ASSERT_TRUE(cudaQuantGemm_quantizeActivationsBlockwiseWithSums(expected_output.device, expected_codes.device, expected_scales.device,
            expected_sums.device, s.rows, s.columns, 0, stream));
        check(cudaStreamSynchronize(stream));

        const ActivationQ8Target target{codes.device, scales.device, sums.device, s.rows, s.columns};
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        const bool recorded = run(output.device, &target);
        check(cudaStreamEndCapture(stream, &graph));
        ASSERT_TRUE(recorded);
        std::size_t nodes = 0;
        check(cudaGraphGetNodes(graph, nullptr, &nodes));
        EXPECT_EQ(nodes, 1u) << "publication must not add a kernel";
        check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int replay = 0; replay < 3; ++replay)
        {
            output.fill(0x5a); codes.fill(0x5a); scales.fill(0x5a); sums.fill(0x5a);
            check(cudaGraphLaunch(exec, stream));
            check(cudaStreamSynchronize(stream));
            EXPECT_TRUE(sameBytes(output, expected_output));
            EXPECT_TRUE(sameBytes(codes, expected_codes));
            EXPECT_TRUE(sameBytes(scales, expected_scales));
            EXPECT_TRUE(sameBytes(sums, expected_sums));
        }
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
    }
};

TEST_P(Test__PublishedActivationQ8, ResidualNormWritesTheRowsOfTheQuantizer)
{
    const std::size_t n = std::size_t(s.rows) * s.columns;
    const Buffer<float> input(values(n, 1.0f)), gamma(values(s.columns, 0.3f));
    const auto residual = values(n, 2.0f);
    // Allocated here: no allocation is allowed while a graph records.
    const Buffer<float> residual_input(residual);
    Buffer<float> sum_alone(n), sum_published(n);
    compare([&](float *output, const ActivationQ8Target *q8) {
        return cudaOps_fused_residual_rmsnorm_fp32(input.device, residual_input.device, gamma.device,
            (q8 ? sum_published : sum_alone).device, output, s.rows, s.columns, 1e-6f, 0, stream, q8);
    });
    EXPECT_TRUE(sameBytes(sum_alone, sum_published)) << "the residual stream itself";
    compareExpertFormat([&](float *output, const ActivationQ8Target *q8) {
        return cudaOps_fused_residual_rmsnorm_fp32(input.device, residual_input.device, gamma.device,
            (q8 ? sum_published : sum_alone).device, output, s.rows, s.columns, 1e-6f, 0, stream, q8);
    });
}

/** @brief Heads of 128 columns are the only geometry of this producer. */
class Test__PublishedGatedNormQ8 : public Test__PublishedActivationQ8 {};
TEST_P(Test__PublishedGatedNormQ8, WritesTheRowsOfTheQuantizer)
{
    const std::size_t n = std::size_t(s.rows) * s.columns;
    const Buffer<float> input(values(n, 1.0f)), gate(values(n, 1.0f)), gamma(values(128, 0.3f));
    for (const auto activation : {GatedNormActivation::SiLU, GatedNormActivation::Sigmoid, GatedNormActivation::Identity})
        compare([&](float *output, const ActivationQ8Target *q8) {
            return cudaGDN_gated_rmsnorm(input.device, gate.device, gamma.device, output, s.rows, s.columns, 128, 128, 1e-6f, false,
                activation, 0, stream, q8);
        });
}

TEST_P(Test__PublishedActivationQ8, OutputGateWritesTheRowsOfTheQuantizer)
{
    const std::size_t n = std::size_t(s.rows) * s.columns;
    const Buffer<float> input(values(n, 1.0f)), gate(values(n, 1.0f));
    compare([&](float *output, const ActivationQ8Target *q8) {
        return cudaGDN_attention_output_gate(input.device, gate.device, output, static_cast<int>(n), 0, stream, q8);
    });
}

INSTANTIATE_TEST_SUITE_P(Shapes, Test__PublishedActivationQ8,
    testing::Values(Shape{2, 128}, Shape{3, 160}, Shape{64, 2048}, Shape{128, 2048}, Shape{17, 3584}, Shape{512, 4096}, Shape{5, 5120}),
    [](const auto &i) { return "m" + std::to_string(i.param.rows) + "_k" + std::to_string(i.param.columns); });
INSTANTIATE_TEST_SUITE_P(Shapes, Test__PublishedGatedNormQ8,
    testing::Values(Shape{2, 128}, Shape{64, 2048}, Shape{128, 2048}, Shape{17, 3584}, Shape{512, 4096}),
    [](const auto &i) { return "m" + std::to_string(i.param.rows) + "_k" + std::to_string(i.param.columns); });
} // namespace

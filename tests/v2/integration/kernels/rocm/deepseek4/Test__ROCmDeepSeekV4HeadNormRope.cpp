/**
 * @file Test__ROCmDeepSeekV4HeadNormRope.cpp
 * @brief First native ROCm DeepSeek-V4 slice: headNormRope oracle, capture and live-grid.
 *
 * Proves the participant-local pre-attention head contract on gfx906/gfx1100:
 *
 *  - QAT post-operations (FP8-non-rope/BF16-rope and Hadamard+FP4) are byte
 *    equal to the CPU bundle at identity rotation, including subnormal scale
 *    handling, exactly as the CUDA oracle test proves for CUDA.
 *  - Plain RMSNorm wider than the staging buffer matches the CPU bundle within
 *    the established relative tolerance and rejects RoPE/QAT on that width.
 *  - Partial YaRN RoPE (forward and inverse) matches the CPU bundle within the
 *    cross-platform sinf/cosf tolerance; identity rotation stays byte exact.
 *  - A recorded HIP graph replays at different device-owned live counts: the
 *    diagnostic checks write extents, not live launch geometry qualification.
 *  - The exact non-default stream and operand admission contracts are enforced.
 */
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "kernels/KernelFactory.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

namespace
{
using llaminar2::deepseek4::ActivationQuant;
using llaminar2::deepseek4::HeadNormRopeArgs;
using llaminar2::deepseek4::IDeepSeekV4Kernels;
using llaminar2::deepseek4::RopePolicy;
using llaminar2::deepseek4::RowExtent;
using llaminar2::deepseek4::createCPUDeepSeekV4Kernels;
using llaminar2::deepseek4::kMaxHeadDim;

std::vector<float> randomVector(std::size_t n, std::uint32_t seed, float scale)
{
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (auto &x : v) x = dist(rng);
    return v;
}

#define HIP_OK(expr)                                                                     \
    do                                                                                   \
    {                                                                                    \
        requireHip((expr), #expr);                                                       \
    } while (0)

/** @brief Fatal (throw) hip error check usable in value-returning helpers. */
static void requireHip(hipError_t ec, const char *what)
{
    if (ec != hipSuccess)
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(ec));
}

/** @brief RAII device buffer. */
template <typename T> struct DeviceBuffer
{
    T *data = nullptr;
    std::size_t count = 0;
    explicit DeviceBuffer(std::size_t n) : count(n)
    {
        if (hipMalloc(reinterpret_cast<void **>(&data), std::max<std::size_t>(1, n) * sizeof(T)) != hipSuccess)
            data = nullptr;
    }
    ~DeviceBuffer() { if (data) hipFree(data); }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
};

class ROCmDeepSeekV4HeadNormRope : public ::testing::Test
{
protected:
    void SetUp() override
    {
        int devices = 0;
        HIP_OK(hipGetDeviceCount(&devices));
        if (devices <= 0) GTEST_SKIP() << "ROCm integration suite requires a ROCm device";
        HIP_OK(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
        cpu_ = createCPUDeepSeekV4Kernels();
        gpu_ = llaminar::v2::kernels::KernelFactory::createDeepSeekV4(llaminar2::DeviceId::rocm(0));
    }
    void TearDown() override { if (stream_) HIP_OK(hipStreamDestroy(stream_)); }

    template <typename T> T *upload(DeviceBuffer<T> &buffer, const std::vector<T> &host)
    {
        HIP_OK(hipMemcpyAsync(buffer.data, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice, stream_));
        return buffer.data;
    }
    template <typename T> std::vector<T> download(const DeviceBuffer<T> &buffer)
    {
        std::vector<T> host(buffer.count);
        HIP_OK(hipMemcpyAsync(host.data(), buffer.data, host.size() * sizeof(T), hipMemcpyDeviceToHost, stream_));
        HIP_OK(hipStreamSynchronize(stream_));
        return host;
    }

    hipStream_t stream_ = nullptr;
    std::unique_ptr<IDeepSeekV4Kernels> cpu_, gpu_;
};

TEST_F(ROCmDeepSeekV4HeadNormRope, QATPostOperationsAreByteExact)
{
    // Positions 0 make the rotation the identity on both backends, isolating QAT.
    const int rows = 5;
    const RopePolicy rope = RopePolicy::make(64, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    std::vector<std::int32_t> pos(rows, 0);
    DeviceBuffer<std::int32_t> dPos(rows);
    for (auto quant : {ActivationQuant::FP8NopeBF16Rope, ActivationQuant::HadamardFP4})
    {
        const int heads = quant == ActivationQuant::HadamardFP4 ? 64 : 1;
        const int dim = quant == ActivationQuant::HadamardFP4 ? 128 : 512;
        auto data = randomVector(static_cast<std::size_t>(rows) * heads * dim, 7, 2.0f);
        data[3] = 1e-30f;
        auto cpu = data;
        HeadNormRopeArgs a{{rows, nullptr}, heads, dim, false, 1e-6f, nullptr, rope, false, quant,
                           pos.data(), cpu.data()};
        cpu_->headNormRope(a, nullptr);
        DeviceBuffer<float> dData(data.size());
        a.positions = upload(dPos, pos);
        a.data = upload(dData, data);
        gpu_->headNormRope(a, stream_);
        HIP_OK(hipStreamSynchronize(stream_));
        const auto gpu = download(dData);
        for (std::size_t i = 0; i < gpu.size(); ++i)
            ASSERT_EQ(gpu[i], cpu[i]) << static_cast<int>(quant) << " at " << i;
    }
}

/** @brief q_a_norm width exceeds the staging buffer; plain RMS norm runs in place and stays admitted. */
TEST_F(ROCmDeepSeekV4HeadNormRope, PlainNormWiderThanTheStagingBufferMatchesCPU)
{
    const int rows = 7;
    RopePolicy no_rope;
    no_rope.ropeDim = 0;
    for (const int dim : {kMaxHeadDim + 32, 1024, 1536})
    {
        auto data = randomVector(static_cast<std::size_t>(rows) * dim, 23, 3.0f);
        auto gain = randomVector(static_cast<std::size_t>(dim), 29, 1.0f);
        auto cpu = data;
        HeadNormRopeArgs a{{rows, nullptr}, 1, dim, true, 1e-6f, gain.data(), no_rope, false, ActivationQuant::None,
                           nullptr, cpu.data()};
        cpu_->headNormRope(a, nullptr);
        DeviceBuffer<float> dData(data.size()), dGain(gain.size());
        a.gain = upload(dGain, gain);
        a.data = upload(dData, data);
        gpu_->headNormRope(a, stream_);
        HIP_OK(hipStreamSynchronize(stream_));
        const auto gpu = download(dData);
        for (std::size_t i = 0; i < gpu.size(); ++i)
            ASSERT_NEAR(gpu[i], cpu[i], 2e-5f * std::max(1.0f, std::fabs(cpu[i]))) << dim << " at " << i;
    }
    std::vector<float> wide(1024, 1.0f);
    DeviceBuffer<float> dWide(wide.size());
    HeadNormRopeArgs rejected{{1, nullptr}, 1, 1024, true, 1e-6f, nullptr, no_rope, false,
                              ActivationQuant::HadamardFP4, nullptr, upload(dWide, wide)};
    EXPECT_THROW(gpu_->headNormRope(rejected, stream_), std::invalid_argument);
}

/** @brief Partial YaRN RoPE forward and inverse matches the CPU bundle (identity stays byte exact). */
TEST_F(ROCmDeepSeekV4HeadNormRope, PartialYaRNRopeMatchesCPUAndIdentityIsByteExact)
{
    const int rows = 5;
    for (const int dim : {64, 128})
    {
        // Leave a non-rotated prefix in every head to exercise partial RoPE.
        const RopePolicy policy = RopePolicy::make(dim / 2, 10000.0f, 4096, 40.0f, 32.0f, 1.0f);
        std::vector<std::int32_t> pos{0, 1, 7, 4000, 8191};
        for (const bool inverse : {false, true})
        {
            auto data = randomVector(static_cast<std::size_t>(rows) * dim, 31 + dim, 1.0f);
            auto cpu = data;
            HeadNormRopeArgs a{{rows, nullptr}, 1, dim, false, 1e-6f, nullptr, policy, inverse, ActivationQuant::None,
                               pos.data(), cpu.data()};
            cpu_->headNormRope(a, nullptr);
            DeviceBuffer<float> dData(data.size());
            DeviceBuffer<std::int32_t> dPos(rows);
            a.positions = upload(dPos, pos);
            a.data = upload(dData, data);
            HIP_OK(hipStreamSynchronize(stream_));
            hipGraph_t graph{};
            hipGraphExec_t exec{};
            HIP_OK(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal));
            gpu_->headNormRope(a, stream_);
            HIP_OK(hipStreamEndCapture(stream_, &graph));
            HIP_OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            HIP_OK(hipGraphLaunch(exec, stream_));
            const auto gpu = download(dData);
            HIP_OK(hipGraphExecDestroy(exec));
            HIP_OK(hipGraphDestroy(graph));
            for (std::size_t i = 0; i < gpu.size(); ++i)
            {
                // Position zero and the non-rotating prefix are exact identities.
                const std::size_t row = i / dim;
                if (row == 0 || i % dim < static_cast<std::size_t>(dim / 2))
                    ASSERT_EQ(gpu[i], cpu[i]) << dim << " inverse=" << inverse << " at " << i;
                else
                    ASSERT_NEAR(gpu[i], cpu[i], 2e-5f * std::max(1.0f, std::fabs(cpu[i])))
                        << dim << " inverse=" << inverse << " at " << i;
            }
        }
    }
}

/** @brief A frozen HIP graph honors the device-owned live row count on every replay. */
TEST_F(ROCmDeepSeekV4HeadNormRope, CapturedReplayHonorsDeviceLiveRowsAndLeavesOthersByteUntouched)
{
    const int rows = 4, heads = 2, dim = 64;
    const RopePolicy policy = RopePolicy::make(dim, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    const std::size_t elements = static_cast<std::size_t>(rows) * heads * dim;
    auto data = randomVector(elements, 77, 1.5f);
    std::vector<std::int32_t> pos(rows);
    for (int r = 0; r < rows; ++r) pos[r] = 3 + r * 5;
    auto cpu = data;
    {
        HeadNormRopeArgs a{{rows, nullptr}, heads, dim, true, 1e-6f, nullptr, policy, false, ActivationQuant::None,
                           pos.data(), cpu.data()};
        cpu_->headNormRope(a, nullptr);
    }
    DeviceBuffer<float> dData(elements);
    DeviceBuffer<std::int32_t> dPos(rows);
    DeviceBuffer<std::int32_t> dLive(1);
    upload(dData, data);
    upload(dPos, pos);

    // Record the same operation once: admitted rows are 4, the live count is a
    // device scalar the graph reads at replay time.
    hipGraph_t graph = nullptr;
    HIP_OK(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal));
    {
        HeadNormRopeArgs a{{rows, dLive.data}, heads, dim, true, 1e-6f, nullptr, policy, false, ActivationQuant::None,
                           dPos.data, dData.data};
        gpu_->headNormRope(a, stream_);
    }
    HIP_OK(hipStreamEndCapture(stream_, &graph));
    ASSERT_NE(graph, nullptr);

    std::size_t nodeCount = 0;
    HIP_OK(hipGraphGetNodes(graph, nullptr, &nodeCount));
    ASSERT_GE(nodeCount, 1u);
    std::vector<hipGraphNode_t> nodes(nodeCount);
    HIP_OK(hipGraphGetNodes(graph, nodes.data(), &nodeCount));

    hipGraphExec_t exec = nullptr;
    HIP_OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    // First replay: only the first two rows live; rows 2-3 must stay untouched.
    const std::int32_t liveTwo = 2;
    HIP_OK(hipMemcpyAsync(dLive.data, &liveTwo, sizeof(liveTwo), hipMemcpyHostToDevice, stream_));
    HIP_OK(hipGraphLaunch(exec, stream_));
    HIP_OK(hipStreamSynchronize(stream_));
    const auto gpuTwo = download(dData);
    for (std::size_t r = 0; r < static_cast<std::size_t>(rows); ++r)
        for (std::size_t h = 0; h < static_cast<std::size_t>(heads); ++h)
            for (int c = 0; c < dim; ++c)
            {
                const std::size_t i = (r * heads + h) * dim + c;
                if (r < 2)
                    ASSERT_NEAR(gpuTwo[i], cpu[i], 2e-5f * std::max(1.0f, std::fabs(cpu[i]))) << "live=2 at " << i;
                else
                    ASSERT_EQ(gpuTwo[i], data[i]) << "live=2 untouched row at " << i;
            }

    // Same frozen graph, all rows live. Reset the in-place operand to the
    // recorded initial data; forwarding transformed rows changes the oracle.
    upload(dData, data);
    const std::int32_t liveFour = 4;
    HIP_OK(hipMemcpyAsync(dLive.data, &liveFour, sizeof(liveFour), hipMemcpyHostToDevice, stream_));
    HIP_OK(hipGraphLaunch(exec, stream_));
    HIP_OK(hipStreamSynchronize(stream_));
    const auto gpuFour = download(dData);
    for (std::size_t i = 0; i < elements; ++i)
        ASSERT_NEAR(gpuFour[i], cpu[i], 2e-5f * std::max(1.0f, std::fabs(cpu[i]))) << "live=4 at " << i;

    HIP_OK(hipGraphExecDestroy(exec));
    HIP_OK(hipGraphDestroy(graph));
}

/** @brief The exact non-default stream contract is enforced. */
TEST_F(ROCmDeepSeekV4HeadNormRope, ExplicitStreamContractRejected)
{
    const int dim = 64;
    auto data = randomVector(static_cast<std::size_t>(dim), 91, 1.0f);
    DeviceBuffer<float> dData(data.size());
    RopePolicy policy = RopePolicy::make(dim, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    DeviceBuffer<std::int32_t> dPos(1);
    HeadNormRopeArgs a{{1, nullptr}, 1, dim, true, 1e-6f, nullptr, policy, false, ActivationQuant::None,
                       upload(dPos, std::vector<std::int32_t>{0}), upload(dData, data)};
    EXPECT_THROW(gpu_->headNormRope(a, nullptr), std::invalid_argument);
    EXPECT_THROW(gpu_->headNormRope(a, hipStreamLegacy), std::invalid_argument);
    EXPECT_THROW(gpu_->headNormRope(a, hipStreamPerThread), std::invalid_argument);
}

/** @test Invalid operand bindings fail before either native kernel can submit work. */
TEST_F(ROCmDeepSeekV4HeadNormRope, MissingOperandsRejectProjectionAndAttention)
{
    using llaminar2::deepseek4::GroupedProjectionArgs;
    using llaminar2::deepseek4::SparseAttentionArgs;
    GroupedProjectionArgs grouped;
    grouped.extent.rows = 1;
    EXPECT_THROW(gpu_->groupedProjection(grouped, stream_), std::invalid_argument);
    SparseAttentionArgs sparse;
    sparse.extent.rows = 1;
    EXPECT_THROW(gpu_->sparseAttention(sparse, stream_), std::invalid_argument);
}
} // namespace

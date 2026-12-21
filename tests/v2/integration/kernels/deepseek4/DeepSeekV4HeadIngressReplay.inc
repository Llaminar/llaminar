/** @file DeepSeekV4HeadIngressReplay.inc
 * @brief Compare a single captured terminal grid to the original separate FFN,
 * FP32 head mixer and final normalization. Poison inactive rows on every pass.
 */
#include "kernels/cuda/deepseek4/CUDADeepSeekV4HeadIngress.h"
#include "backends/cuda/CUDAHardwareMetadata.h"

namespace
{
TEST_F(DeepSeekV4CUDAKernels, HeadIngressReplay)
{
    namespace backend = llaminar2::deepseek4::cuda;
    using Projection = llaminar2::cuda::FloatingDecodeProjection;
    llaminar2::initializeCUDAHardwareMetadata();
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    constexpr int width = 256, copies = 4, stride = copies * width, capacity = 7;
    constexpr float poison = -423.125f;
    DeviceBuffer<int> live(1), length(1);
    DeviceBuffer<float> trunk(capacity * stride), shared(capacity * width), routes(shared.count), combined(shared.count),
        post(capacity * copies), comb(capacity * copies * copies), mixes(post.count), output(shared.count),
        scale(1), base(copies), gain(width), matrix(stride * copies);
    DeviceBuffer<const float *> aRefs(1), bRefs(1);
    DeviceBuffer<float *> cRefs(1);
    const auto stage = [&]<class T>(DeviceBuffer<T> &buffer, const std::vector<T> &v) {
        ASSERT_EQ(buffer.count, v.size());
        upload(buffer, v);
        CUDA_OK(cudaStreamSynchronize(stream_));
    };
    const auto seed = randomVector(trunk.count, 920, 0.125f);
    auto sums = randomVector(shared.count, 921, 0.25f);
    const auto contributions = randomVector(routes.count, 922, 0.125f);
    stage(shared, sums);
    stage(routes, contributions);
    for (std::size_t i = 0; i < sums.size(); ++i) sums[i] += contributions[i];
    stage(combined, sums);
    stage(matrix, randomVector(matrix.count, 923, 0.125f));
    stage(post, randomVector(post.count, 924, 0.5f));
    stage(comb, randomVector(comb.count, 925, 0.25f));
    stage(base, randomVector(base.count, 926, 0.1f));
    stage(scale, std::vector<float>{0.25f});
    stage(gain, std::vector<float>(width, 1.125f));
    const auto reset = [&] {
        stage(trunk, seed);
        stage(mixes, std::vector<float>(mixes.count, poison));
        stage(output, std::vector<float>(output.count, poison));
    };
    const auto snapshot = [&] {
        std::vector<float> bytes = download(trunk);
        for (auto *b : {&mixes, &output})
        {
            const auto v = download(*b);
            bytes.insert(bytes.end(), v.begin(), v.end());
        }
        return bytes;
    };
    enum class Mode { Decode, Tail, Compact, All };
    for (const auto mode : {Mode::Decode, Mode::Tail, Mode::Compact, Mode::All})
    for (bool mapped : {false, true})
    {
        SCOPED_TRACE(static_cast<int>(mode));
        SCOPED_TRACE(mapped);
        const bool fixed = mode == Mode::Decode, compact = mode == Mode::Compact;
        const int cap = fixed || mode == Mode::Tail ? 1 : capacity;
        const RowExtent extent{cap, fixed ? nullptr : live.data};
        backend::HeadIngressBinding binding{
            .rows = fixed ? llaminar2::DeviceRowRange::fullyActive(1) : llaminar2::DeviceRowRange::deviceCounted(cap, live.data),
            .prior = {{extent, copies, width, mapped ? shared.data : combined.data, post.data, comb.data, trunk.data,
                trunk.data}, mapped ? routes.data : nullptr},
            .mixer = {Projection{Projection::Encoding::FP32, matrix.data, copies, stride}, mixes.data, copies},
            .read = {.extent = compact ? RowExtent{1, nullptr} : extent, .hc = copies, .hidden = width, .head = true,
                .trunk = trunk.data, .mixes = mixes.data, .scale = scale.data, .base = base.data, .gain = gain.data,
                .output = output.data}, .selectedLength = compact ? length.data : nullptr};
        const auto prepare = [&](const auto &b) { return backend::HeadIngressProgram::prepare(device, b, 7,
            llaminar2::NativeCoResidencyReservation::none()); };
        auto bad = binding;
        bad.prior.write.extent.liveRows = length.data;
        EXPECT_THROW((void)prepare(bad), std::invalid_argument);
        bad = binding;
        bad.prior.routed = trunk.data;
        EXPECT_THROW((void)prepare(bad), std::invalid_argument);
        if (!fixed)
        {
            bad = binding;
            bad.rows = llaminar2::DeviceRowRange::deviceCounted(cap + 1, live.data).slice(1, cap);
            EXPECT_THROW((void)prepare(bad), std::invalid_argument);
        }
        auto program = prepare(binding);
        EXPECT_THROW(program.record(nullptr, 7), std::invalid_argument);
        EXPECT_THROW(program.record(stream_, 8), std::invalid_argument);
        llaminar2::CUDAGraphCapture graph(stream_, ordinal);
        ASSERT_TRUE(graph.beginCapture());
        program.record(stream_, 7);
        ASSERT_TRUE(graph.endCapture());
        ASSERT_TRUE(graph.instantiate());
        ASSERT_EQ(graph.loweredLiveLaunchSiteCount(), fixed ? 0u : 1u);
        ASSERT_EQ(graph.computeNodeCount(), fixed ? 1u : 2u);
        for (int rows : {cap, 1, fixed ? 1 : 0, std::min(cap, 3), cap})
        {
            SCOPED_TRACE(rows);
            stage(live, std::vector<int>{rows});
            // Do not let an erroneous live-1 selector agree with the oracle on every pass.
            const int selected = compact && rows == 3 ? 2 : rows;
            stage(length, std::vector<int>{selected});
            reset();
            if (rows)
            {
                auto write = binding.prior.write;
                write.block = combined.data;
                write.extent = {rows, nullptr};
                gpu_->hcWrite(write, stream_);
                auto read = binding.read;
                read.extent = {compact ? 1 : rows, nullptr};
                if (compact) read.trunk += (selected - 1) * stride;
                const float *a[]{read.trunk}, *b[]{matrix.data};
                float *c[]{mixes.data};
                ASSERT_TRUE(cudaFp32_stage_batched_projection_pointers(aRefs.data, bRefs.data, cRefs.data,
                    a, b, c, 1, ordinal, stream_));
                ASSERT_TRUE(cudaFp32_tiny_batched_projection(aRefs.data, bRefs.data, cRefs.data,
                    read.extent.rows, copies, stride, 1, ordinal, stream_));
                gpu_->hcRead(read, stream_);
                CUDA_OK(cudaStreamSynchronize(stream_));
            }
            const auto expected = snapshot();
            reset();
            ASSERT_TRUE(graph.launch());
            const auto actual = snapshot();
            ASSERT_EQ(std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)), 0);
        }
#if CUDART_VERSION >= 13000
        if (fixed) continue;
        // Observe actual grid submissions in a second graph. Only replace the work
        // leaf, keeping the production selector, cooperative attribute and edges.
        llaminar2::CUDAGraphCapture witness(stream_, ordinal);
        ASSERT_TRUE(witness.beginCapture());
        program.record(stream_, 7);
        ASSERT_TRUE(witness.endCapture());
        cudaGraphNode_t anchor{}, selector{}, leaf{};
        cudaGraph_t chain{};
        std::size_t n = 1;
        CUDA_OK(cudaGraphGetRootNodes(witness.graph(), &anchor, &n));
        ASSERT_EQ(n, 1u);
        CUDA_OK(cudaGraphChildGraphNodeGetGraph(anchor, &chain));
        CUDA_OK(cudaGraphGetRootNodes(chain, &selector, &n));
        ASSERT_EQ(n, 1u);
        CUDA_OK(cudaGraphNodeGetDependentNodes(selector, &leaf, nullptr, &n));
        ASSERT_EQ(n, 1u);
        cudaKernelNodeParams work{};
        CUDA_OK(cudaGraphKernelNodeGetParams(leaf, &work));
        ASSERT_EQ(work.blockDim.x, 256u);
        int occupancy = 0;
        CUDA_OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, work.func, 256, work.sharedMemBytes));
        ASSERT_GT(occupancy, 0);
        const int resident = occupancy * llaminar2::cudaHardwareMetadata().at(ordinal).sm_count;
        ASSERT_GT(resident, 0);
        DeviceBuffer<unsigned> submitted(6);
        void *arguments[]{&submitted.data};
        work.func = backend::test_detail::submittedGridProbeEntry();
        work.sharedMemBytes = 0;
        work.kernelParams = arguments;
        CUDA_OK(cudaGraphKernelNodeSetParams(leaf, &work));
        cudaKernelNodeAttrValue cooperative{};
        CUDA_OK(cudaGraphKernelNodeGetAttribute(leaf, cudaKernelNodeAttributeCooperative, &cooperative));
        ASSERT_EQ(cooperative.cooperative, 1);
        ASSERT_TRUE(witness.instantiate());
        for (int rows : {cap, 1, 0, std::min(cap, 3), cap})
        {
            stage(live, std::vector<int>{rows});
            stage(submitted, std::vector<unsigned>(6, 0u));
            ASSERT_TRUE(witness.launch());
            CUDA_OK(cudaStreamSynchronize(stream_));
            // H256 requires one CTA per live trunk row, even for a compact head.
            // The four-column projection fits one tile for this whole fixture.
            const auto blocks = static_cast<unsigned>(std::min(resident, rows));
            const std::vector<unsigned> shape{blocks, 1, 1, 256, 1, 1};
            EXPECT_EQ(download(submitted), rows ? shape : std::vector<unsigned>(6, 0u));
        }
#endif
    }
}
} // namespace

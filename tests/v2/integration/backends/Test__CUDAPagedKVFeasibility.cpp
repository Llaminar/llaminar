/**
 * @file Test__CUDAPagedKVFeasibility.cpp
 * @brief A captured CUDA step owns its page pool: grants, live work and order of frames.
 *
 * One executable replays long random traffic. After every step the state on the
 * device equals the same rules run on the host, byte for byte, which includes
 * the number of blocks that were launched. The same traffic over another order
 * of free frames gives the same attention bytes.
 */
#include "PagedKVTraffic.h"
#include "backends/BackendManager.h"
#include "backends/GPUDeviceContextPool.h"
#include "backends/IGPUGraphCapture.h"
#include "backends/IWorkerGPUContext.h"
#include "backends/cuda/CUDAGraphCapture.h"

#include <cuda_runtime.h>

#include <cstring>
#include <array>
#include <memory>

using namespace llaminar2;
using namespace llaminar2::test::paged_kv;

cudaError_t recordCUDAPagedKVStep(cudaStream_t, State *, const Ingress *, float *, float *);

namespace
{
template <class T>
std::unique_ptr<T, decltype(&cudaFree)> onDevice(std::size_t count)
{
    void *memory = nullptr;
    EXPECT_EQ(cudaMalloc(&memory, count * sizeof(T)), cudaSuccess);
    return {static_cast<T *>(memory), cudaFree};
}
}

TEST(CUDAPagedKVFeasibility, CapturedStepOwnsItsPagesAndItsLiveWork)
{
    ensureNvidiaFactoryRegistered();
    if (!GPUDeviceContextPool::instance().hasNvidiaSupport()) GTEST_SKIP() << "CUDA not available";
    auto &context = GPUDeviceContextPool::instance().getNvidiaContext(0);
    context.submitAndWait([&] {
        const auto stream = static_cast<cudaStream_t>(context.defaultStream());
        const auto state = onDevice<State>(1);
        const auto ingress = onDevice<Ingress>(1);
        const auto frames = onDevice<float>(static_cast<std::size_t>(kFrames) * kFrameFloats);
        const auto output = onDevice<float>(static_cast<std::size_t>(kRowTasks) * kWidth);
        ASSERT_TRUE(state && ingress && frames && output);
        auto step = context.createGraphCapture(stream);
        ASSERT_TRUE(step->beginCapture());
        const auto recorded = recordCUDAPagedKVStep(stream, state.get(), ingress.get(), frames.get(), output.get());
        ASSERT_TRUE(step->endCapture());
        ASSERT_EQ(recorded, cudaSuccess);
        auto executable = context.createGraphCapture(stream);
        const std::array fragments{DeviceControlledLoopFragment{.name = "paged step", .capture = step.get()}};
        ASSERT_TRUE(executable->buildDeviceControlledTransaction(fragments));
        ASSERT_TRUE(executable->instantiate());
        EXPECT_EQ(dynamic_cast<CUDAGraphCapture &>(*executable).loweredLiveLaunchSiteCount(), 2u);

        std::vector<std::vector<float>> wanted; // Attention of every step, in the natural order of frames.
        for (const unsigned order : {0u, 1u, 2u, 3u})
        {
            SCOPED_TRACE(testing::Message() << "frame order " << order);
            State host;
            startPool(host, order);
            ASSERT_EQ(cudaMemcpyAsync(state.get(), &host, sizeof(host), cudaMemcpyHostToDevice, stream), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            Traffic traffic(7);
            for (std::size_t at = 0; at < 400; ++at)
            {
                const State before = host;
                const Ingress commands = traffic.next(before);
                apply(host, commands);
                plan(host);
                commit(host);
                host.submitted_appends += static_cast<std::uint32_t>(host.append_count);
                host.submitted_rows += static_cast<std::uint32_t>(host.row_count);
                ASSERT_NO_FATAL_FAILURE(traffic.check(before, host));
                ASSERT_EQ(cudaMemcpyAsync(ingress.get(), &commands, sizeof(commands), cudaMemcpyHostToDevice, stream), cudaSuccess);
                ASSERT_TRUE(executable->launch());
                State device;
                std::vector<float> bytes(static_cast<std::size_t>(kRowTasks) * kWidth), rows;
                ASSERT_EQ(cudaMemcpyAsync(&device, state.get(), sizeof(device), cudaMemcpyDeviceToHost, stream), cudaSuccess);
                ASSERT_EQ(cudaMemcpyAsync(bytes.data(), output.get(), bytes.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), cudaSuccess);
                ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
                ASSERT_EQ(device.launch_error, 0u);
                ASSERT_EQ(device.submitted_appends, host.submitted_appends) << "step " << at;
                ASSERT_EQ(device.submitted_rows, host.submitted_rows) << "step " << at;
                ASSERT_EQ(std::memcmp(&device, &host, sizeof(host)), 0) << "step " << at;
                for (int task = 0; task < host.row_count; ++task)
                {
                    const auto from = bytes.begin() + host.row_tasks[task].output * kWidth;
                    rows.insert(rows.end(), from, from + kWidth);
                }
                for (const float value : rows) ASSERT_TRUE(std::isfinite(value));
                if (!order) { wanted.push_back(std::move(rows)); continue; }
                ASSERT_EQ(rows.size(), wanted.at(at).size());
                ASSERT_EQ(std::memcmp(rows.data(), wanted[at].data(), rows.size() * sizeof(float)), 0) << "step " << at;
            }
            EXPECT_GT(traffic.held, 0);
            EXPECT_GT(traffic.waited, 0);
            EXPECT_GT(traffic.empty, 0);
            EXPECT_GT(traffic.deferred, 0);
        }
    });
}

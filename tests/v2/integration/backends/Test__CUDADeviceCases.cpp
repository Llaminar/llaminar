/**
 * @file Test__CUDADeviceCases.cpp
 * @brief A captured loop runs the body that a device word names, with launches sized on the device.
 */
#include "CUDADeviceCaseProof.h"
#include "backends/BackendManager.h"
#include "backends/GPUDeviceContextPool.h"
#include "backends/IGPUGraphCapture.h"
#include "backends/IWorkerGPUContext.h"
#include "backends/cuda/CUDAGraphCapture.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

/** @brief Records a kernel with one block for each unit in @p live, and none for zero. */
cudaError_t recordCUDALiveLaunchProof(cudaStream_t, const unsigned *live, unsigned *count, unsigned *failure, unsigned *coverage = nullptr);

namespace
{
using namespace llaminar2;

class Test__CUDADeviceCases : public testing::Test
{
protected:
    CaseProofState *state = nullptr;
    cudaStream_t stream{};
    std::vector<std::unique_ptr<IGPUGraphCapture>> captures;
    std::vector<std::string> names;

    void SetUp() override { ensureNvidiaFactoryRegistered(); }
    static IWorkerGPUContext &context() { return GPUDeviceContextPool::instance().getNvidiaContext(0); }
    static const std::uint32_t *word(CaseProofState *s) { return reinterpret_cast<const std::uint32_t *>(&s->body); }

    /** @brief Run on the worker that owns the graphs, with fresh device state. */
    void onDevice(const std::function<void()> &test)
    {
        context().submitAndWait([&] {
            stream = static_cast<cudaStream_t>(context().defaultStream());
            ASSERT_EQ(cudaMalloc(&state, sizeof(CaseProofState)), cudaSuccess);
            test();
            captures.clear();
            EXPECT_EQ(cudaFree(state), cudaSuccess);
        });
    }
    const IGPUGraphCapture *record(const std::function<cudaError_t()> &work)
    {
        captures.push_back(context().createGraphCapture(stream));
        EXPECT_TRUE(captures.back()->beginCapture());
        EXPECT_EQ(work(), cudaSuccess);
        EXPECT_TRUE(captures.back()->endCapture());
        return captures.back().get();
    }
    /** @brief Begin, bodies with 1, 2, 3 and more live kernels, end. */
    std::vector<DeviceControlledLoopFragment> program()
    {
        std::vector<DeviceControlledLoopFragment> all;
        all.push_back({.name = "begin step", .capture = record([&] { return recordCaseProofBegin(stream, state); })});
        names.assign(kCaseProofBodies, "");
        for (unsigned body = 0; body < kCaseProofBodies; ++body)
        {
            names[body] = "body " + std::to_string(body);
            const auto add = [&](unsigned kernels) {
                all.push_back({.name = names[body].c_str(), .capture = record([&] {
                    cudaError_t status = cudaSuccess;
                    for (unsigned kernel = 0; kernel < kernels && status == cudaSuccess; ++kernel)
                        status = recordCUDALiveLaunchProof(stream, &state->live, &state->blocks[body], &state->failures[body]);
                    return status;
                }), .execution = DeviceControlledLoopFragmentExecution::CaseOfDeviceWord, .condition_word_device = word(state),
                    .case_index = static_cast<int>(body)});
            };
            add(1);
            if (body) add(body); // A case of two captures.
        }
        all.push_back({.name = "end step", .capture = record([&] { return recordCaseProofEnd(stream, state); })});
        return all;
    }
    DeviceControlledLoopPredicate predicate() const
    {
        return {.control_rows_device = &state->healthy, .control_stride = 2, .request_count = 1, .healthy_index = 0, .complete_index = 1};
    }
};

TEST_F(Test__CUDADeviceCases, EachStepRunsTheBodyThatItsWordNames)
{
    onDevice([&] {
        const auto fragments = program();
        const auto parent = context().createGraphCapture(stream);
        ASSERT_TRUE(parent->buildDeviceControlledWhileLoop({.iteration = fragments}, predicate()));
        ASSERT_TRUE(parent->instantiate());
        for (const unsigned steps : {1u, 100u, 7u, 43u, 100u})
        {
            CaseProofState expected{.healthy = 1, .complete = 0, .steps = steps, .step = 0, .body = 0, .live = 0, .blocks = {}, .failures = {}};
            ASSERT_EQ(cudaMemcpyAsync(state, &expected, sizeof(expected), cudaMemcpyHostToDevice, stream), cudaSuccess);
            ASSERT_TRUE(parent->launch());
            CaseProofState got{};
            ASSERT_EQ(cudaMemcpyAsync(&got, state, sizeof(got), cudaMemcpyDeviceToHost, stream), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            unsigned without_body = 0;
            for (unsigned step = 0; step < steps; ++step)
                if (const unsigned body = caseProofBody(step); body < kCaseProofBodies) expected.blocks[body] += (body + 1) * caseProofLive(step);
                else ++without_body;
            EXPECT_EQ(got.step, steps);
            for (unsigned body = 0; body < kCaseProofBodies; ++body)
            {
                EXPECT_EQ(got.blocks[body], expected.blocks[body]) << "body " << body << " in " << steps << " steps";
                EXPECT_EQ(got.failures[body], 0u);
            }
            if (steps == 100) { EXPECT_GT(without_body, 0u) << "the schedule must also name no body"; }
        }
    });
}

TEST_F(Test__CUDADeviceCases, TheLimitCountsTheLargestBodyOnly)
{
    onDevice([&] {
        const auto fragments = program();
        const auto parent = context().createGraphCapture(stream);
        ASSERT_TRUE(parent->buildDeviceControlledWhileLoop({.iteration = fragments}, predicate()));
        std::size_t all = 0;
        for (const auto &capture : captures) all += capture->computeNodeCount();
        // The largest body, begin, end, the selector and the loop condition; fewer than all bodies together.
        const std::size_t end = captures.size() - 1; // The largest body has the two captures before the last one.
        EXPECT_GE(parent->computeNodeCount(), captures[end - 1]->computeNodeCount() + captures[end - 2]->computeNodeCount());
        EXPECT_LT(parent->computeNodeCount(), all);
    });
}

TEST_F(Test__CUDADeviceCases, IncompleteCasesAreRefused)
{
    onDevice([&] {
        const auto complete = program();
        const auto refused = [&](auto &&change) {
            auto fragments = complete;
            change(fragments);
            return !context().createGraphCapture(stream)->buildDeviceControlledWhileLoop({.iteration = fragments}, predicate());
        };
        EXPECT_TRUE(refused([](auto &f) { f.erase(f.begin() + 1); })) << "case 0 is missing";
        EXPECT_TRUE(refused([](auto &f) { f.erase(f.begin() + 2, f.begin() + 4); })) << "a case in the middle is missing";
        EXPECT_TRUE(refused([](auto &f) { std::swap(f[1], f[2]); })) << "cases out of order";
        EXPECT_TRUE(refused([](auto &f) { std::swap(f[3], f[4]); })) << "a case in two places";
        EXPECT_TRUE(refused([](auto &f) { f[2].case_index = -1; })) << "no case";
        EXPECT_TRUE(refused([](auto &f) { f[2].condition_word_device = nullptr; })) << "no device word";
        EXPECT_TRUE(refused([](auto &f) { f[0].case_index = 0; })) << "a case for a fragment that always runs";
    });
}
} // namespace

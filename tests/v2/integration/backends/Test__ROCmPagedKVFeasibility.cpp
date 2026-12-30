/**
 * @file Test__ROCmPagedKVFeasibility.cpp
 * @brief A HIP device owns its page pool and names the retained graph that runs each step.
 *
 * The traffic and the comparison are those of the CUDA proof: the state equals
 * the same rules run on the host, byte for byte, with the number of blocks that
 * were launched, and the order of free frames changes no attention byte. HIP
 * graphs have fixed grids, so one graph is retained for every shape of a step.
 * The host reads nothing but the ticket. A graph that the ticket does not name,
 * and the right one a second time, leave every byte as it was.
 */
#include "PagedKVTicket.h"
#include "PagedKVTraffic.h"
#include "backends/BackendManager.h"
#include "backends/GPUDeviceContextPool.h"
#include "backends/IGPUGraphCapture.h"
#include "backends/IWorkerGPUContext.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>

using namespace llaminar2::test::paged_kv;

hipError_t recordROCmPagedKVSelector(hipStream_t, State *, const Ingress *, Gate *, Ticket *);
hipError_t recordROCmPagedKVStep(hipStream_t, Shape, State *, Gate *, float *, float *);

namespace
{
template <class T>
std::unique_ptr<T, decltype(&hipFree)> onDevice(std::size_t count)
{
    void *memory = nullptr;
    EXPECT_EQ(hipMalloc(&memory, count * sizeof(T)), hipSuccess);
    return {static_cast<T *>(memory), hipFree};
}
}

TEST(ROCmPagedKVFeasibility, TicketNamesTheRetainedGraphOfEachStep)
{
    llaminar2::ensureAMDFactoryRegistered();
    if (!llaminar2::GPUDeviceContextPool::instance().hasAMDSupport()) GTEST_SKIP() << "ROCm not available";
    auto &context = llaminar2::GPUDeviceContextPool::instance().getAMDContext(0);
    context.submitAndWait([&] {
        const auto stream = static_cast<hipStream_t>(context.defaultStream());
        const auto state = onDevice<State>(1);
        const auto ingress = onDevice<Ingress>(1);
        const auto gate = onDevice<Gate>(1);
        const auto frames = onDevice<float>(static_cast<std::size_t>(kFrames) * kFrameFloats);
        const auto output = onDevice<float>(static_cast<std::size_t>(kRowTasks) * kWidth);
        void *mapped = nullptr;
        ASSERT_EQ(hipHostMalloc(&mapped, sizeof(Ticket), hipHostMallocCoherent | hipHostMallocMapped), hipSuccess);
        const std::unique_ptr<Ticket, decltype(&hipHostFree)> ticket(static_cast<Ticket *>(mapped), hipHostFree);
        void *ticket_on_device = nullptr;
        ASSERT_EQ(hipHostGetDevicePointer(&ticket_on_device, mapped, 0), hipSuccess);
        ASSERT_TRUE(state && ingress && gate && frames && output);

        const auto retain = [&](const auto &record) {
            auto graph = context.createGraphCapture(stream);
            EXPECT_TRUE(graph->beginCapture());
            const auto recorded = record();
            EXPECT_TRUE(graph->endCapture());
            EXPECT_EQ(recorded, hipSuccess);
            EXPECT_TRUE(graph->instantiate());
            return graph;
        };
        const auto selector = retain([&] {
            return recordROCmPagedKVSelector(stream, state.get(), ingress.get(), gate.get(), static_cast<Ticket *>(ticket_on_device));
        });
        const auto shapes = catalogue();
        std::vector<std::unique_ptr<llaminar2::IGPUGraphCapture>> steps;
        std::size_t resident = selector->residentMemoryBytes(), nodes = selector->nodeCount();
        for (const auto shape : shapes)
        {
            steps.push_back(retain([&] {
                return recordROCmPagedKVStep(stream, shape, state.get(), gate.get(), frames.get(), output.get());
            }));
            if (testing::Test::HasFailure()) return;
            resident += steps.back()->residentMemoryBytes();
            nodes += steps.back()->nodeCount();
        }

        const auto read = [&](auto *to, const auto *from, std::size_t count) {
            ASSERT_EQ(hipMemcpyAsync(to, from, count * sizeof(*to), hipMemcpyDeviceToHost, stream), hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
        };
        struct Everything
        {
            State state;
            std::vector<float> frames, output;
        };
        const auto everything = [&](Everything &all) {
            all.frames.resize(static_cast<std::size_t>(kFrames) * kFrameFloats);
            all.output.resize(static_cast<std::size_t>(kRowTasks) * kWidth);
            read(&all.state, state.get(), 1);
            read(all.frames.data(), frames.get(), all.frames.size());
            read(all.output.data(), output.get(), all.output.size());
        };
        /** Submit a graph that must not work, and compare all bytes before and after it. */
        const auto refused = [&](llaminar2::IGPUGraphCapture &graph) {
            Everything before, after;
            Gate was, is;
            ASSERT_NO_FATAL_FAILURE(everything(before));
            ASSERT_NO_FATAL_FAILURE(read(&was, gate.get(), 1));
            ASSERT_TRUE(graph.launch());
            ASSERT_NO_FATAL_FAILURE(everything(after));
            ASSERT_NO_FATAL_FAILURE(read(&is, gate.get(), 1));
            ASSERT_EQ(is.refused, was.refused + 1);
            ASSERT_EQ(is.open, was.open);
            ASSERT_EQ(std::memcmp(&before.state, &after.state, sizeof(State)), 0);
            ASSERT_EQ(std::memcmp(before.frames.data(), after.frames.data(), before.frames.size() * sizeof(float)), 0);
            ASSERT_EQ(std::memcmp(before.output.data(), after.output.data(), before.output.size() * sizeof(float)), 0);
        };

        std::vector<std::vector<float>> wanted; // Attention of every step, in the natural order of frames.
        std::set<Shape> used;
        std::size_t launches = 0;
        for (const unsigned order : {0u, 1u, 2u, 3u})
        {
            SCOPED_TRACE(testing::Message() << "frame order " << order);
            State host;
            startPool(host, order);
            const Gate closed{.generation = order + 1, .step = 0, .open = 0, .accepted = 0, .refused = 0};
            ASSERT_EQ(hipMemcpyAsync(state.get(), &host, sizeof(host), hipMemcpyHostToDevice, stream), hipSuccess);
            ASSERT_EQ(hipMemcpyAsync(gate.get(), &closed, sizeof(closed), hipMemcpyHostToDevice, stream), hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
            Traffic traffic(7);
            for (std::size_t at = 0; at < 400; ++at)
            {
                SCOPED_TRACE(testing::Message() << "step " << at);
                const State before = host;
                const Ingress commands = traffic.next(before);
                apply(host, commands);
                plan(host);
                commit(host);
                host.submitted_appends += static_cast<std::uint32_t>(host.append_count);
                host.submitted_rows += static_cast<std::uint32_t>(host.row_count);
                ASSERT_NO_FATAL_FAILURE(traffic.check(before, host));

                ASSERT_EQ(hipMemcpyAsync(ingress.get(), &commands, sizeof(commands), hipMemcpyHostToDevice, stream), hipSuccess);
                ASSERT_TRUE(selector->launch());
                ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
                const Ticket named = *ticket;
                ASSERT_EQ(named.magic, Ticket::kMagic);
                ASSERT_EQ(named.generation, order + 1);
                ASSERT_EQ(named.step, at + 1) << "a ticket names one operation";
                const auto found = std::lower_bound(shapes.begin(), shapes.end(), named.shape);
                ASSERT_TRUE(found != shapes.end() && *found == named.shape) << named.shape.appends << " " << named.shape.rows;
                const auto index = static_cast<std::size_t>(found - shapes.begin());
                const bool probe = at % 25 == 0;
                if (probe)
                {
                    ASSERT_NO_FATAL_FAILURE(refused(*steps[(index + 1 + at % 300) % steps.size()])) << "another graph";
                    ASSERT_NO_FATAL_FAILURE(refused(*selector)) << "a planned step has to run first";
                }
                ASSERT_TRUE(steps[index]->launch());
                launches += 2;
                used.insert(named.shape);
                if (probe) { ASSERT_NO_FATAL_FAILURE(refused(*steps[index])) << "the same graph again"; }

                State device;
                std::vector<float> bytes(static_cast<std::size_t>(kRowTasks) * kWidth), rows;
                ASSERT_NO_FATAL_FAILURE(read(&device, state.get(), 1));
                ASSERT_NO_FATAL_FAILURE(read(bytes.data(), output.get(), bytes.size()));
                ASSERT_EQ(device.submitted_appends, host.submitted_appends);
                ASSERT_EQ(device.submitted_rows, host.submitted_rows);
                ASSERT_EQ(std::memcmp(&device, &host, sizeof(host)), 0);
                for (int task = 0; task < host.row_count; ++task)
                {
                    const auto from = bytes.begin() + host.row_tasks[task].output * kWidth;
                    rows.insert(rows.end(), from, from + kWidth);
                }
                for (const float value : rows) ASSERT_TRUE(std::isfinite(value));
                if (!order) { wanted.push_back(std::move(rows)); continue; }
                ASSERT_EQ(rows.size(), wanted.at(at).size());
                ASSERT_EQ(std::memcmp(rows.data(), wanted[at].data(), rows.size() * sizeof(float)), 0);
            }
            EXPECT_GT(traffic.held, 0);
            EXPECT_GT(traffic.waited, 0);
            EXPECT_GT(traffic.empty, 0);
            EXPECT_GT(traffic.deferred, 0);
        }
        std::cout << "retained graphs " << steps.size() + 1 << " with " << nodes << " nodes and " << resident
                  << " resident bytes; shapes used " << used.size() << "; launches " << launches << " for 1600 steps\n";
    });
}

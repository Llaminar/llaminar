/**
 * @file Test__NativeCollectiveStart.cpp
 * @brief Memory of the native collective library in real starts of a runner on two CUDA cards.
 *
 * NCCL allocates outside the arena. A card without room must be refused before NCCL allocates anything, and a runner that
 * starts must have what NCCL holds in its plan, also when it reuses the model of an earlier runner. A reset of the cards ends the count.
 */
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

#include "collective/ILocalTPContext.h"
#include "collective/NativeCollectiveProcessMemory.h"
#include "collective/NativeCollectiveQualifiedLimits.h"
#include "execution/runner/IOrchestrationRunner.h"
#include "execution/runner/ModelContextRetirement.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "utils/TestOrchestrationHelper.h"
#include "utils/TinyModelGGUF.h"

using namespace llaminar2;
using namespace llaminar2::test;

namespace
{
constexpr std::size_t kMiB = std::size_t{1} << 20;

/** @brief A tiny model on disk for as long as the test runs. */
struct TinyModelFile
{
    TinyModelFile()
    {
        char pattern[] = "/tmp/llaminar-collective-XXXXXX";
        if (!::mkdtemp(pattern)) throw std::runtime_error("mkdtemp failed");
        directory = pattern;
        writeTinyDeepSeekV4(path());
    }
    ~TinyModelFile() { std::filesystem::remove_all(directory); }
    std::string path() const { return directory + "/model.gguf"; }
    std::string directory;
};

OrchestrationConfig onTwoCards(const std::string &model)
{
    OrchestrationConfig config;
    config.model_path = model;
    config.max_seq_len = 256;
    config.tp_degree = 2;
    config.tp_scope = TPScope::RANK_LOCAL;
    config.tp_devices = {GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)};
    config.default_backend = CollectiveBackendType::NCCL;
    config.mtp.enabled = false;
    config.prefix_cache.enabled = false;
    return config;
}

/** @brief The plan of @p runner covers what the library holds now, on both cards. */
void expectPlanned(const IOrchestrationRunner &runner)
{
    std::map<int, std::size_t> planned;
    for (const auto &card : runner.executionPlan().runtime.native_collective_memory) planned[card.device.ordinal] = card.bytes;
    for (const int card : {0, 1})
    {
        SCOPED_TRACE(card);
        const auto device = DeviceId::cuda(card);
        const auto held = NativeCollectiveProcessMemory::heldBytes(device);
        EXPECT_GT(held, 100 * kMiB);
        EXPECT_LE(held, nativeCollectiveUpperBytes(DeviceType::CUDA, 1, false, true).value());
        EXPECT_EQ(planned[card], held) << "nothing was held at the first reading of this process";
        const auto *bom = runner.physicalMemoryAuthority()->admission()->plan().find({0, device});
        ASSERT_NE(bom, nullptr);
        EXPECT_GE(bom->bytes(PhysicalMemoryOwner::LocalCollective), planned[card]);
    }
}
}

TEST(Test__NativeCollectiveStart, RefusedNormalRetainedAndAfterReset_CUDA2)
{
    const TinyModelFile model;

    // Less than the bound: refused with the reason, and NCCL never allocated.
    auto tight = onTwoCards(model.path());
    tight.max_gpu_memory_mb = 512;
    {
        auto runner = TestOrchestrationHelper::create(tight);
        ASSERT_NE(runner, nullptr);
        EXPECT_FALSE(runner->initialize());
        EXPECT_NE(runner->lastError().find("Native collective setup"), std::string::npos) << runner->lastError();
        for (const int card : {0, 1}) EXPECT_EQ(NativeCollectiveProcessMemory::heldBytes(DeviceId::cuda(card)), 0u);
    }

    const std::vector<int32_t> prompt{3, 5, 7, 11, 13, 17, 19, 23};
    SamplingParams greedy;
    greedy.temperature = 0.0f;
    std::optional<ModelContextReuseContract> reuse;
    std::vector<int32_t> answer;
    {
        auto runner = TestOrchestrationHelper::create(onTwoCards(model.path()));
        ASSERT_NE(runner, nullptr);
        ASSERT_TRUE(runner->initialize()) << runner->lastError();
        expectPlanned(*runner);
        answer = runner->generate(prompt, 8, greedy).tokens;
        EXPECT_FALSE(answer.empty());
        reuse = runner->modelContextReuseContract();
        ASSERT_TRUE(reuse);
        runner->shutdown();
    }
    {
        auto runner = TestOrchestrationHelper::create(onTwoCards(model.path()), std::move(*reuse));
        ASSERT_NE(runner, nullptr);
        ASSERT_TRUE(runner->initialize()) << runner->lastError();
        expectPlanned(*runner);
        EXPECT_EQ(runner->generate(prompt, 8, greedy).tokens, answer);
        reuse = runner->modelContextReuseContract();
        ASSERT_TRUE(reuse);
        runner->shutdown();
    }

    // The last owner of the model resets both cards. A communicator after that takes everything again, as the first one did.
    // A second independent runner is no test for this: a process adopts one source authority only.
    const std::map<int, std::size_t> before{{0, NativeCollectiveProcessMemory::heldBytes(DeviceId::cuda(0))},
                                            {1, NativeCollectiveProcessMemory::heldBytes(DeviceId::cuda(1))}};
    EXPECT_EQ(retireExclusiveModelContextReuseContract(*reuse).retiredDeviceCount(), 2u);
    for (const int card : {0, 1}) EXPECT_EQ(NativeCollectiveProcessMemory::heldBytes(DeviceId::cuda(card)), 0u);
    const auto devices = std::vector{GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)};
    const auto again = createLocalTPContext(devices, {}, CollectiveBackendType::NCCL);
    ASSERT_NE(again, nullptr);
    for (const int card : {0, 1})
    {
        SCOPED_TRACE(card);
        const auto held = NativeCollectiveProcessMemory::heldBytes(DeviceId::cuda(card));
        EXPECT_GT(before.at(card), 0u) << "the library kept a part for the process";
        EXPECT_GT(held, nativeCollectiveUpperBytes(DeviceType::CUDA, 1, true).value()) << "more than a further communicator takes";
        EXPECT_LE(held, nativeCollectiveUpperBytes(DeviceType::CUDA, 1, false, true).value());
    }
}

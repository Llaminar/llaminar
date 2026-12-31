/**
 * @file Test__DeepSeekV41Engine.cpp
 * @brief The tiny DeepSeek-V4.1 model through the production loader, planner, runner, graph and executor.
 *
 * The model file comes from scripts/deepseek41/write_tiny_model_gguf.py, the expected logits from the Python reference
 * (make_tiny_model_golden.py). Both use the weights of tiny_model.py.
 */
#include "backends/BackendManager.h"
#include "execution/runner/IOrchestrationRunner.h"
#include "interfaces/IModelContext.h"
#include "loaders/HostImmutableRowProvider.h"
#include "utils/TestOrchestrationHelper.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

using namespace llaminar2;
using namespace llaminar2::test;

namespace
{
#include "../../../unit/models/deepseek41/fixtures/deepseek41_tiny_model_golden.inc"

constexpr int kVocab = 50, kContext = 64, kChecked = static_cast<int>(std::size(kLogits)) / kVocab;
using Logits = std::vector<float>;

std::vector<std::int32_t> prompt(int length) { return {kTokens, kTokens + length}; }

std::unique_ptr<IOrchestrationRunner> makeRunner(const std::string &model, const std::function<void(OrchestrationConfig &)> &adjust = {})
{
    if (!hasCPUBackend()) initCPUBackend(0);
    auto config = TestOrchestrationHelper::buildSimpleConfig(model, DeviceId::cpu(), kContext);
    config.prefix_cache.enabled = false;
    if (adjust) adjust(config);
    auto runner = TestOrchestrationHelper::create(config);
    if (!runner || !runner->initialize()) throw std::runtime_error(runner ? runner->lastError() : "no runner");
    return runner;
}

Logits prefill(IOrchestrationRunner &runner, const std::vector<std::int32_t> &tokens)
{
    runner.clearCache();
    if (!runner.prefill(tokens)) throw std::runtime_error(runner.lastError());
    const float *logits = runner.lastLogits();
    if (!logits) throw std::runtime_error("no logits");
    return {logits, logits + kVocab};
}
} // namespace

TEST(DeepSeekV41Engine, MatchesTheReferenceDecoder)
{
    const auto runner = makeRunner(DEEPSEEK41_TINY_MODEL);
    float worst = 0;
    for (int length = 1; length <= kChecked; ++length)
    {
        const auto logits = prefill(*runner, prompt(length));
        for (int v = 0; v < kVocab; ++v)
        {
            ASSERT_TRUE(std::isfinite(logits[v])) << "prompt " << length;
            worst = std::max(worst, std::abs(logits[v] - kLogits[(length - 1) * kVocab + v]));
        }
    }
    RecordProperty("worst", std::to_string(worst));
    EXPECT_LT(worst, 2e-4f);
}

/** @brief The table that the plan admitted is the one the graph reads, in RAM or mapped, with the same values. */
TEST(DeepSeekV41Engine, EngramTableLivesWhereItWasAdmitted)
{
    const auto run = [](ImmutableRowStoragePreference requested, ImmutableRowStorage expected) {
        const auto runner = makeRunner(DEEPSEEK41_TINY_MODEL, [&](auto &config) { config.ngram_table_policy.storage = requested; });
        const auto *context = runner->modelContextForDiagnostics();
        if (!context || !context->hostImmutableRowProvider()) throw std::runtime_error("the engine holds no Engram table");
        EXPECT_EQ(context->hostImmutableRowProvider()->wholeStorage(), expected);
        return prefill(*runner, prompt(9));
    };
    EXPECT_EQ(run(ImmutableRowStoragePreference::Automatic, ImmutableRowStorage::RAM),
              run(ImmutableRowStoragePreference::MemoryMapped, ImmutableRowStorage::MemoryMapped));
}

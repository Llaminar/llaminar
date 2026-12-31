/**
 * @file DeepSeekV41EngineTrace.h
 * @brief Test access to a DeepSeek-V4.1 runner: feed prompt rows, move request state from one participant to another, and record what
 * every stage computed.
 *
 * None of this is reachable from a configuration, the command line or the environment.
 */
#pragma once

#include "execution/compute_stages/stages/deepseek41/DeepSeekV41StageOperands.h"
#include "execution/local_execution/orchestrators/DeviceGraphOrchestrator.h"
#include "execution/runner/OrchestrationRunner.h"
#include "kernels/IKVCache.h"
#include "memory/BufferArena.h"
#include "models/deepseek41/DeepSeekV41BufferLayout.h"
#include "tensors/Tensors.h"

#include <cuda_runtime.h>

#include <array>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace llaminar2
{
class OrchestrationRunnerResolvedAdmissionTestAccess
{
public:
    static IInferenceRunner &inference(IOrchestrationRunner &runner) { return *dynamic_cast<OrchestrationRunner &>(runner).runner_; }
    /** @brief Compute more prompt rows of the running request; the logits of the last one are read next. */
    static void rows(IOrchestrationRunner &runner, const std::int32_t *tokens, int count)
    {
        if (!dynamic_cast<OrchestrationRunner &>(runner).forwardPrefillTokens(tokens, count, "test rows")) throw std::runtime_error(runner.lastError());
    }
};

/** @brief Everything that a DeepSeek-V4.1 request keeps between two forwards. */
struct DeepSeekV41RequestState
{
    int frontier = 0;
    std::map<BufferId, std::vector<std::uint8_t>> banks;
};
struct DeviceGraphOrchestratorModelStateTestAccess
{
    static constexpr std::array kBanks{BufferId::DSV41_RING, BufferId::DSV41_KV_POOL, BufferId::DSV41_INDEX_POOL, BufferId::DSV41_CARRY_KV, BufferId::DSV41_CARRY_SCORE,
                                       BufferId::DSV41_TOKEN_HISTORY};
    static void check(cudaError_t status)
    {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
    static DeviceGraphOrchestrator &of(IOrchestrationRunner &runner)
    {
        return dynamic_cast<DeviceGraphOrchestrator &>(OrchestrationRunnerResolvedAdmissionTestAccess::inference(runner));
    }
    static DeepSeekV41RequestState take(IOrchestrationRunner &runner, int frontier)
    {
        auto &o = of(runner);
        DeepSeekV41RequestState state{.frontier = frontier};
        for (const auto id : kBanks)
        {
            auto &tensor = dynamic_cast<TensorBase &>(*o.arena_->getTensor(id));
            auto &bytes = state.banks[id];
            bytes.resize(tensor.size_bytes());
            if (o.state_.device_id.is_cpu()) std::memcpy(bytes.data(), tensor.raw_data(), bytes.size());
            else check(cudaMemcpy(bytes.data(), tensor.gpu_data_ptr(), bytes.size(), cudaMemcpyDeviceToHost));
        }
        return state;
    }
    /** @brief Blocks that every sized launch of the last chunk graph had, in graph order; 0 for one that did not run. Waits for the card. */
    static std::vector<std::int32_t> chunkWords(IOrchestrationRunner &runner)
    {
        auto &tensor = dynamic_cast<TensorBase &>(*of(runner).arena_->getTensor(BufferId::DSV41_CHUNK_WORDS));
        std::vector<std::int32_t> words(tensor.numel());
        check(cudaMemcpy(words.data(), tensor.gpu_data_ptr(), words.size() * 4, cudaMemcpyDeviceToHost));
        words.erase(words.begin(), words.begin() + DeepSeekV41ChunkWords::kBlocks);
        return words;
    }
    /** @brief Put a state into the running request of a GPU runner; the next row continues behind it. */
    static void put(IOrchestrationRunner &runner, const DeepSeekV41RequestState &state)
    {
        auto &o = of(runner);
        static cudaStream_t stream = [] { cudaStream_t s = nullptr; check(cudaStreamCreate(&s)); return s; }();
        for (const auto id : kBanks)
        {
            auto &tensor = dynamic_cast<TensorBase &>(*o.arena_->getTensor(id));
            const auto &bytes = state.banks.at(id);
            if (bytes.size() != tensor.size_bytes()) throw std::runtime_error("the participants keep banks of different sizes");
            check(cudaMemcpy(tensor.gpu_data_ptr(), bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
        }
        if (!o.state_.kv_cache->importModelStateFrontier(0, state.frontier, stream)) throw std::runtime_error("the cache rejected the imported frontier");
        check(cudaStreamSynchronize(stream));
        o.state_.positions[0] = state.frontier;
        o.state_.sequence_lengths[0] = state.frontier;
    }
};
} // namespace llaminar2

namespace llaminar2::test
{
/**
 * @brief The last value of every operand of every V4.1 stage, by "stage/operand". GPU values are copied inside the captured graphs.
 * @details The decode graph and the chunk graphs name their stages alike, so a card has a value for each extent that a graph gave an operand.
 */
class DeepSeekV41LaunchTrace
{
public:
    struct Value { std::size_t rows, columns; bool written; std::vector<float> host; void *device = nullptr; };
    explicit DeepSeekV41LaunchTrace(int modelLayers) : layers(modelLayers)
    {
        DeepSeekV41LaunchObserver::observer_ = [this](const DeepSeekV41LaunchObservation &o) {
            if (!o.valid) return;
            // The stream stages of the CPU carry no layer in their name, but each runs once per layer and forward.
            const bool stream_stage = !o.stream && o.stage.find("_FFN") != std::string::npos;
            if (stream_stage && std::string(o.operand) == "streams") ++passes[o.stage];
            const auto key = (stream_stage ? o.stage + "_L" + std::to_string((passes[o.stage] - 1) % layers) : o.stage) + "/" + o.operand;
            const auto count = o.rows * o.columns;
            if (!values.contains(key)) order.push_back(key);
            auto &sizes = values[key];
            if (!o.stream) sizes.clear(); // The CPU runs one graph at a time; an old extent is an old value.
            auto &v = sizes[count];
            if (v.host.size() != count)
            {
                v = {o.rows, o.columns, o.written, std::vector<float>(count), nullptr};
                if (o.stream && cudaMalloc(&v.device, count * 4) != cudaSuccess) throw std::runtime_error("trace memory");
            }
            if (!o.stream) std::memcpy(v.host.data(), o.address, count * 4);
            else if (cudaMemcpyAsync(v.device, o.address, count * 4, cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(o.stream)) != cudaSuccess) throw std::runtime_error("trace copy");
        };
    }
    ~DeepSeekV41LaunchTrace() { DeepSeekV41LaunchObserver::observer_ = {}; }
    void download()
    {
        for (auto &[key, sizes] : values)
            for (auto &[count, v] : sizes)
                if (v.device && cudaMemcpy(v.host.data(), v.device, v.host.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) throw std::runtime_error("trace download");
    }
    /** @brief Value of the chunk graphs, which have the largest extents, or of the decode graph. */
    const Value &of(const std::string &key, bool chunk) const { return chunk ? values.at(key).rbegin()->second : values.at(key).begin()->second; }
    const int layers;
    std::vector<std::string> order;
    std::map<std::string, std::map<std::size_t, Value>> values;
    std::map<std::string, int> passes;
};
} // namespace llaminar2::test

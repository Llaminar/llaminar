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
#include "execution/local_execution/orchestrators/RankOrchestrator.h"
#include "execution/moe/MoEOverlayActivationPacketABI.h"
#include "execution/moe/MoERuntimeTable.h"
#include "execution/runner/OrchestrationRunner.h"
#include "kernels/IKVCache.h"
#include "memory/BufferArena.h"
#include "models/deepseek41/DeepSeekV41BufferLayout.h"
#include "tensors/Tensors.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace llaminar2
{
class OrchestrationRunnerResolvedAdmissionTestAccess
{
public:
    static IInferenceRunner &inference(IOrchestrationRunner &runner) { return *dynamic_cast<OrchestrationRunner &>(runner).runner_; }
    static std::shared_ptr<PhysicalMemoryAuthority> memory(IOrchestrationRunner &runner) { return dynamic_cast<OrchestrationRunner &>(runner).physicalMemoryAuthority(); }
    /** @return Parts of the n-gram table that @p rank maps from the memory of other ranks, minus those that it lends. */
    static std::ptrdiff_t borrowedTableBytes(IOrchestrationRunner &runner, int rank)
    {
        std::ptrdiff_t sum = 0;
        if (const auto &admission = dynamic_cast<OrchestrationRunner &>(runner).moe_expert_overlay_memory_admission_)
            for (const auto &placement : admission->ngram_table_placements)
                for (const auto &part : placement->hostPlacement().lentParts())
                {
                    if (placement->worldRank() == rank) sum += static_cast<std::ptrdiff_t>(part.bytes);
                    if (part.world_rank == rank) sum -= static_cast<std::ptrdiff_t>(part.bytes);
                }
        return sum;
    }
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
    /** @return The participant that computes the dense layers; the first card when there are several. */
    static DeviceGraphOrchestrator &of(IOrchestrationRunner &runner)
    {
        auto &inference = OrchestrationRunnerResolvedAdmissionTestAccess::inference(runner);
        if (auto *const rank = dynamic_cast<RankOrchestrator *>(&inference)) return dynamic_cast<DeviceGraphOrchestrator &>(*rank->deviceRunner(0));
        return dynamic_cast<DeviceGraphOrchestrator &>(inference);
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
        return {words.begin() + DeepSeekV41ChunkWords::kBlocks, words.begin() + DeepSeekV41ChunkWords::kWords};
    }
    struct GridRecords
    {
        std::vector<std::array<std::uint64_t, deepseek41::GridTimes::kWords>> times; ///< deepseek41::GridTimes in the order of the grids.
        std::vector<std::uint32_t> routes;                                         ///< [decode or prefill, layers, experts].
    };
    /** @brief Take what the grids of a card recorded under LLAMINAR_DEEPSEEK41_GRID_RECORDS, and clear it. Empty for a card that does not exist. */
    static GridRecords takeGridRecords(IOrchestrationRunner &runner, int card, std::size_t experts)
    {
        auto &inference = OrchestrationRunnerResolvedAdmissionTestAccess::inference(runner);
        auto *const rank = dynamic_cast<RankOrchestrator *>(&inference);
        if (!rank && card) return {};
        auto &owner = rank ? dynamic_cast<DeviceGraphOrchestrator &>(*rank->deviceRunner(card)) : of(runner);
        auto &tensor = dynamic_cast<TensorBase &>(*owner.arena_->getTensor(BufferId::DSV41_CHUNK_WORDS));
        auto *const device = static_cast<std::int32_t *>(tensor.gpu_data_ptr()) + DeepSeekV41ChunkWords::kWords;
        const auto bytes = (tensor.numel() - DeepSeekV41ChunkWords::kWords) * 4;
        std::size_t layers = 1;
        while (DeepSeekV41ChunkWords::rootWords(layers, experts, true) < tensor.numel()) ++layers;
        if (tensor.numel() != DeepSeekV41ChunkWords::rootWords(layers, experts, true)) throw std::logic_error("the records have another geometry");
        GridRecords records;
        records.times.resize(2 * layers + 1);
        records.routes.resize(2 * layers * experts);
        const auto times = records.times.size() * sizeof(records.times[0]);
        check(cudaMemcpy(records.times.data(), device, times, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(records.routes.data(), reinterpret_cast<std::byte *>(device) + times, records.routes.size() * 4, cudaMemcpyDeviceToHost));
        const std::vector<std::uint8_t> zero(bytes);
        check(cudaMemcpy(device, zero.data(), bytes, cudaMemcpyHostToDevice));
        return records;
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
 * Keys of a second card start with "card1:". Its grids store into the bank of the first card while that runs on, so a value that came from the
 * other card is settled only as an operand that a grid reads: the slots of a layer as "route_outputs" of the next grid.
 */
class DeepSeekV41LaunchTrace
{
public:
    struct Value { std::size_t rows, columns; bool written; std::vector<float> host; void *device = nullptr; };
    /** @brief What is recorded: the value of every operand, only the addresses of the gains, or the time at which every stage has ended. */
    enum class Keep { Values, Gains, Times };
    explicit DeepSeekV41LaunchTrace(int modelLayers, Keep keep = Keep::Values) : layers(modelLayers)
    {
        DeepSeekV41LaunchObserver::observer_ = [this, keep](const DeepSeekV41LaunchObservation &o) {
            if (!o.valid || std::string_view(o.operand).ends_with("of_the_other_card")) return;
            const std::lock_guard lock(mutex); // Every card records its graphs in a thread of its own.
            const std::string card = o.device.is_gpu() && o.device.ordinal > 0 ? "card" + std::to_string(o.device.ordinal) + ":" : "";
            // The stream stages of the CPU carry no layer in their name, but each runs once per layer and forward.
            const bool stream_stage = !o.stream && o.stage.find("_FFN") != std::string::npos;
            if (stream_stage && std::string(o.operand) == "streams") ++passes[o.stage];
            using Kind = DeepSeekV41LaunchObservation::Kind;
            if (o.kind == Kind::Borrowed)
            {
                borrowed[card + o.stage + "/" + o.operand] = o.address;
                records[o.operand].insert(o.address);
                return;
            }
            if (o.kind == Kind::Gain)
            {
                auto &known = gains[card + o.stage];
                const Gain gain{static_cast<const float *>(o.address), o.columns};
                if (std::ranges::find(known, gain.address, &Gain::address) == known.end()) known.push_back(gain);
                return;
            }
            if (keep == Keep::Gains) return;
            if (keep == Keep::Times)
            {
                // One host node behind every stage of a captured graph. It costs some microseconds, so the sum is not the time without it.
                if (std::exchange(last[o.stream], card + o.stage) == card + o.stage) return;
                auto *const mark = &marks.emplace_back(this, card + o.stage);
                if (cudaLaunchHostFunc(static_cast<cudaStream_t>(o.stream), [](void *data) {
                        auto &m = *static_cast<Mark *>(data);
                        const auto now = std::chrono::steady_clock::now();
                        const std::lock_guard running(m.trace->mutex);
                        m.trace->times.emplace_back(m.stage, now);
                    }, mark) != cudaSuccess) throw std::runtime_error("trace time");
                return;
            }
            const auto key = card + (stream_stage ? o.stage + "_L" + std::to_string((passes[o.stage] - 1) % layers) : o.stage) + "/" + o.operand;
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
    struct Gain { const float *address; std::size_t elements; };
    struct Mark { DeepSeekV41LaunchTrace *trace; std::string stage; };
    /** @return Experts that card @p card computes in @p layer, from the placement table on that card. */
    std::vector<int> expertsOn(int card, int layer)
    {
        const auto key = (card ? "card" + std::to_string(card) + ":" : "") + "deepseek41_post_grid_L" + std::to_string(layer) + "/expert placement";
        std::vector<DeviceMoELayerRuntime> table(1);
        if (cudaMemcpy(table.data(), borrowed.at(key), sizeof(DeviceMoELayerRuntime), cudaMemcpyDeviceToHost) != cudaSuccess) throw std::runtime_error("placement table");
        const auto &bank = table[0].banks[table[0].active_bank];
        std::vector<int> mine;
        for (std::uint32_t e = 0; e < bank.expert_count; ++e)
            if (bank.local_compute_mask[e]) mine.push_back(static_cast<int>(e));
        return mine;
    }
    /** @return Outputs that the CPU of this rank returned in the last run of every post grid that ran. */
    std::uint64_t outputsOfOwnCPU() const
    {
        return total<MoEOverlayCanonicalRouteTicketControl>("outputs of the CPU of this rank", [](const auto &ticket) { return ticket.consumed_sequence ? ticket.live_entry_count : 0; });
    }
    /** @return Routes that the last graph sent to the CPU of another rank; its grids only accept as many outputs. */
    std::uint64_t outputsOfOtherCPU() const
    {
        return total<MoEOverlayActivationDeviceEpochGrant>("progress of a lane", [](const auto &grant) { return grant.published_live_entries; });
    }
    const int layers;
    std::mutex mutex;
    std::map<std::string, const void *> borrowed; ///< Values of other owners by "stage/name", such as "expert placement".
    std::map<std::string, std::set<const void *>> records; ///< The same by name alone, of every graph; the graphs of a layer have tickets of their own.
    std::deque<Mark> marks;
    std::map<void *, std::string> last;
    std::vector<std::pair<std::string, std::chrono::steady_clock::time_point>> times; ///< Ends of stages, in the order in which they ran.
    std::map<std::string, std::vector<Gain>> gains; ///< FP32 weights by stage, in the order of their declaration.
    std::vector<std::string> order;
    std::map<std::string, std::map<std::size_t, Value>> values;
    std::map<std::string, int> passes;

private:
    template <class T, class Count> std::uint64_t total(const std::string &name, Count count) const
    {
        std::uint64_t sum = 0;
        if (!records.contains(name)) return 0;
        for (const auto *const address : records.at(name))
        {
            T record;
            if (cudaMemcpy(&record, address, sizeof(T), cudaMemcpyDefault) != cudaSuccess) throw std::runtime_error(name);
            sum += count(record);
        }
        return sum;
    }
};
} // namespace llaminar2::test

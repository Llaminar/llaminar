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
#include "execution/moe/DecodeExpertHistogram.h"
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
/** @brief Rows that took each expert, by [decode, prefill][layer][expert]. */
using DeepSeekV41RouteCounts = std::array<std::vector<std::vector<std::uint64_t>>, 2>;

class OrchestrationRunnerResolvedAdmissionTestAccess
{
public:
    /** @brief Take the routes that `--moe-residency-maintenance observe` has counted since the last call. Empty when nothing observes. */
    static DeepSeekV41RouteCounts takeRoutes(IOrchestrationRunner &runner)
    {
        DeepSeekV41RouteCounts counts;
        const auto &histogram = dynamic_cast<OrchestrationRunner &>(runner).moe_expert_overlay_decode_histogram_;
        if (!histogram) return counts;
        if (!histogram->syncRuntimeHistograms()) throw std::runtime_error("the counted routes cannot be read");
        for (const auto phase : {ExpertHistogramSource::DecodeToken, ExpertHistogramSource::PrefillChunk})
            for (int layer = 0; layer < histogram->config().num_layers; ++layer)
                counts[phase == ExpertHistogramSource::PrefillChunk].push_back(histogram->layerHistogram(phase, layer));
        histogram->resetWindow();
        return counts;
    }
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
    static const DeepSeekV41Config &model(IOrchestrationRunner &runner) { return *of(runner).graph_builder_->config().deepseek_v41; }
    /**
     * @return The current row of logits as the sampler finds it: the columns of every card in turn. Waits for the cards.
     * @details The host copy of several cards is made behind a forward only. A prompt that is saved as a whole runs none, and no host copy of it exists.
     */
    static std::vector<float> cardLogits(IOrchestrationRunner &runner, int vocab)
    {
        std::vector<float> row;
        auto *const rank = dynamic_cast<RankOrchestrator *>(&OrchestrationRunnerResolvedAdmissionTestAccess::inference(runner));
        for (int card = 0; row.size() < static_cast<std::size_t>(vocab); ++card)
        {
            auto &o = rank ? dynamic_cast<DeviceGraphOrchestrator &>(*rank->deviceRunner(card)) : of(runner);
            auto &tensor = o.activeMainLogitsAreColumnParallel() ? *o.state_.logits_local : *o.state_.logits;
            const auto columns = tensor.shape().back(), at = row.size();
            if (at + columns > static_cast<std::size_t>(vocab)) throw std::runtime_error("the cards hold more columns than the vocabulary");
            row.resize(at + columns);
            check(cudaSetDevice(o.state_.device_id.cuda_ordinal()));
            check(cudaDeviceSynchronize());
            check(cudaMemcpy(row.data() + at, tensor.gpu_data_ptr(), columns * 4, cudaMemcpyDeviceToHost));
        }
        return row;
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
    /** @brief deepseek41::GridTimes in the order of the grids. */
    using GridRecords = std::vector<std::array<std::uint64_t, deepseek41::GridTimes::kWords>>;
    /** @brief Take the times that the grids of a card recorded under LLAMINAR_DEEPSEEK41_GRID_RECORDS, and clear them. Empty for a card that does not exist. */
    static GridRecords takeGridRecords(IOrchestrationRunner &runner, int card)
    {
        auto &inference = OrchestrationRunnerResolvedAdmissionTestAccess::inference(runner);
        auto *const rank = dynamic_cast<RankOrchestrator *>(&inference);
        if (!rank && card) return {};
        auto &owner = rank ? dynamic_cast<DeviceGraphOrchestrator &>(*rank->deviceRunner(card)) : of(runner);
        auto &tensor = dynamic_cast<TensorBase &>(*owner.arena_->getTensor(BufferId::DSV41_CHUNK_WORDS));
        auto *const device = static_cast<std::int32_t *>(tensor.gpu_data_ptr()) + DeepSeekV41ChunkWords::kWords;
        const auto bytes = (tensor.numel() - DeepSeekV41ChunkWords::kWords) * 4;
        std::size_t layers = 1;
        while (DeepSeekV41ChunkWords::rootWords(layers, true) < tensor.numel()) ++layers;
        if (tensor.numel() != DeepSeekV41ChunkWords::rootWords(layers, true)) throw std::logic_error("the records have another geometry");
        GridRecords records(2 * layers + 1);
        check(cudaMemcpy(records.data(), device, bytes, cudaMemcpyDeviceToHost));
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
    /**
     * @brief What is recorded: the value of every operand, only the addresses of the gains, the time at which every stage has ended, or how
     * many rows took each expert. The last one reads the route ids behind every run of every post grid and then marks them as read.
     */
    enum class Keep { Values, Gains, Times, Routes };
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
            if (keep == Keep::Routes)
            {
                if (std::string_view(o.operand) != "route_ids" || !o.written) return;
                auto &probe = probes.emplace_back();
                probe.owner = this;
                probe.size = o.rows * o.columns;
                probe.target = {static_cast<std::size_t>(o.device.ordinal), o.rows > 1, static_cast<std::size_t>(std::stoi(o.stage.substr(o.stage.rfind('L') + 1)))};
                const auto stream = static_cast<cudaStream_t>(o.stream);
                // Rows outside the live part of a chunk keep the mark, which is no number.
                if (cudaMallocHost(&probe.ids, probe.size * 4) != cudaSuccess || cudaMemcpyAsync(probe.ids, o.address, probe.size * 4, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                    cudaLaunchHostFunc(stream, [](void *data) { static_cast<RouteProbe *>(data)->count(); }, &probe) != cudaSuccess ||
                    cudaMemsetAsync(const_cast<void *>(o.address), 0xff, probe.size * 4, stream) != cudaSuccess) throw std::runtime_error("trace routes");
                return;
            }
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
    /** @brief Host copy of the route ids of one captured post grid. */
    struct RouteProbe
    {
        DeepSeekV41LaunchTrace *owner = nullptr;
        float *ids = nullptr;
        std::size_t size = 0;
        struct { std::size_t card; bool prefill; std::size_t layer; } target{};
        void count() const
        {
            const std::lock_guard lock(owner->mutex);
            auto &layers = owner->routes[target.card][target.prefill];
            if (layers.size() <= target.layer) layers.resize(target.layer + 1);
            for (std::size_t i = 0; i < size; ++i)
            {
                if (!(ids[i] >= 0)) continue;
                const auto expert = static_cast<std::size_t>(ids[i]);
                if (layers[target.layer].size() <= expert) layers[target.layer].resize(expert + 1);
                ++layers[target.layer][expert];
            }
        }
    };
    /** @brief Take the routes that the grids of @p card chose since the last call, filled up to @p experts. The caller has waited for the card. */
    DeepSeekV41RouteCounts takeRoutes(int card, std::size_t experts)
    {
        const std::lock_guard lock(mutex);
        auto counts = std::exchange(routes[static_cast<std::size_t>(card)], {});
        for (auto &phase : counts)
        {
            phase.resize(static_cast<std::size_t>(layers));
            for (auto &layer : phase) layer.resize(experts);
        }
        return counts;
    }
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
    std::deque<RouteProbe> probes;
    std::array<DeepSeekV41RouteCounts, 2> routes; ///< By card.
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

/**
 * @file DeepSeekV4VerifierBankGraph.h
 * @brief Participant-local bank producer fragment for one grouped target layer.
 *
 * The target supplies its original normalized activation, QAT key producer,
 * and original committed bank declarations. The fragment reuses the admitted
 * pending layout and the frozen original weights; it neither allocates a
 * replacement cache nor publishes a new frontier. Its explicit completion
 * edges are consumed by the grouped indexer, attention and prefix publisher.
 */
#pragma once

#include "DeepSeekV4AuxiliaryState.h"
#include "DeepSeekV4BufferId.h"
#include "DeepSeekV4Config.h"
#include "DeepSeekV4VerifierCarryProjection.h"
#include "DeepSeekV4Weights.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4VerifierBankStage.h"
#include "execution/local_execution/graph/ComputeGraph.h"

#include <cmath>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace llaminar2::deepseek4
{
/** @brief Original attention producers; both graph edges stay on the original participant. */
struct DeepSeekV4VerifierBankInputs
{
    BufferId normalized;             ///< Original normalized FP32 row root, without a byte offset.
    std::string normalizedReady;     ///< Producer of the exact verifier input row prefix.
    FloatBinding currentKey;  ///< Original QAT (not yet packed) per-row keys.
    std::string keyReady;            ///< Producer that last modifies the QAT key view.
};

/** @brief Prepared query operands; the verifier never repeats projection or QAT arithmetic. */
struct DeepSeekV4VerifierQueryInputs
{
    /** @brief CSA-only query and score projection receipts. */
    struct Indexer
    {
        FloatBinding query, weights;
        std::string queryReady, weightsReady;
    };
    FloatBinding query, output;
    std::string queryReady;
    std::optional<Indexer> indexer;
};

/** @brief All tentative producer receipts plus the original-shape attention terminal. */
struct DeepSeekV4VerifierBankProducers
{
    std::string raw, attention;
    std::optional<std::string> attentionCompressor, indexerCompressor;
    std::optional<std::string> selection; ///< Index selection of a ratio-4 layer.
    /** @brief Two original projection predecessors of one pending compressor. */
    struct ProjectionEdges { std::string kv, score; };
    std::optional<ProjectionEdges> attentionProjection, indexerProjection;
};

/**
 * @brief Append a complete tentative bank attention fragment, retaining original target state ownership.
 * @param graph Existing participant-local layer DAG, before verifier attention.
 * @param arena Exact admitted tensor identity used by both producer nodes and state owner.
 * @param layout Same checked pending layout used by the accepted-prefix publisher.
 * @param model Authenticated original target configuration.
 * @param modelLayer Layer ordinal in that configuration; distinct from the original global ID.
 * @param participantLayer Layer ordinal in this participant's pending layout.
 * @param original Borrowed layer regions declared by the ordinary target cache owner. With @p decodeRows its banks may be absent: a serving session has none.
 * @param weights Original target compressor roles from its frozen layer binding.
 * @param store Original target, not draft, prepared GEMM owner.
 * @param liveRows Exact fixed child width, including the anchor.
 * @param frontier Borrowed native controller word, ordered by the enclosing graph.
 * @param inputs Original normalized activation and QAT-key graph inputs.
 * @param query Original normalized/rotary query and its graph dependencies.
 * @param decodeRows Present on a CUDA participant whose verifier rows run as ordinary decode rows (DeepSeekV4VerifierDecodeRows.h): the
 *        storage of the committed index keys. Then one stage names the committed state of the layer and no tentative bank stage exists.
 * @return Original-shape attention terminal and pending producer edges, not a durable publication receipt.
 */
[[nodiscard]] inline DeepSeekV4VerifierBankProducers appendDeepSeekV4CPUVerifierBankAttention(
    ComputeGraph &graph, BufferArena &arena, const DeepSeekV4VerifierWorkspace &layout,
    const DeepSeekV4Config &model, int modelLayer, std::size_t participantLayer,
    const DeepSeekV4AuxiliaryState::ReadLayer &original, const DeepSeekV4LayerWeights<const WeightBinding *> &weights,
    PreparedWeightStore &store, int liveRows, NativeIntInput frontier,
    const DeepSeekV4VerifierBankInputs &inputs, const DeepSeekV4VerifierQueryInputs &query,
    std::optional<IndexerStorage> decodeRows = std::nullopt)
{
    using Stage = DeepSeekV4VerifierBankStage;
    using Bank = DeepSeekV4PendingBank;
    const auto device = layout.geometry().device;
    const auto &banks = layout.bankLayout();
    const auto &policy = model.layer(modelLayer);
    const auto require = [](bool ok, const char *why) {
        if (!ok) throw std::invalid_argument(std::string("DeepSeek-V4 verifier bank graph: ") + why);
    };
    require(device.is_cpu() || device.is_cuda(), "verifier bank composer cannot bind a foreign participant");
    const auto requireProducer = [&](const std::string &name) {
        const auto *node = graph.getNode(name);
        require(node && node->device == device, "original operand has no participant-local producer edge");
    };
    requireProducer(inputs.keyReady);
    requireProducer(query.queryReady);
    if (policy.ratio != 0) requireProducer(inputs.normalizedReady);
    require(query.indexer.has_value() == (policy.ratio == 4), "indexer inputs must follow the original attention policy");
    if (query.indexer)
    {
        requireProducer(query.indexer->queryReady);
        requireProducer(query.indexer->weightsReady);
    }
    require(original.layer >= 0 && original.participantLayer == participantLayer && policy.ratio == banks.ratio(participantLayer) && banks.rawWindow() == model.window() &&
            banks.contextLimit() <= model.contextLength() && liveRows > 0 && liveRows <= layout.geometry().maxRows &&
            arena.getTensor(inputs.currentKey.buffer) == inputs.currentKey.tensor &&
            arena.getTensor(query.query.buffer) == query.query.tensor && arena.getTensor(query.output.buffer) == query.output.tensor,
            "original model/input geometry differs from the declared bank family");
    const auto tensor = [&](BufferId id) -> TensorBase & {
        auto *root = dynamic_cast<TensorBase *>(arena.getTensor(id));
        if (!root || root->transferStorageOwner() != root || root->home_device() != device)
            throw std::invalid_argument(std::string("DeepSeek-V4 verifier lost its original arena root ") + deepseek4::bufferIdName(id));
        return *root;
    };
    const auto partial = [&]() -> std::optional<FloatBinding> {
        if (!device.is_cuda()) return std::nullopt;
        constexpr auto id = deepseek4::DSPARK_VERIFY_ATTN_PARTIALS;
        return FloatBinding(tensor(id), id);
    }();
    const auto pendingFloat = [&](Bank bank) {
        const auto slot = layout.pending(participantLayer, bank);
        require(slot.view.capacityRows >= liveRows, "absent or undersized pending projection interval");
        return FloatBinding(tensor(slot.root), slot.root, slot.view.offsetBytes);
    };
    const auto pendingPacked = [&](Bank bank, int bytes) -> std::optional<IntBinding> {
        const auto slot = layout.pending(participantLayer, bank);
        if (!slot.view.capacityRows) return std::nullopt;
        require(slot.view.rowBytes == static_cast<std::size_t>(bytes), "foreign packed pending record stride");
        return IntBinding(tensor(slot.root), slot.root, slot.view.offsetBytes);
    };
    const auto committed = [&]<TensorType T>(const DeepSeekV4AuxiliaryState::ReadBank &bank, BufferId id) {
        auto *root = dynamic_cast<TensorBase *>(arena.getTensor(id));
        require(root && root->transferStorageOwner() == root && bank.buffer == id && bank.tensor == root &&
            (device.is_cuda() ? root->current_device() == device : root->home_device() == device),
            "read lost its original admitted bank or native participant");
        // The binding carries the original coherence identity. Verifier
        // stages consume it only as a read and write different pending roots.
        return ArenaBinding<T>(*root, id, bank.byteOffset);
    };
    const auto carry = [&](const DeepSeekV4AuxiliaryState::ReadBank &bank, BufferId id) {
        return committed.template operator()<TensorType::FP32>(bank, id);
    };
    const auto records = [&](const DeepSeekV4AuxiliaryState::ReadBank &bank, BufferId id) {
        return committed.template operator()<TensorType::INT32>(bank, id);
    };
    const auto pool = [&](Bank bank, int bytes, const DeepSeekV4AuxiliaryState::ReadBank &durable, BufferId id)
        -> std::optional<Stage::PackedPool> {
        const auto pending = pendingPacked(bank, bytes);
        if (!pending) return std::nullopt;
        return Stage::PackedPool{records(durable, id), *pending};
    };
    const auto weight = [&](const WeightBinding *source, std::string suffix) -> const WeightBinding & {
        require(source && source->tensor && source->immutable && source->identity.model_id == store.modelId() &&
                source->identity.layer == original.layer &&
                source->identity.canonical_name == "blk." + std::to_string(original.layer) + "." + suffix,
                "compressor operand is not an immutable original target layer binding");
        return *source;
    };
    struct PendingNode
    {
        std::string name;
        std::vector<std::string> prerequisites;
        std::unique_ptr<IComputeStage> stage;
    };
    // Build and validate every cold-bound view before mutating the DAG. GEMMs
    // sharing prepared scratch are ordered; no compressor path depends on the
    // raw pack, so those participants may execute independently.
    std::vector<PendingNode> nodes;
    nodes.reserve(policy.ratio == 0 ? 2 : policy.ratio == 4 ? 9 : 5);
    const auto prefix = "dspark.target." + std::to_string(original.layer) + ".";
    const Stage::Frame frame{liveRows, banks.contextLimit(), banks.rawWindow(), frontier};
    const PackedKVEntryFormat format{model.headDim(), model.ropeDim()};
    if (decodeRows)
    {
        // The rows write the committed ring, pools and carries themselves. Only the projections of the compressors remain as nodes.
        require(device.is_cuda() && partial.has_value(), "decode rows exist on CUDA only");
        DeepSeekV4VerifierBankProducers out{{}, prefix + "attention", std::nullopt, std::nullopt};
        std::vector<std::string> ready{inputs.keyReady, query.queryReady};
        // A layer without banks belongs to a serving session. Its rows find their state through their seats.
        const auto ofRequest = [&](const auto &bind, const DeepSeekV4AuxiliaryState::ReadBank &bank, BufferId id) {
            return original.ring.tensor ? std::optional{bind(bank, id)} : std::nullopt;
        };
        const auto carryOf = [&](CompressedStream stream, const DeepSeekV4CompressorWeights<const WeightBinding *> &w, std::string previous) {
            const bool indexer = stream == CompressedStream::Indexer;
            const std::string stem = indexer ? "indexer_compressor" : "attn_compressor";
            const auto kv = indexer ? Bank::IndexerKV : Bank::AttentionKV;
            const auto score = indexer ? Bank::IndexerScoreWithAPE : Bank::AttentionScoreWithAPE;
            CompressorGeometry geometry{.ratio = policy.ratio, .headDim = indexer ? model.indexerHeadDim() : model.headDim(),
                .poolRows = banks.contextLimit() / policy.ratio, .stream = stream, .ropeDim = policy.rope.ropeDim};
            if (indexer) geometry.indexerStorage = *decodeRows;
            auto &edges = indexer ? out.indexerProjection : out.attentionProjection;
            edges.emplace(DeepSeekV4VerifierBankProducers::ProjectionEdges{prefix + stem + ".kv", prefix + stem + ".gate"});
            nodes.push_back({edges->kv, {std::move(previous)}, makeDeepSeekV4VerifierCarryProjection(arena, layout, participantLayer, original.layer,
                kv, liveRows, inputs.normalized, weight(w.kv, std::string(verifierCarryProjectionSuffix(kv))), store)});
            nodes.push_back({edges->score, {edges->kv}, makeDeepSeekV4VerifierCarryProjection(arena, layout, participantLayer, original.layer,
                score, liveRows, inputs.normalized, weight(w.gate, std::string(verifierCarryProjectionSuffix(score))), store)});
            ready.push_back(edges->score);
            return Stage::DecodeRows::Carry{geometry, policy.rope, model.normEps(), pendingFloat(kv), pendingFloat(score),
                ImmutableWeightBinding(*weight(w.ape, stem + "_ape.weight").tensor), ImmutableWeightBinding(*weight(w.norm, stem + "_norm.weight").tensor),
                ofRequest(carry, indexer ? original.idxKV : original.compKV, indexer ? deepseek4::DSV4_IDX_RING_KV : deepseek4::DSV4_COMP_RING_KV),
                ofRequest(carry, indexer ? original.idxScore : original.compScore, indexer ? deepseek4::DSV4_IDX_RING_SCORE : deepseek4::DSV4_COMP_RING_SCORE),
                ofRequest(records, indexer ? original.idxPool : original.compPool, indexer ? deepseek4::DSV4_IDX_POOL : deepseek4::DSV4_COMP_POOL)};
        };
        Stage::DecodeRows state{.heads = layout.geometry().heads, .ratio = policy.ratio, .format = format,
            .scale = 1.f / std::sqrt(static_cast<float>(model.headDim())), .rope = policy.rope, .query = query.query, .currentKeys = inputs.currentKey,
            .sinks = ImmutableWeightBinding(*weight(weights.sinks, "attn_sinks.weight").tensor), .ring = ofRequest(records, original.ring, deepseek4::DSV4_RAW_RING),
            .attention = std::nullopt, .indexer = std::nullopt, .index = std::nullopt, .output = query.output, .partial = *partial};
        if (policy.ratio != 0) state.attention = carryOf(CompressedStream::Attention, weights.compressor, inputs.normalizedReady);
        if (policy.ratio == 4)
        {
            state.indexer = carryOf(CompressedStream::Indexer, weights.indexer_compressor, out.attentionProjection->score);
            const auto &idx = *query.indexer;
            require(arena.getTensor(idx.query.buffer) == idx.query.tensor && arena.getTensor(idx.weights.buffer) == idx.weights.tensor &&
                    layout.geometry().indexerTopK == model.indexerTopK(), "foreign CSA query or top-k geometry");
            constexpr auto ids = deepseek4::DSPARK_VERIFY_IDX_SELECTED;
            constexpr auto scratch = deepseek4::DSPARK_VERIFY_IDX_SCORES;
            state.index = Stage::DecodeRows::Index{model.indexerHeads(), layout.geometry().indexerTopK,
                PackedIndexerKeyFormat{model.indexerHeadDim(), *decodeRows},
                1.f / std::sqrt(static_cast<float>(model.indexerHeadDim()) * static_cast<float>(model.indexerHeads())), idx.query, idx.weights,
                FloatBinding(tensor(scratch), scratch), IntBinding(tensor(ids), ids)};
            ready.push_back(idx.queryReady);
            ready.push_back(idx.weightsReady);
        }
        nodes.push_back({out.attention, std::move(ready), std::make_unique<Stage>(device, arena, frame, std::move(state))});
        for (const auto &node : nodes) require(!graph.getNode(node.name), "duplicate verifier attention producer");
        for (auto &node : nodes)
        {
            graph.addNode(node.name, std::move(node.stage), device);
            for (const auto &dep : node.prerequisites) graph.addDependency(node.name, dep);
        }
        return out;
    }
    const auto raw = pendingPacked(Bank::Raw, format.entryBytes());
    require(raw && banks.view(participantLayer, Bank::Raw).capacityRows >= liveRows, "raw pending interval is absent");
    DeepSeekV4VerifierBankProducers out{prefix + "raw_pack", prefix + "attention", std::nullopt, std::nullopt};
    nodes.push_back({out.raw, {inputs.keyReady}, std::make_unique<Stage>(device, arena, frame, Stage::PackRaw{format, inputs.currentKey, *raw})});
    const auto appendCompressor = [&](CompressedStream stream, const DeepSeekV4CompressorWeights<const WeightBinding *> &w,
                                      std::string previous) {
        const bool indexer = stream == CompressedStream::Indexer;
        const std::string stem = indexer ? "indexer_compressor" : "attn_compressor";
        const auto kv = indexer ? Bank::IndexerKV : Bank::AttentionKV;
        const auto score = indexer ? Bank::IndexerScoreWithAPE : Bank::AttentionScoreWithAPE;
        const auto pool = indexer ? Bank::IndexerPool : Bank::AttentionPool;
        const CompressorGeometry geometry{.ratio = policy.ratio, .headDim = indexer ? model.indexerHeadDim() : model.headDim(),
            .poolRows = banks.contextLimit() / policy.ratio, .stream = stream, .ropeDim = policy.rope.ropeDim};
        const auto base = prefix + stem + ".";
        const auto project = [&](Bank bank, const WeightBinding *source, const std::string &name, const std::string &dep) {
            nodes.push_back({name, {dep}, makeDeepSeekV4VerifierCarryProjection(arena, layout, participantLayer, original.layer,
                bank, liveRows, inputs.normalized, weight(source, std::string(verifierCarryProjectionSuffix(bank))), store)});
        };
        auto &edges = indexer ? out.indexerProjection : out.attentionProjection;
        edges.emplace(DeepSeekV4VerifierBankProducers::ProjectionEdges{base + "kv", base + "gate"});
        project(kv, w.kv, edges->kv, previous);
        project(score, w.gate, edges->score, edges->kv);
        nodes.push_back({base + "pool", {edges->score}, std::make_unique<Stage>(device, arena, frame, Stage::Compress{
            geometry, policy.rope, model.normEps(), pendingFloat(kv), pendingFloat(score),
            ImmutableWeightBinding(*weight(w.ape, stem + "_ape.weight").tensor),
            ImmutableWeightBinding(*weight(w.norm, stem + "_norm.weight").tensor),
            indexer ? carry(original.idxKV, deepseek4::DSV4_IDX_RING_KV) : carry(original.compKV, deepseek4::DSV4_COMP_RING_KV),
            indexer ? carry(original.idxScore, deepseek4::DSV4_IDX_RING_SCORE) : carry(original.compScore, deepseek4::DSV4_COMP_RING_SCORE),
            pendingPacked(pool, geometry.entryBytes())})});
        return base + "pool";
    };
    if (policy.ratio != 0)
        out.attentionCompressor = appendCompressor(CompressedStream::Attention, weights.compressor, inputs.normalizedReady);
    if (policy.ratio == 4)
        // CUDA contracts both projections into one owner; a pending-pool
        // edge between them would create a cycle through that owner.
        out.indexerCompressor = appendCompressor(CompressedStream::Indexer, weights.indexer_compressor,
            device.is_cuda() ? out.attentionProjection->score : *out.attentionCompressor);
    std::vector<std::string> attentionDeps{out.raw, query.queryReady};
    if (out.attentionCompressor) attentionDeps.push_back(*out.attentionCompressor);
    std::optional<IntBinding> selected;
    if (query.indexer)
    {
        const auto &idx = *query.indexer;
        require(arena.getTensor(idx.query.buffer) == idx.query.tensor && arena.getTensor(idx.weights.buffer) == idx.weights.tensor &&
                layout.geometry().indexerTopK == model.indexerTopK(), "foreign CSA query or top-k geometry");
        const PackedIndexerKeyFormat idxFormat{model.indexerHeadDim()};
        constexpr auto ids = deepseek4::DSPARK_VERIFY_IDX_SELECTED;
        constexpr auto scratch = deepseek4::DSPARK_VERIFY_IDX_SCORES;
        selected.emplace(tensor(ids), ids);
        const float scale = 1.f / std::sqrt(static_cast<float>(model.indexerHeadDim()) * static_cast<float>(model.indexerHeads()));
        const auto name = prefix + "idx_select";
        out.selection = name;
        nodes.push_back({name, {idx.queryReady, idx.weightsReady, *out.indexerCompressor},
            std::make_unique<Stage>(device, arena, frame, Stage::Select{
                model.indexerHeads(), layout.geometry().indexerTopK, idxFormat, scale, idx.query, idx.weights,
                pool(Bank::IndexerPool, idxFormat.entryBytes(), original.idxPool, deepseek4::DSV4_IDX_POOL),
                *selected, FloatBinding(tensor(scratch), scratch)})});
        attentionDeps.push_back(name);
    }
    const float scale = 1.f / std::sqrt(static_cast<float>(model.headDim()));
    nodes.push_back({out.attention, std::move(attentionDeps), std::make_unique<Stage>(device, arena, frame,
        Stage::Attend{layout.geometry().heads, policy.ratio, selected ? layout.geometry().indexerTopK : 0,
            format, scale, policy.rope, query.query, inputs.currentKey,
            ImmutableWeightBinding(*weight(weights.sinks, "attn_sinks.weight").tensor),
            records(original.ring, deepseek4::DSV4_RAW_RING), liveRows > 1 || device.is_cuda() ? raw : std::nullopt,
            pool(Bank::AttentionPool, format.entryBytes(), original.compPool, deepseek4::DSV4_COMP_POOL), selected, query.output,
            partial})});
    for (const auto &node : nodes) require(!graph.getNode(node.name), "duplicate verifier attention producer");
    for (auto &node : nodes)
    {
        graph.addNode(node.name, std::move(node.stage), device);
        for (const auto &dep : node.prerequisites) graph.addDependency(node.name, dep);
    }
    return out;
}
} // namespace llaminar2::deepseek4

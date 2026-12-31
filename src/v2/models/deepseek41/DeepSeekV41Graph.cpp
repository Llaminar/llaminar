/**
 * @file DeepSeekV41Graph.cpp
 * @brief Wire DeepSeek-V4.1 layers: attention stage, stream hooks of the routed FFN, head read.
 */
#include "DeepSeekV41Graph.h"

#include "DeepSeekV41AuxiliaryState.h"
#include "DeepSeekV41BufferLayout.h"
#include "DeepSeekV41Config.h"
#include "DeepSeekV41EngramLookup.h"
#include "DeepSeekV41Schema.h"
#include "../ModelCapabilities.h"
#include "../../execution/compute_stages/stages/deepseek41/DeepSeekV41PreAttentionStage.h"
#include "../../execution/compute_stages/stages/deepseek41/DeepSeekV41StreamStage.h"
#include "../../kernels/IHybridKVCache.h"
#include "../../loaders/ModelContext.h"
#include "../../memory/BufferArena.h"
#include "../../tensors/Tensors.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace llaminar2
{
namespace
{
std::string prefixOf(int layer) { return "layer" + std::to_string(layer) + "_"; }
[[noreturn]] void refusePartialLayers()
{
    throw std::invalid_argument(std::string(modelCapabilitiesOf(kDeepSeekV41Architecture).pipeline_parallel_message));
}
/** @brief The engine and the source tensor of every role; roles without an engine keep an invalid reference. */
DeepSeekV41LayerWeights<DeepSeekV41PreparedMatrix> preparedWeights(const ParticipantGraphCore &core, int layer, DeviceId device)
{
    return mapDeepSeekV41LayerWeights(core.layerWeightBindingsForGraph(layer).deepseek_v41, [&](const WeightBinding *binding) {
        return DeepSeekV41PreparedMatrix{binding ? binding->tensor : nullptr, core.preparedRefForGraphWeight(binding, device).value_or(PreparedWeightRef{})};
    });
}
} // namespace

DeepSeekV41Graph::DeepSeekV41Graph(const GraphConfig &config, std::shared_ptr<IMPIContext> mpi)
    : core_(config, std::move(mpi)), moe_(core_, makeMoEPolicy())
{
    const auto &c = core_.config();
    const auto caps = modelCapabilitiesOf(kDeepSeekV41Architecture);
    if (!c.deepseek_v41) throw std::invalid_argument("DeepSeek-V4.1 graph requires an authenticated deepseek41 GGUF configuration");
    if (!c.default_device.is_cpu()) throw std::invalid_argument(std::string(caps.unsupported_backend_message));
    if ((c.tp_config && c.tp_config->worldSize() > 1) || c.pp_layer_offset != 0 || c.n_layers != c.deepseek_v41->layers || c.moe.routed_expert_plan)
        throw std::invalid_argument(std::string(caps.single_participant_message));
}

DeepSeekV41Graph::~DeepSeekV41Graph() = default;

GraphSchema DeepSeekV41Graph::getSchema() const
{
    auto schema = DeepSeekV41SchemaFactory{}.createSchema();
    applyDeepSeekV41BufferLayout(schema);
    return schema;
}

GraphResolverConfig DeepSeekV41Graph::getResolverConfig(int seq_len) const
{
    auto resolver = core_.getResolverConfig(seq_len);
    moe_.applyMoEResolverConfig(resolver, seq_len);
    applyDeepSeekV41BufferGeometry(resolver, DeepSeekV41MemoryGeometry::fromConfig(*core_.config().deepseek_v41),
                                   std::max(resolver.seq_len, core_.config().max_activation_rows), core_.config().max_seq_len);
    return resolver;
}

bool DeepSeekV41Graph::validateCoreActivationRoots(const std::function<bool(BufferId)> &has_root) const
{
    return has_root(BufferId::HIDDEN_STATE) && has_root(BufferId::LOGITS) && has_root(BufferId::NORMALIZED) && has_root(BufferId::ATTN_PROJ) &&
        std::ranges::all_of(deepSeekV41BufferDeclarations(), [&](const auto &entry) { return has_root(entry.id); });
}

void DeepSeekV41Graph::setModelContext(std::shared_ptr<IModelContext> model_ctx)
{
    core_.setModelContext(std::move(model_ctx));
    engram_.reset();
}

std::shared_ptr<const DeepSeekV41EngramLookup> DeepSeekV41Graph::engramLookup()
{
    if (!engram_)
    {
        const auto &context = core_.modelContext();
        engram_ = std::make_shared<const DeepSeekV41EngramLookup>(core_.config().deepseek_v41->engram, context ? context->hostImmutableRowProvider() : nullptr);
    }
    return engram_;
}

MoERoutedModelPolicy DeepSeekV41Graph::makeMoEPolicy()
{
    MoERoutedModelPolicy policy;
    policy.architecture_name = "deepseek41";
    policy.allow_ungated_shared_expert = true;
    policy.configure_router = [this](MoERoutingStage::Params &route, int, const LayerWeights &layer) {
        route.scoring_function = MoERouterScoringPolicy::Function::SqrtSoftplus;
        route.scoring_route_scale = core_.config().deepseek_v41->routeScale;
        route.scoring_selection_bias = layer.deepseek_v41.router_bias;
        if (!route.scoring_selection_bias) throw std::invalid_argument("DeepSeek-V4.1 routing requires exp_probs_b.bias");
    };
    policy.routed_swiglu_activation = [this](int layer) { return core_.config().deepseek_v41->layer(layer).routedSwiGLU; };
    policy.shared_swiglu_activation = [this](int layer) { return core_.config().deepseek_v41->layer(layer).sharedSwiGLU; };
    policy.add_ffn_residual_block_read = [this](ComputeGraph &graph, const std::string &prefix, ActivationBuffers &, int layer, int rows,
                                                DeviceId device) -> ResidualBlockReadHandle {
        const int chunk = core_.modelForwardInput().seq_len;
        const auto &model = core_.config().deepseek_v41;
        const auto stage = [this, model, chunk, rows, device](DeepSeekV41StreamStage::Operation operation) {
            return std::make_unique<DeepSeekV41StreamStage>(DeepSeekV41StreamStage::Params{
                .device = device, .arena = core_.arena(), .store = core_.preparedWeightStore(), .model = model, .chunkRows = chunk, .rows = rows,
                .operation = std::move(operation)});
        };
        const DeepSeekV41StateLayout layout(DeepSeekV41MemoryGeometry::fromConfig(*model), core_.config().max_seq_len);
        const std::string node = prefix + "ffn_norm";
        graph.addNode(node, stage(DeepSeekV41StreamStage::EnterFFN{
            .norm = core_.layerWeightsForGraph(layer).ffn_norm, .mixer = preparedWeights(core_, layer, device).hc_ffn,
            .mixes = DeepSeekV41PreAttentionScratch::resolve(layout, chunk).mixes}), device);
        return {.terminal_node = node, .write_block = [stage, prefix, device](ComputeGraph &g, ActivationBuffers &, const std::string &dependency) {
            const std::string write = prefix + "ffn_write";
            g.addNode(write, stage(DeepSeekV41StreamStage::WriteFFN{}), device);
            g.addDependency(write, dependency);
            return write;
        }};
    };
    return policy;
}

ParticipantForwardHooks DeepSeekV41Graph::makeForwardHooks()
{
    ParticipantForwardHooks hooks;
    hooks.owner = this;
    hooks.build_attention = [this](const LayerWeights &layer, ActivationBuffers &buffers, int layer_idx, int seq_len, int batch_size, IKVCache *kv_cache,
                                   const int *position_ids, DeviceId device, const std::vector<int> *sequence_lengths, const void *position_ids_device,
                                   const int32_t *sequence_lengths_device) {
        return buildAttentionGraph(layer, buffers, layer_idx, seq_len, batch_size, kv_cache, position_ids, device, sequence_lengths, position_ids_device,
                                   sequence_lengths_device);
    };
    hooks.build_ffn = [this](const LayerWeights &layer, ActivationBuffers &buffers, int layer_idx, int seq_len, int batch_size, DeviceId device,
                             void *stream, const int32_t *sequence_lengths_device, const int32_t *positions_device) {
        return buildFFNGraph(layer, buffers, layer_idx, seq_len, batch_size, device, stream, sequence_lengths_device, positions_device);
    };
    // The vocabulary rows are one stream wide; no stage has written NORMALIZED yet.
    hooks.embedding_destination = [this](TensorBase *) { return core_.buffers().layer_buffers.normalized; };
    hooks.embedding_buffer_id = [] { return BufferId::NORMALIZED; };
    const auto stream = [this](ComputeGraph &graph, const std::string &node, const std::string &dependency, int chunk, int rows, DeviceId device,
                               DeepSeekV41StreamStage::Operation operation) {
        graph.addNode(node, std::make_unique<DeepSeekV41StreamStage>(DeepSeekV41StreamStage::Params{
            .device = device, .arena = core_.arena(), .store = core_.preparedWeightStore(), .model = core_.config().deepseek_v41, .chunkRows = chunk,
            .rows = rows, .operation = std::move(operation)}), device);
        if (!dependency.empty()) graph.addDependency(node, dependency);
        return node;
    };
    hooks.add_embedding_trunk_expansion = [stream](ComputeGraph &graph, TensorBase *, TensorBase *, const std::string &dependency, int rows, DeviceId device) {
        return stream(graph, "embedding_expand", dependency, rows, rows, device, DeepSeekV41StreamStage::Expand{});
    };
    hooks.add_final_norm = [this, stream](ComputeGraph &graph, TensorBase *, TensorBase *, const std::string &dependency, int rows, DeviceId device,
                                          BufferId, const int32_t *) {
        return stream(graph, "final_norm", dependency, rows, inputRows(core_.numLayers(), rows), device,
                      DeepSeekV41StreamStage::ReadHead{.norm = core_.modelFinalNorm()});
    };
    return hooks;
}

int DeepSeekV41Graph::relevantPromptRowsAfter(int rows) const
{
    // Behind this many rows no layer after the last KV source has anything to compute, however long the prompt is.
    const auto &model = *core_.config().deepseek_v41;
    return std::min(rows, model.suffixInputs(model.lastKVSource() + 1, std::numeric_limits<int>::max()));
}

int DeepSeekV41Graph::inputRows(int layer, int chunk) const
{
    if (core_.config().compute_all_position_logits) return chunk;
    return core_.config().deepseek_v41->chunkInputs(layer, chunk, core_.modelForwardInput().prompt_rows_after);
}

deepseek41::LayerRows DeepSeekV41Graph::rowsOf(int layer, int chunk) const
{
    return {.chunk = chunk, .inputs = inputRows(layer, chunk), .queries = inputRows(layer + 1, chunk)};
}

ComputeGraph DeepSeekV41Graph::buildForwardGraph(const ForwardInput &input, ForwardOutput &output)
{
    if (input.batch_size != 1) throw std::invalid_argument(std::string(modelCapabilitiesOf(kDeepSeekV41Architecture).single_request_message));
    if (input.execution_role != ForwardExecutionRole::MainInference || !input.token_ids || !input.position_ids || input.servingSeats().size())
        throw std::invalid_argument("DeepSeek-V4.1 forward needs one ordinary request with host tokens and positions");
    if (input.prompt_rows_after < 0 || (input.prompt_rows_after > 0 && core_.config().compute_all_position_logits))
        throw std::invalid_argument("DeepSeek-V4.1 leaves rows out of a prompt chunk only when the head reads the last prompt row");
    auto graph = core_.buildForwardGraph(input, output, makeForwardHooks());
    output.without_head = input.prompt_rows_after > 0;
    return graph;
}

ComputeGraph DeepSeekV41Graph::buildFullForwardGraph(const ForwardInput &input, ForwardOutput &output)
{
    // A chunk with prompt rows behind it has no row for the head.
    if (input.prompt_rows_after > 0) return core_.buildPartialForwardGraph(input, output, 0, core_.numLayers(), true, false, makeForwardHooks());
    return core_.buildFullForwardGraph(input, output, makeForwardHooks());
}

ComputeGraph DeepSeekV41Graph::buildPartialForwardGraph(const ForwardInput &, ForwardOutput &, int, int, bool, bool) { refusePartialLayers(); }
ComputeGraph DeepSeekV41Graph::buildUnifiedPipelineGraph(const ForwardInput &, ForwardOutput &) { refusePartialLayers(); }
ComputeGraph DeepSeekV41Graph::buildLayerGraph(const LayerContext &ctx) { return core_.buildLayerGraph(ctx, makeForwardHooks()); }

ComputeGraph DeepSeekV41Graph::buildAttentionGraph(const LayerWeights &layer, ActivationBuffers &, int layer_idx, int seq_len, int batch_size, IKVCache *,
                                                   const int *position_ids, DeviceId device, const std::vector<int> *, const void *, const int32_t *)
{
    if (batch_size != 1) throw std::invalid_argument(std::string(modelCapabilitiesOf(kDeepSeekV41Architecture).single_request_message));
    const auto &model = core_.config().deepseek_v41;
    const auto rows = rowsOf(layer_idx, seq_len);
    ComputeGraph graph;
    if (rows.inputs == 0) return graph;
    DeepSeekV41PreAttentionStage::Params params{
        .device = device, .arena = core_.arena(), .store = core_.preparedWeightStore(), .model = model, .layer = layer_idx, .rows = rows,
        .contextTokens = core_.config().max_seq_len, .norm = layer.attn_norm, .weights = preparedWeights(core_, layer_idx, device), .positions = position_ids};
    if (model->layer(layer_idx).engramIndex >= 0)
        params.engram = {.lookup = engramLookup(), .tokens = core_.modelForwardInput().token_ids, .storesHistory = layer_idx == model->engram.layers.back()};
    graph.addNode(prefixOf(layer_idx) + "pre_attention", std::make_unique<DeepSeekV41PreAttentionStage>(std::move(params)), device);
    return graph;
}

ComputeGraph DeepSeekV41Graph::buildFFNGraph(const LayerWeights &layer, ActivationBuffers &buffers, int layer_idx, int seq_len, int batch_size, DeviceId device,
                                             void *stream, const int32_t *sequence_lengths_device, const int32_t *positions_device)
{
    const int rows = rowsOf(layer_idx, seq_len).queries;
    if (rows == 0) return {};
    return moe_.buildFFNGraph(layer, buffers, layer_idx, rows, batch_size, device, stream, sequence_lengths_device, positions_device);
}

void DeepSeekV41Graph::initializeCacheAuxiliaryState(IKVCache &cache, void *publicationStream)
{
    const auto &c = core_.config();
    const auto *hybrid = dynamic_cast<const IHybridKVCache *>(&cache);
    if (!hybrid || hybrid->kvLayerCount() != 0 || hybrid->gdnLayerCount() != 0 || cache.n_layers() != c.n_layers || cache.auxiliaryState() || !core_.arena())
        throw std::invalid_argument("DeepSeek-V4.1 requires its arena and a frontier-only cache of model_state layers");
    const DeepSeekV41StateLayout layout(DeepSeekV41MemoryGeometry::fromConfig(*c.deepseek_v41), c.max_seq_len);
    std::vector<DeepSeekV41AuxiliaryState::Bank> banks;
    for (const auto &[id, words] : std::initializer_list<std::pair<BufferId, std::size_t>>{
             {BufferId::DSV41_RING, layout.ringBankWords()}, {BufferId::DSV41_KV_POOL, layout.kvPoolBankWords()},
             {BufferId::DSV41_INDEX_POOL, layout.indexPoolBankWords()}, {BufferId::DSV41_CARRY_KV, layout.carryBankElements()},
             {BufferId::DSV41_CARRY_SCORE, layout.carryBankElements()},
             {BufferId::DSV41_TOKEN_HISTORY, static_cast<std::size_t>(c.deepseek_v41->engram.maximumOrder) - 1}})
        banks.push_back({dynamic_cast<TensorBase *>(core_.arena()->getTensor(id)), id, words * 4});
    cache.attachAuxiliaryState(std::make_unique<DeepSeekV41AuxiliaryState>(cache, c.default_device, std::move(banks)), publicationStream);
}
} // namespace llaminar2

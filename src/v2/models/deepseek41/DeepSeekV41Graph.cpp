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
#include "DeepSeekV41TensorParallel.h"
#include "../ModelCapabilities.h"
#include "../../collective/ILocalTPContext.h"
#include "../../config/TensorParallelConfig.h"
#include "../../execution/compute_stages/stages/MoEExpertComputeStage.h"
#include "../../execution/compute_stages/stages/deepseek4/DeepSeekV4HostedPostSchedule.h"
#include "../../execution/compute_stages/stages/deepseek41/DeepSeekV41EngramExchangeStage.h"
#include "../../execution/compute_stages/stages/deepseek41/DeepSeekV41ExpertLanesStage.h"
#include "../../execution/compute_stages/stages/deepseek41/DeepSeekV41GridStage.h"
#include "../../execution/compute_stages/stages/deepseek41/DeepSeekV41PreAttentionStage.h"
#include "../../execution/compute_stages/stages/deepseek41/DeepSeekV41SequenceFrontierStage.h"
#include "../../execution/compute_stages/stages/deepseek41/DeepSeekV41StreamStage.h"
#include "../../execution/local_execution/graph/GraphCaptureGuard.h"
#include "../../execution/qwen4exp/ImmutableLookupExecutionBoundary.h"
#include "../../kernels/IHybridKVCache.h"
#include "../../kernels/KernelFactory.h"
#include "../../kernels/deepseek4/DeepSeekV4Kernels.h"
#include "../../loaders/ModelContext.h"
#include "../../memory/BufferArena.h"
#include "../../tensors/Tensors.h"
#include "../../transfer/TransferEngine.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace llaminar2
{
namespace
{
constexpr const char *kFrontierNode = "sequence_frontier";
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
DeepSeekV41PreparedMatrix preparedMatrix(const ParticipantGraphCore &core, const WeightBinding *binding, DeviceId device)
{
    return {binding ? binding->tensor : nullptr, core.preparedRefForGraphWeight(binding, device).value_or(PreparedWeightRef{})};
}
/** @brief Stands for a stream operation that a grid computes, in the FFN graph that only declares the shared experts of a layer. */
class DeclaredStreamOperation final : public IComputeStage
{
public:
    explicit DeclaredStreamOperation(DeviceId device) : IComputeStage(device) {}
    ComputeStageType type() const override { return ComputeStageType::DEEPSEEK_V41_ENTER_FFN; }
    bool supportsBackend(ComputeBackendType) const override { return true; }
    bool execute(IDeviceContext *) override { throw std::logic_error("DeepSeek-V4.1 executed a declaration"); }
    StageDumpInfo buildDumpInfoImpl() const override { return {}; }
};
} // namespace

DeepSeekV41Graph::DeepSeekV41Graph(const GraphConfig &config, std::shared_ptr<IMPIContext> mpi)
    : core_(config, std::move(mpi)), moe_(core_, makeMoEPolicy())
{
    const auto &c = core_.config();
    const auto caps = modelCapabilitiesOf(kDeepSeekV41Architecture);
    if (!c.deepseek_v41) throw std::invalid_argument("DeepSeek-V4.1 graph requires an authenticated deepseek41 GGUF configuration");
    if (!c.default_device.is_cpu() && !c.default_device.is_cuda())
        throw std::invalid_argument(std::string(caps.unsupported_backend_message));
    const auto *const cards = dynamic_cast<const ILocalTPContext *>(c.tp_ctx);
    if (c.pp_layer_offset != 0 || c.n_layers != c.deepseek_v41->layers ||
        (c.tp_config && c.tp_config->worldSize() > 1 && (!c.default_device.is_cuda() || !cards || cards->degree() != c.tp_config->worldSize())))
        throw std::invalid_argument(std::string(caps.participants_message));
    (void)denseShare();
}

DeepSeekV41Graph::~DeepSeekV41Graph() = default;

std::optional<DeepSeekV41DenseShare> DeepSeekV41Graph::denseShare() const
{
    const auto &c = core_.config();
    if (!c.tp_config || c.tp_config->worldSize() == 1) return std::nullopt;
    return deepSeekV41DenseShare(DeepSeekV41MemoryGeometry::fromConfig(*c.deepseek_v41), c.tp_config->forRank(c.tp_device_idx), c.tp_config->worldSize());
}

int DeepSeekV41Graph::prefixSlots() const
{
    const auto &prefix = core_.config().prefix_cache;
    return prefix.enabled ? prefix.slots.value_or(0) : 0;
}

std::unique_ptr<DeepSeekV41GridStage> DeepSeekV41Graph::gridStage(DeviceId device, DeepSeekV41GridStage::Operation operation) const
{
    const auto &c = core_.config();
    const auto share = denseShare();
    return std::make_unique<DeepSeekV41GridStage>(DeepSeekV41GridStage::Params{
        .device = device, .arena = core_.arena(), .store = core_.preparedWeightStore(), .model = c.deepseek_v41, .contextTokens = c.max_seq_len, .share = share,
        .cards = share ? dynamic_cast<ILocalTPContext *>(c.tp_ctx) : nullptr, .card = share ? c.tp_device_idx : 0,
        .positions = static_cast<const std::int32_t *>(core_.modelForwardInput().position_ids_device), .chunk = chunk_, .operation = std::move(operation)});
}

GraphSchema DeepSeekV41Graph::getSchema() const
{
    auto schema = DeepSeekV41SchemaFactory{}.createSchema();
    applyDeepSeekV41BufferLayout(schema, arenaProgram());
    return schema;
}

GraphResolverConfig DeepSeekV41Graph::getResolverConfig(int seq_len) const
{
    auto resolver = core_.getResolverConfig(seq_len);
    moe_.applyMoEResolverConfig(resolver, seq_len);
    applyDeepSeekV41BufferGeometry(resolver, DeepSeekV41MemoryGeometry::fromConfig(*core_.config().deepseek_v41),
                                   std::max(resolver.seq_len, core_.config().max_activation_rows), core_.config().max_seq_len, prefixSlots(), arenaProgram(), denseShare());
    if (arenaProgram() == DeepSeekV41ArenaProgram::GPUGrids)
    {
        // Only the card writes and reads these roots, so they have no host copy, and each is claimed from the admitted arena. The token map is uploaded.
        for (const auto &entry : deepSeekV41BufferDeclarations(arenaProgram()))
            if (entry.id != BufferId::DSV41_TOKEN_MAP) resolver.gpu_root_storage.emplace(entry.id, BufferDescriptor::StoragePolicy::DeviceOnly);
        for (const auto id : {BufferId::HIDDEN_STATE, BufferId::NORMALIZED, BufferId::ATTN_PROJ, BufferId::LM_HEAD_INPUT_ROW, BufferId::LM_HEAD_INPUT_ROWS, BufferId::MOE_EXPERT_INDICES,
                              BufferId::MOE_EXPERT_WEIGHTS, BufferId::MOE_GATE_SCRATCH, BufferId::MOE_UP_SCRATCH, BufferId::MOE_COMBINED_OUTPUT, BufferId::MOE_SHARED_EXPERT_OUTPUT,
                              BufferId::MOE_CANONICAL_ROUTE_CONTRIBUTIONS})
            resolver.gpu_root_storage.emplace(id, BufferDescriptor::StoragePolicy::DeviceOnly);
    }
    return resolver;
}

bool DeepSeekV41Graph::validateCoreActivationRoots(const std::function<bool(BufferId)> &has_root) const
{
    return has_root(BufferId::HIDDEN_STATE) && has_root(BufferId::LOGITS) && has_root(BufferId::NORMALIZED) && has_root(BufferId::ATTN_PROJ) &&
        std::ranges::all_of(deepSeekV41BufferDeclarations(arenaProgram()), [&](const auto &entry) { return has_root(entry.id); });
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
    // Returned outputs join the slots of the card's experts, so they travel in the numbers in which the card computes.
    policy.prefill_return_wire = MoEOverlayActivationPrefillWirePolicy::FP32Canonical;
    policy.hosted_dispatch_family_topology = [this](DeviceId device) { return hostedExperts(device); };
    policy.hosted_dispatch_topology_for_forward = [this](DeviceId device) { return declaresWorkspaceOnly() ? std::nullopt : hostedExperts(device); };
    policy.allow_ungated_shared_expert = true;
    policy.packets_in_every_layer = true;
    policy.grid_counts_routes = true;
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
        if (device.is_gpu())
        {
            // buildFFNGraph keeps nothing of this graph but the layer's placement table.
            const std::string node = prefix + "ffn_norm";
            graph.addNode(node, std::make_unique<DeclaredStreamOperation>(device), device);
            return {.terminal_node = node, .write_block = [prefix, device](ComputeGraph &g, ActivationBuffers &, const std::string &dependency) {
                const std::string write = prefix + "ffn_write";
                g.addNode(write, std::make_unique<DeclaredStreamOperation>(device), device);
                g.addDependency(write, dependency);
                return write;
            }};
        }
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
        if (device.is_gpu()) return dependency; // The first grid spreads the row.
        return stream(graph, "embedding_expand", dependency, rows, rows, device, DeepSeekV41StreamStage::Expand{});
    };
    hooks.add_final_norm = [this, stream](ComputeGraph &graph, TensorBase *, TensorBase *, const std::string &dependency, int rows, DeviceId device,
                                          BufferId, const int32_t *) {
        if (device.is_gpu())
        {
            graph.addNode("final_norm", gridStage(device, DeepSeekV41GridStage::ReadHead{.norm = core_.modelFinalNorm()}), device);
            graph.addDependency("final_norm", dependency);
            return std::string("final_norm");
        }
        return stream(graph, "final_norm", dependency, rows, inputRows(core_.numLayers(), rows), device,
                      DeepSeekV41StreamStage::ReadHead{.norm = core_.modelFinalNorm()});
    };
    if (core_.config().default_device.is_gpu())
        hooks.add_model_layer_input = [this](ComputeGraph &graph, const ForwardInput &input, int layer, DeviceId device, const std::string &dependency,
                                             ParticipantModelInvocationPrefix &) { return addEngramExchange(graph, input, layer, device, dependency); };
    return hooks;
}

bool DeepSeekV41Graph::declaresWorkspaceOnly() const
{
    const auto *const input = core_.activeForwardInputConstruction();
    return !input || !executableForwardSubmissionIntent(input->graph_submission_intent);
}

bool DeepSeekV41Graph::hasCPUExperts() const
{
    const auto &plan = core_.config().moe.routed_expert_plan;
    return plan && std::ranges::any_of(plan->domains, [](const RoutedExpertDomain &domain) {
        return std::ranges::any_of(domain.participants, [](const GlobalDeviceAddress &member) { return member.isCPU(); });
    });
}

bool DeepSeekV41Graph::servesExperts() const
{
    const auto &c = core_.config();
    return !denseShare() || c.tp_device_idx == std::max(0, c.moe.routed_expert_plan->continuation_domain_spec.logical_root_participant);
}

bool DeepSeekV41Graph::countsRoutes() const
{
    const auto &moe = core_.config().moe;
    return moe.rebalance_config.mode == MoERebalanceRuntimeMode::Observe && moe.decode_histogram && servesExperts();
}

void DeepSeekV41Graph::followTickets(const ComputeGraph &declared, ComputeGraph &graph, const std::string &grid)
{
    // All cards record the same cuts. The card that serves the CPUs has them at its tickets; another one only closes the same units.
    const bool tickets = requiresHeterogeneousTicketSegmentation(declared.nativeCaptureEnvelope());
    graph.setNativeCaptureEnvelope(tickets ? GraphNativeCaptureEnvelope::HeterogeneousTicketFollowerTransaction : GraphNativeCaptureEnvelope::DeviceOwnedTimelineTransaction);
    if (!tickets) return;
    for (const auto &name : declared.getExecutionOrder())
        if (const auto &unit = declared.getNode(name)->heterogeneous_ticket_unit_contract) graph.setHeterogeneousTicketUnitContract(grid, *unit);
}

bool DeepSeekV41Graph::servesCPUs(const ComputeGraph &declared)
{
    return std::ranges::any_of(declared.getExecutionOrder(), [&](const std::string &name) {
        const auto *const stage = declared.getNode(name)->stage.get();
        return dynamic_cast<const MoEOverlayTicketPublishStage *>(stage) || dynamic_cast<const MoEOverlayActivationDispatchPackStage *>(stage) ||
               dynamic_cast<const MoEOverlayActivationDispatchPackBatchStage *>(stage);
    });
}

std::optional<MoEOverlayHostedDispatchTopology> DeepSeekV41Graph::hostedExperts(DeviceId device) const
{
    const auto &moe = core_.config().moe;
    if (!device.is_cuda() || !moe.routed_expert_plan || !moe.overlay_mpi_ctx) return std::nullopt;
    auto topology = MoEOverlayHostedDispatchTopology::forRank(*moe.routed_expert_plan, moe.overlay_mpi_ctx->rank(),
                                                              MoEOverlayHostedDispatchTopology::ForeignCPUs::MappedLanes);
    if (topology && topology->source != device) return std::nullopt;
    return topology;
}

DeepSeekV41ArenaProgram DeepSeekV41Graph::arenaProgram() const
{
    return core_.config().default_device.is_gpu() ? DeepSeekV41ArenaProgram::GPUGrids : DeepSeekV41ArenaProgram::CPUStages;
}

std::string DeepSeekV41Graph::addEngramExchange(ComputeGraph &graph, const ForwardInput &input, int layer, DeviceId device, const std::string &dependency)
{
    // The ids leave with the token; the rows of every n-gram layer arrive once, before the first of these layers.
    const auto &model = core_.config().deepseek_v41;
    const auto add = [&](DeepSeekV41EngramExchangeStage::Step step, const std::string &node, const std::string &behind) {
        const auto boundary = std::dynamic_pointer_cast<qwen4exp::ImmutableLookupExecutionBoundary>(retainedStorageBoundary(device));
        graph.setRetainedStorageBoundary(boundary);
        graph.addNode(node, std::make_unique<DeepSeekV41EngramExchangeStage>(DeepSeekV41EngramExchangeStage::Params{
            .device = device, .arena = core_.arena(), .model = model, .boundary = boundary, .tokens = static_cast<const std::int32_t *>(input.token_ids_device),
            .positions = static_cast<const std::int32_t *>(input.position_ids_device), .chunk = chunk_, .step = step}), device);
        if (!behind.empty()) graph.addDependency(node, behind);
        return node;
    };
    auto last = dependency;
    if (layer == 0) last = add(DeepSeekV41EngramExchangeStage::Step::Request, "engram_request", last);
    if (layer != model->engram.layers.front()) return last;
    last = add(DeepSeekV41EngramExchangeStage::Step::Receive, "engram_receive", last);
    // The rows of the chunk behind this one are gathered while this one computes.
    if (chunk_ && input.prompt_rows_after > 0) last = add(DeepSeekV41EngramExchangeStage::Step::AskAhead, "engram_ask_ahead", last);
    return last;
}

std::shared_ptr<DeepSeekV41ChunkGraph> DeepSeekV41Graph::chunkGraph(const ForwardInput &input) const
{
    if (!core_.config().default_device.is_gpu() || input.execution_phase == ForwardExecutionPhase::Decode) return {};
    DeepSeekV41ChunkGraph::Binding b{.capacity = input.seq_len, .tokens = static_cast<const std::int32_t *>(input.token_ids_device),
                                     .positions = static_cast<const std::int32_t *>(input.position_ids_device), .everyRow = core_.config().compute_all_position_logits};
    if (input.device_prefill_chunk)
    {
        const auto &chunk = *input.device_prefill_chunk;
        b.rows = prefillRowsOwner(input);
        if (!b.rows) throw std::invalid_argument("DeepSeek-V4.1: a prompt chunk does not own the inputs of its graph");
        b.requestTokens = chunk.request_token_ids_device;
        b.requestPosition = chunk.request_position_ids_device;
        b.requestRows = chunk.request_total_rows_device;
        // The schedule takes the largest retained bucket as long as the prompt fills it, and the rest at once.
        b.nextCapacity = std::max(input.seq_len, core_.config().max_activation_rows);
    }
    else if (input.prompt_rows_after > 0)
        throw std::invalid_argument("DeepSeek-V4.1: the card finds the rows behind a chunk in the admitted prompt only");
    return std::make_shared<DeepSeekV41ChunkGraph>(b);
}

void DeepSeekV41Graph::bindStorageMemoryAuthority(std::shared_ptr<PhysicalMemoryAuthority> authority)
{
    if (!authority || (memory_ && memory_ != authority)) throw std::invalid_argument("DeepSeek-V4.1 needs the one admitted memory authority of its participant");
    memory_ = std::move(authority);
}

std::shared_ptr<IRetainedGraphStorageBoundary> DeepSeekV41Graph::retainedStorageBoundary(DeviceId device)
{
    if (!device.is_gpu()) return {};
    if (device != core_.config().default_device) throw std::invalid_argument("DeepSeek-V4.1 n-gram rows were requested for another card");
    if (lookup_) return lookup_;
    const auto &context = core_.modelContext();
    if (isGraphCaptureActive() || !context || !memory_ || !core_.arena() || !context->hostImmutableRowProvider())
        throw std::logic_error("DeepSeek-V4.1 n-gram rows need the admitted host table and arena before graph capture");
    const auto state = core_.arena()->getSharedTensor(BufferId::DSV41_ENGRAM_LOOKUP_STATE);
    if (!state) throw std::logic_error("DeepSeek-V4.1 lookup state has no arena root");
    TransferEngine::allocateDeviceStorage(state.get(), device);
    // The lane counts its capacity in groups of sixteen ids. It holds the rows of the largest prompt chunk.
    constexpr std::size_t kIdsPerLaneRow = 16;
    const auto &engram = core_.config().deepseek_v41->engram;
    const auto rows = engram.layers.size() * static_cast<std::size_t>(engram.rowsPerLayer()) * static_cast<std::size_t>(std::max(1, core_.config().max_activation_rows));
    lookup_ = qwen4exp::ImmutableLookupExecutionBoundary::create(
        context->hostImmutableRowProvider(), device, state, (rows + kIdsPerLaneRow - 1) / kIdsPerLaneRow, memory_,
        context->borrowRetainedHostService({memory_->worldRank(), device}, RetainedHostServiceRole::ImmutableLookupIO, memory_));
    return lookup_;
}

int DeepSeekV41Graph::relevantPromptRowsAfter(int rows) const
{
    // A card reads the number of rows from device memory; its graph only differs in having a vocabulary head or not.
    if (core_.config().default_device.is_gpu()) return std::min(rows, 1);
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
    const bool gpu = core_.config().default_device.is_gpu();
    if (input.execution_role != ForwardExecutionRole::MainInference || input.servingSeats().size() ||
        (gpu ? !input.token_ids_device || !input.position_ids_device || !input.device_state_publication_stream : !input.token_ids || !input.position_ids))
        throw std::invalid_argument("DeepSeek-V4.1 forward needs one ordinary request with tokens and positions on its own participant");
    if (input.prompt_rows_after < 0 || (input.prompt_rows_after > 0 && core_.config().compute_all_position_logits))
        throw std::invalid_argument("DeepSeek-V4.1 leaves rows out of a prompt chunk only when the head reads the last prompt row");
    chunk_ = chunkGraph(input);
    auto graph = core_.buildForwardGraph(input, output, makeForwardHooks());
    chunk_.reset();
    output.without_head = input.prompt_rows_after > 0;
    return graph;
}

ComputeGraph DeepSeekV41Graph::buildFullForwardGraph(const ForwardInput &input, ForwardOutput &output)
{
    // A chunk with prompt rows behind it has no row for the head.
    if (input.prompt_rows_after > 0)
    {
        auto graph = core_.buildPartialForwardGraph(input, output, 0, core_.numLayers(), true, false, makeForwardHooks());
        if (graph.getNode(kFrontierNode)) core_.sealInferenceTransactionGraph(graph, kFrontierNode);
        return graph;
    }
    return core_.buildFullForwardGraph(input, output, makeForwardHooks());
}

ComputeGraph DeepSeekV41Graph::buildPartialForwardGraph(const ForwardInput &, ForwardOutput &, int, int, bool, bool) { refusePartialLayers(); }
ComputeGraph DeepSeekV41Graph::buildUnifiedPipelineGraph(const ForwardInput &, ForwardOutput &) { refusePartialLayers(); }
ComputeGraph DeepSeekV41Graph::buildLayerGraph(const LayerContext &ctx) { return core_.buildLayerGraph(ctx, makeForwardHooks()); }

ComputeGraph DeepSeekV41Graph::buildAttentionGraph(const LayerWeights &layer, ActivationBuffers &, int layer_idx, int seq_len, int batch_size, IKVCache *kv_cache,
                                                   const int *position_ids, DeviceId device, const std::vector<int> *, const void *,
                                                   const int32_t *sequence_lengths_device)
{
    if (batch_size != 1) throw std::invalid_argument(std::string(modelCapabilitiesOf(kDeepSeekV41Architecture).single_request_message));
    const auto &model = core_.config().deepseek_v41;
    ComputeGraph graph;
    if (device.is_gpu())
    {
        const std::string grid = prefixOf(layer_idx) + "pre_attention";
        graph.addNode(grid, gridStage(device, DeepSeekV41GridStage::PreAttention{
            .layer = layer_idx, .norm = layer.attn_norm, .weights = preparedWeights(core_, layer_idx, device)}), device);
        // No grid behind the last attention reads or stores state by position.
        if (kv_cache && layer_idx + 1 == core_.numLayers())
            frontier_ = std::make_unique<DeepSeekV41SequenceFrontierStage>(DeepSeekV41SequenceFrontierStage::Params{
                .device = device, .cache = kv_cache, .layer = layer_idx, .rows = sequence_lengths_device, .capacity = seq_len});
        return graph;
    }
    const auto rows = rowsOf(layer_idx, seq_len);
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
    if (device.is_gpu())
    {
        // The shared service publishes the layer's placement table and its tickets with other participants; the grid replaces its GPU stages.
        auto declared = moe_.buildFFNGraph(layer, buffers, layer_idx, seq_len, batch_size, device, stream, sequence_lengths_device, positions_device);
        IMoERuntimeTable *table = nullptr;
        for (const auto &node : declared.getExecutionOrder())
            if (const auto *experts = dynamic_cast<const MoEExpertComputeStage *>(declared.getNode(node)->stage.get()); experts && experts->declaration().moe_runtime_table)
                table = experts->declaration().moe_runtime_table;
        auto *const placement = table ? table->deviceLayerState(layer_idx) : nullptr;
        if (!placement) throw std::invalid_argument("DeepSeek-V4.1 layer " + std::to_string(layer_idx) + " has no expert placement table on its card");
        const auto bindings = core_.layerWeightBindingsForGraph(layer_idx);
        DeepSeekV41GridStage::PostAttention post{
            .layer = layer_idx, .norm = layer.ffn_norm, .mixer = preparedWeights(core_, layer_idx, device).hc_ffn,
            .router = preparedMatrix(core_, bindings.moe_gate, device), .sharedGate = preparedMatrix(core_, bindings.shared_expert_gate, device),
            .sharedUp = preparedMatrix(core_, bindings.shared_expert_up, device), .sharedDown = preparedMatrix(core_, bindings.shared_expert_down, device),
            .routerBias = layer.deepseek_v41.router_bias, .runtime = placement, .countedRoutes = countsRoutes() ? table : nullptr};
        ComputeGraph graph;
        if (!declaresWorkspaceOnly() && servesCPUs(declared) && servesExperts()) graph = contractServedLayer(std::move(declared), std::move(post), device);
        else
        {
            const auto grid = prefixOf(layer_idx) + "post_attention";
            graph.addNode(grid, gridStage(device, std::move(post)), device);
            graph.setTerminalNode(grid);
            if (!declaresWorkspaceOnly() && hasCPUExperts()) followTickets(declared, graph, grid);
        }
        if (frontier_)
        {
            // A graph with a CPU beside it must end on the card, also when it has no vocabulary head.
            const auto last = graph.terminalNode();
            graph.addNode(kFrontierNode, std::move(frontier_), device);
            graph.addDependency(kFrontierNode, last);
            graph.setTerminalNode(kFrontierNode);
        }
        return graph;
    }
    const int rows = rowsOf(layer_idx, seq_len).queries;
    if (rows == 0) return {};
    return moe_.buildFFNGraph(layer, buffers, layer_idx, rows, batch_size, device, stream, sequence_lengths_device, positions_device);
}

ComputeGraph DeepSeekV41Graph::contractServedLayer(ComputeGraph declared, DeepSeekV41GridStage::PostAttention post, DeviceId device)
{
    // The sums of the cards happen inside the grids, so the collectives that the service declared for them go without a trace.
    for (const auto &name : declared.getExecutionOrder())
        if (auto *const node = declared.getNode(name); node->device == device && node->stage->requiresCollectiveRuntimeCapture())
            node->stage = std::make_unique<DeclaredStreamOperation>(device);
    const GraphComposer nodes(declared);
    std::vector<GraphNodeRef> members;
    std::optional<GraphNodeRef> dispatch, returned, cut;
    const auto lane = [&](const MoEOverlayMappedActivationDeviceLane &to, const MoEOverlayRoutePlacementDeviceBinding &placement, std::uint32_t stage) {
        post.lanes.push_back({to, placement, stage});
    };
    for (const auto &name : declared.getExecutionOrder())
    {
        const auto *const node = declared.getNode(name);
        if (node->device != device) continue;
        const auto reference = members.emplace_back(nodes.ref(name));
        const auto *const stage = node->stage.get();
        if (const auto *const outgoing = dynamic_cast<const MoEOverlayTicketPublishStage *>(stage))
        {
            if (dispatch) throw std::invalid_argument("DeepSeek-V4.1: a rank has one CPU for its experts");
            dispatch = reference;
        }
        else if (dynamic_cast<const MoEOverlayTicketConsumeStage *>(stage))
        {
            if (returned) throw std::invalid_argument("DeepSeek-V4.1: a rank has one CPU for its experts");
            returned = reference;
        }
        else if (const auto *const packet = dynamic_cast<const MoEOverlayActivationDispatchPackStage *>(stage))
            lane(packet->getParams().lane, packet->getParams().placement, packet->getParams().stage_ordinal);
        else if (const auto *const packets = dynamic_cast<const MoEOverlayActivationDispatchPackBatchStage *>(stage))
            for (const auto &one : packets->getParams().transaction->lanes()) lane(one, packets->getParams().placement, packets->getParams().transaction->stageOrdinal());
        if (node->heterogeneous_ticket_unit_contract) cut = reference;
    }
    if (dispatch.has_value() != returned.has_value() || (dispatch && !cut) || (!dispatch && post.lanes.empty()))
        throw std::logic_error("DeepSeek-V4.1: a layer with experts on CPUs lost a part of its packets");
    const int layer = post.layer;
    const auto lanes = post.lanes;
    std::optional<HostedMegakernelService> service;
    if (dispatch)
    {
        post.hosted = DeepSeekV41GridStage::HostedTickets{
            .dispatch = dynamic_cast<const MoEOverlayTicketPublishStage &>(*declared.getNode(dispatch->name())->stage).params(),
            .returned = dynamic_cast<const MoEOverlayTicketConsumeStage &>(*declared.getNode(returned->name())->stage).params()};
        service = deepseek4::bindOriginalHostedPostSchedule(declared, *dispatch, *returned, *cut);
    }
    const auto terminal = nodes.ref(declared.terminalNode());
    LocalMegakernelRegionSpec region{.members = std::move(members), .terminal = terminal, .replacement = gridStage(device, std::move(post))};
    const auto grid = service ? lowerHostedMegakernelRegion(declared, std::move(region), std::move(*service)) : lowerLocalMegakernelRegion(declared, std::move(region));
    if (lanes.empty()) return declared;

    if (layer == 0)
    {
        std::vector<MoEOverlayMappedActivationDeviceLane> all;
        for (const auto &one : lanes) all.push_back(one.lane);
        const auto rows = chunk_ ? chunk_->binding().capacity : 1;
        lanes_ = std::make_shared<MoEOverlayActivationGridLanes>(device, std::move(all), lanes.front().placement, rows, layer, memory_);
    }
    if (!lanes_) throw std::logic_error("DeepSeek-V4.1: the first layer of a graph has no lanes to the CPUs of other ranks");
    std::uint64_t identity = 0;
    for (const auto &one : lanes) identity = identity * 31 + MoEOverlayActivationGridLanes::captureIdentity(one.lane);
    const auto boundary = [&](const char *name, DeepSeekV41ExpertLanesStage::Step step) {
        declared.addNode(name, std::make_unique<DeepSeekV41ExpertLanesStage>(DeepSeekV41ExpertLanesStage::Params{
            .device = device, .lanes = lanes_, .identity = identity, .lastStage = lanes.front().stage, .step = step}), device);
    };
    if (layer == 0)
    {
        boundary("expert_lanes_begin", DeepSeekV41ExpertLanesStage::Step::Begin);
        declared.addDependency(grid.name(), "expert_lanes_begin");
    }
    if (layer + 1 == core_.numLayers())
    {
        if (lanes_->deviceScheduled())
        {
            boundary("expert_lanes_end", DeepSeekV41ExpertLanesStage::Step::End);
            declared.addDependency("expert_lanes_end", grid.name());
            declared.setTerminalNode("expert_lanes_end");
        }
        lanes_.reset();
    }
    return declared;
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
             {BufferId::DSV41_TOKEN_HISTORY, layout.tokenHistoryWords()}})
        banks.push_back({dynamic_cast<TensorBase *>(core_.arena()->getTensor(id)), id, words * 4});
    std::optional<DeepSeekV41AuxiliaryState::Slots> slots;
    if (prefixSlots() > 0)
    {
        slots.emplace(layout, prefixSlots());
        banks.push_back({dynamic_cast<TensorBase *>(core_.arena()->getTensor(BufferId::DSV41_PREFIX_SLOTS)), BufferId::DSV41_PREFIX_SLOTS,
                         static_cast<std::size_t>(prefixSlots()) * DeepSeekV41PrefixSlotLayout(layout).words * 4});
    }
    if (c.default_device.is_gpu())
    {
        const auto map = core_.arena()->getSharedTensor(BufferId::DSV41_TOKEN_MAP);
        const auto &source = c.deepseek_v41->engram.tokenMap;
        if (!map || map->numel() != source.size()) throw std::logic_error("DeepSeek-V4.1 token map differs from its admitted extent");
        std::ranges::copy(source, static_cast<std::int32_t *>(map->raw_mutable_data()));
        TransferEngine::allocateDeviceStorage(map.get(), c.default_device);
        if (const auto result = TransferEngine::instance().upload(map.get(), c.default_device); !result.success)
            throw std::runtime_error("DeepSeek-V4.1 token map upload failed: " + result.error);
        for (const auto id : {BufferId::DSV41_ENGRAM_LOOKUP_STATE, BufferId::DSV41_CHUNK_WORDS})
        {
            const auto words = core_.arena()->getSharedTensor(id);
            TransferEngine::allocateDeviceStorage(words.get(), c.default_device);
            llaminar::v2::kernels::KernelFactory::createDeepSeekV4(c.default_device)->zeroBank(words->gpu_data_ptr(), words->size_bytes(), publicationStream);
            TransferEngine::publishDeviceWrite(words.get(), c.default_device, publicationStream);
        }
    }
    cache.attachAuxiliaryState(std::make_unique<DeepSeekV41AuxiliaryState>(cache, c.default_device, std::move(banks), std::move(slots)), publicationStream);
}
} // namespace llaminar2

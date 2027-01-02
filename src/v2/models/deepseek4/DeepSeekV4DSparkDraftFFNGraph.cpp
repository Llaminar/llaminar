/**
 * @file DeepSeekV4DSparkDraftFFNGraph.cpp
 * @brief Use the native CPU expert stages for a manifest-owned DSpark draft block.
 *
 * The route and expert stages share one participant-local engine. Shared and
 * routed expert results join before the HC write, which retires the scratch.
 */
#include "DeepSeekV4DSparkDraftFFNGraph.h"
#include "DeepSeekV4BufferId.h"

#include "execution/compute_stages/stages/MoEExpertComputeStage.h"
#include "execution/compute_stages/stages/MoERoutingStage.h"
#include "execution/compute_stages/stages/ResidualAddStage.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4PrimitiveStage.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "loaders/ExpertGemmRegistry.h"
#include "memory/BufferArena.h"
#include "tensors/Tensors.h"

#include <stdexcept>

namespace llaminar2::deepseek4
{
namespace
{
using S = DrafterStageWeight;
using Ops = DeepSeekV4PrimitiveStage;

/** @brief Report a broken FFN declaration instead of selecting another expert path. */
void require(bool valid, const char *why)
{
    if (!valid) throw std::invalid_argument(std::string("DeepSeek-V4 DSpark CPU draft FFN: ") + why);
}

/** @brief Validate an exact FP32 role on the original CPU arena. */
FloatBinding root(const BufferArena &arena, BufferId id, DeviceId device, std::size_t rows, std::size_t width)
{
    auto *t = dynamic_cast<TensorBase *>(arena.getTensor(id));
    require(t && t->home_device() == device && t->raw_data() && !t->is_view() && t->transferStorageOwner() == t &&
            t->native_type() == TensorType::FP32 && t->shape() == std::vector<std::size_t>{rows, width},
            "missing original CPU draft FFN arena root");
    return {*t, id};
}

/** @brief Keep the native FFN stages on their admitted fixed draft row envelope. */
template <class Stage>
class ExactFFNStage final : public Stage
{
public:
    /** @brief Retain the prepared expert store for this stage's exact logical invocation. */
    ExactFFNStage(typename Stage::Params params, int rows, std::shared_ptr<const DeepSeekV4PreparedDrafter> owner)
        : Stage(std::move(params)), rows_(rows), owner_(std::move(owner)) {}
    /** @return Scratch for the fixed draft block, never the main prefill envelope. */
    WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override
    { return Stage::getWorkspaceRequirements(rows_, 0, 0); }
private:
    int rows_; ///< Immutable block extent, not the number of proposals eventually considered.
    std::shared_ptr<const DeepSeekV4PreparedDrafter> owner_; ///< Pins original engines and coefficients.
};
} // namespace

std::array<GraphArenaStorageEntry, 7> makeDSparkCPUDraftFFNWorkspace(
    const DeepSeekV4DrafterManifest &m, DeviceId device)
{
    require(device.is_cpu() && device.is_valid(), "workspace requires its original CPU participant");
    const auto &g = m.block();
    const auto scratch = [&](BufferId id, int width) -> GraphArenaStorageEntry {
        return {id, {.name = deepseek4::bufferIdName(id), .role = BufferRole::SCRATCH,
            .shape = {static_cast<std::size_t>(m.blockSize()), static_cast<std::size_t>(width)},
            .tensor_type = BufferTensorType::FP32, .device = device}};
    };
    return {scratch(deepseek4::DSPARK_ROUTE_IDS, g.selectedExperts), scratch(deepseek4::DSPARK_ROUTE_WEIGHTS, g.selectedExperts),
        scratch(deepseek4::DSPARK_ROUTED, m.hidden()), scratch(deepseek4::DSPARK_SHARED, m.hidden()), scratch(deepseek4::DSPARK_COMBINED, m.hidden()),
        scratch(deepseek4::DSPARK_SHARED_GATE, g.sharedWidth), scratch(deepseek4::DSPARK_SHARED_UP, g.sharedWidth)};
}

std::string DSparkCPUDraftFFNGraph::append(ComputeGraph &graph, const std::string &predecessor,
    const std::string &prefix, std::shared_ptr<const DeepSeekV4PreparedDrafter> sidecar,
    std::size_t layer, const BufferArena &arena, int activeRows)
{
    const auto &m = sidecar->manifest();
    const auto &g = m.block();
    const auto &policy = m.stagePolicy(layer);
    const auto device = sidecar->device();
    const int arenaRows = m.blockSize(), hidden = m.hidden();
    const int rows = activeRows > 0 ? activeRows : arenaRows;
    require(rows > 0 && rows <= arenaRows, "draft FFN active rows must lie in [1, blockSize]");
    auto &store = *sidecar->manager_->preparedWeightStore();
    const auto &experts = sidecar->manager_->expertGemmRegistry();

    const auto weight = [&](S role) -> const WeightBinding & { return sidecar->stage(layer, role); };
    const auto gain = [&](S role) { return ImmutableWeightBinding(*weight(role).tensor); };
    const auto &gate = weight(S::SharedGate), &up = weight(S::SharedUp), &down = weight(S::SharedDown);
    for (const auto *w : {&gate, &up, &down})
        require(w->prepared && w->prepared->device == device && w->prepared->binding_id == w->binding_id && store.gemmKernel(*w->prepared),
                "shared FFN must use its original prepared projection");

    const auto f = [&](BufferId id, int width) { return root(arena, id, device, arenaRows, width); };
    const auto trunk = f(deepseek4::DSPARK_TRUNK, g.hcWidth), mixes = f(deepseek4::DSPARK_HC_MIX, g.hcMix);
    const auto post = f(deepseek4::DSPARK_HC_POST, g.hc), comb = f(deepseek4::DSPARK_HC_COMB, g.hc * g.hc), norm = f(deepseek4::DSPARK_NORMALIZED, hidden);
    const auto routeIds = f(deepseek4::DSPARK_ROUTE_IDS, g.selectedExperts), routeWeights = f(deepseek4::DSPARK_ROUTE_WEIGHTS, g.selectedExperts);
    const auto routedOut = f(deepseek4::DSPARK_ROUTED, hidden), sharedOut = f(deepseek4::DSPARK_SHARED, hidden), combined = f(deepseek4::DSPARK_COMBINED, hidden);
    const auto gateScratch = f(deepseek4::DSPARK_SHARED_GATE, g.sharedWidth), upScratch = f(deepseek4::DSPARK_SHARED_UP, g.sharedWidth);

    const auto pipeline = std::make_shared<MoERoutedPipelineKernelOwner>();
    MoEExpertComputeStage::Params routed;
    routed.device_id = device;
    routed.input = norm.tensor;
    routed.seq_len = rows;
    routed.d_model = hidden;
    routed.num_experts = g.experts;
    routed.top_k = g.selectedExperts;
    routed.routed_pipeline_kernel_owner = pipeline;
    routed.expert_intermediate = g.expertWidth;
    routed.swiglu_activation = policy.routed;
    routed.persistent_weight_owner = sidecar->frozen_.physicalMemoryOwner();
    routed.expert_weight_resolution_policy = MoEExpertWeightResolutionPolicy::PreparedRegistryOnly;
    routed.layer_idx = static_cast<int>(layer);
    routed.routed_row_execution_policy = RoutedExpertRowExecutionPolicy::FullyReplicatedLocal;
    routed.participant_count = 1;
    routed.prepared_gate_gemm.reserve(g.experts);
    routed.prepared_up_gemm.reserve(g.experts);
    routed.prepared_down_gemm.reserve(g.experts);
    using Role = ExpertGemmRegistry::WeightRole;
    for (int e = 0; e < g.experts; ++e)
    {
        const auto engine = [&](Role role) {
            auto *prepared = experts.getEngine(device, m.sourceLayer(layer), e, role);
            require(prepared != nullptr, "original prepared expert triplet is incomplete");
            return prepared;
        };
        routed.prepared_gate_gemm.push_back(engine(Role::GATE));
        routed.prepared_up_gemm.push_back(engine(Role::UP));
        routed.prepared_down_gemm.push_back(engine(Role::DOWN));
    }
    routed.routing_indices = routeIds.tensor;
    routed.routing_weights = routeWeights.tensor;
    routed.routing_indices_buffer_id = routeIds.buffer;
    routed.routing_weights_buffer_id = routeWeights.buffer;
    routed.output = routedOut.tensor;
    routed.input_buffer_id = norm.buffer;
    routed.output_buffer_id = routedOut.buffer;

    MoERoutingStage::Params route;
    route.device_id = device;
    route.input = norm.tensor;
    route.seq_len = rows;
    route.d_model = hidden;
    route.gate_weights = weight(S::Router).tensor;
    route.num_experts = g.experts;
    route.top_k = g.selectedExperts;
    route.norm_topk_prob = true;
    route.layer_idx = static_cast<int>(layer);
    route.collect_device_runtime_histogram = false;
    route.routed_row_execution_policy = RoutedExpertRowExecutionPolicy::FullyReplicatedLocal;
    route.routed_pipeline_kernel_owner = pipeline;
    route.scoring_function = MoERouterScoringPolicy::Function::SqrtSoftplus;
    route.scoring_selection_bias = weight(S::RouterBias).tensor;
    route.scoring_route_scale = g.routeScale;
    route.output_indices = routeIds.tensor;
    route.output_weights = routeWeights.tensor;
    route.input_buffer_id = norm.buffer;
    route.output_indices_buffer_id = routeIds.buffer;
    route.output_weights_buffer_id = routeWeights.buffer;

    SharedExpertFFNStage::Params shared;
    shared.device_id = device;
    shared.input = norm.tensor;
    shared.gate_w = gate.tensor;
    shared.up_w = up.tensor;
    shared.down_w = down.tensor;
    shared.output = sharedOut.tensor;
    shared.gate_scratch = gateScratch.tensor;
    shared.up_scratch = upScratch.tensor;
    shared.seq_len = rows;
    shared.d_model = hidden;
    shared.intermediate = g.sharedWidth;
    shared.swiglu_activation = policy.shared;
    shared.input_buffer_id = norm.buffer;
    shared.output_buffer_id = sharedOut.buffer;
    shared.gate_scratch_buffer_id = gateScratch.buffer;
    shared.up_scratch_buffer_id = upScratch.buffer;
    shared.prepared_ref_gate = gate.prepared;
    shared.prepared_ref_up = up.prepared;
    shared.prepared_ref_down = down.prepared;
    shared.prepared_store = &store;

    const auto add = [&](const char *name, std::unique_ptr<IComputeStage> stage, std::initializer_list<std::string> deps) {
        const auto node = prefix + name;
        graph.addNode(node, std::move(stage), device);
        for (const auto &dep : deps) graph.addDependency(node, dep);
        return node;
    };
    const auto primitive = [&](const char *name, Ops::Operation op, std::initializer_list<std::string> deps) {
        return add(name, std::make_unique<Ops>(Ops::Params{
            .device_id = device, .rows = {rows, std::nullopt}, .operation = std::move(op)}), deps);
    };
    const auto mix = primitive(".ffn_hc_mix", Ops::GroupedProjection{1, g.hcMix, g.hcWidth,
        DeepSeekV4NativeWeightBinding(*weight(S::HCFFNFn).tensor), trunk, mixes}, {predecessor});
    const auto normed = primitive(".ffn_hc_read", Ops::HCRead{.hc = g.hc, .hidden = hidden, .head = false,
        .normEps = m.normEps(), .hcEps = g.hcEps, .outputEps = m.normEps(), .sinkhornIters = g.sinkhornIterations,
        .trunk = trunk, .mixes = mixes, .scale = gain(S::HCFFNScale), .base = gain(S::HCFFNBase), .gain = gain(S::FFNNorm),
        .mixed = std::nullopt, .output = norm, .post = post, .comb = comb}, {mix});
    const auto routing = add(".ffn_route", std::make_unique<ExactFFNStage<MoERoutingStage>>(std::move(route), rows, sidecar), {normed});
    const auto routedReady = add(".ffn_routed", std::make_unique<ExactFFNStage<MoEExpertComputeStage>>(std::move(routed), rows, sidecar), {routing});
    const auto sharedReady = add(".ffn_shared", std::make_unique<ExactFFNStage<SharedExpertFFNStage>>(std::move(shared), rows, sidecar), {normed});
    const auto joined = add(".ffn_merge", std::make_unique<ResidualAddStage>(ResidualAddStage::Params{
        .device_id = device, .input = routedOut.tensor, .residual = sharedOut.tensor, .output = combined.tensor,
        .num_elements = static_cast<std::size_t>(rows) * hidden, .input_buffer_id = routedOut.buffer,
        .residual_buffer_id = sharedOut.buffer, .output_buffer_id = combined.buffer}), {routedReady, sharedReady});
    return primitive(".ffn_hc_write", Ops::HCWrite{g.hc, hidden, combined, post, comb, trunk, trunk}, {joined});
}

std::string DSparkCPUDraftFFNGraph::appendBlocks(ComputeGraph &graph, const std::string &predecessor,
    std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, const BufferArena &arena,
    const std::int32_t *step, int terminalActiveRows)
{
    require(owner && owner->device().is_cpu() && graph.getNode(predecessor) && arena.isAllocated(),
            "complete CPU draft needs its original prepared owner, predecessor and arena");
    const auto &m = owner->manifest();
    const int blockRows = m.blockSize();
    const int lastLayerRows = (terminalActiveRows > 0 && !step) ? terminalActiveRows : blockRows;
    require(lastLayerRows > 0 && lastLayerRows <= blockRows,
            "terminal active draft rows must lie in [1, blockSize]");
    for (const auto &[id, spec] : makeDSparkCPUDraftFFNWorkspace(m, owner->device()))
        (void)root(arena, id, owner->device(), spec.shape[0], spec.shape[1]);
    auto edge = predecessor;
    // The FFN terminal joins both experts and retires the shared roots before
    // the next attention site reads its own immutable ring segment.
    // Track 113 tight_rows: layers 0..stages-2 keep all blockRows; only the terminal layer trims to lastLayerRows.
    for (std::size_t layer = 0; layer < m.stages(); ++layer)
    {
        const auto prefix = "dspark.draft." + std::to_string(layer);
        const int layerRows = (layer + 1u == m.stages()) ? lastLayerRows : blockRows;
        edge = DSparkCPUDraftAttentionGraph::append(graph, edge, prefix, owner, layer, arena, step, layerRows);
        edge = append(graph, edge, prefix, owner, layer, arena, layerRows);
    }
    return edge;
}
} // namespace llaminar2::deepseek4

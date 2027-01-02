/**
 * @file DeepSeekV4VerifierAttentionGraph.h
 * @brief Exact-width prepared target attention fragment for the DSpark verifier.
 *
 * This builder orders existing projections and rotary/QAT stages around the
 * tentative bank reader. The enclosing target layer supplies its original HC
 * pre-normalization edge and consumes the original-shape output projection.
 * Neither the fragment nor its M=1 anchor-only member can advance the cache.
 */
#pragma once

#include "DeepSeekV4VerifierBankGraph.h"
#ifdef HAVE_CUDA
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4DecodeIngressLowering.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4VerifierPreSumLowering.h"
#endif
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4PrimitiveStage.h"

#include <limits>

namespace llaminar2::deepseek4
{
/** @return Canonical identity of the original target projection roles in the composed layer. */
[[nodiscard]] inline std::string deepSeekV4VerifierProjectionPrefix(int originalLayer)
{ return "dspark.target." + std::to_string(originalLayer) + ".projection."; }

/** @brief Stable graph roots supplied by the existing target activation owner. */
struct DeepSeekV4VerifierAttentionRoots
{
    BufferId normalized;    ///< Original residual read after its HC/RMS producer.
    BufferId lowRankQuery;
    BufferId query;
    BufferId key;
    BufferId indexerQuery;  ///< CSA-only roles are unbound in other layers.
    BufferId indexerWeights;
    BufferId attended;
    BufferId lowRankOutput;
    BufferId output;
};

/** @brief Native attention completion, tentative producers and CUDA grid members used by the enclosing layer. */
struct DeepSeekV4VerifierAttentionLayerEdges
{
    DeepSeekV4VerifierBankProducers tentative;
    std::string output;
    std::string ingress, lowRank; ///< CUDA: the joined projections and the first half of the output projection.
};

/**
 * @brief Append the original target projections with M=1-equivalent arithmetic and no bank writes.
 * @param graph Existing participant-local verifier layer graph.
 * @param arena Same prebound original roots used by the residual and output owners.
 * @param workspace Sealed pending geometry of the serial exact-width family.
 * @param model Authenticated original target configuration.
 * @param localModelLayer Index in this model's local policy view.
 * @param participantLayer Index in the participant's pending banks.
 * @param original Borrowed committed bank declarations for the matching global target layer.
 * @param weights That original layer's frozen bindings, not DSpark projections or converted copies.
 * @param store Original target prepared GEMM owner.
 * @param rows Exact active target rows, including the anchor.
 * @param frontier Borrowed pre-transaction controller word, ordered before this fragment.
 * @param positions Exact native absolute position rows packed by the same transaction.
 * @param roots Original typed arena roles resolved before execution.
 * @param normalizedReady Original HC pre-normalization's completion edge.
 * @param decodeRows Present on a CUDA participant whose verifier rows run as ordinary decode rows: the storage of the committed index keys,
 *        which also decides how the index query is rounded.
 * @return Projected attention and all tentative bank producer receipts for the parent.
 */
[[nodiscard]] inline DeepSeekV4VerifierAttentionLayerEdges appendDeepSeekV4VerifierAttentionLayer(
    ComputeGraph &graph, BufferArena &arena, const DeepSeekV4VerifierWorkspace &workspace,
    const DeepSeekV4Config &model, int localModelLayer, std::size_t participantLayer,
    const DeepSeekV4AuxiliaryState::ReadLayer &original, const DeepSeekV4LayerWeights<const WeightBinding *> &weights,
    PreparedWeightStore &store, int rows, NativeIntInput frontier, NativeIntInput positions,
    const DeepSeekV4VerifierAttentionRoots &roots, const std::string &normalizedReady,
    std::optional<IndexerStorage> decodeRows = std::nullopt,
    const std::int32_t *liveRows = nullptr)
{
    using Ops = DeepSeekV4PrimitiveStage;
    const auto device = workspace.geometry().device;
    const auto &policy = model.layer(localModelLayer);
    const auto require = [](bool ok, const char *why) {
        if (!ok) throw std::invalid_argument(std::string("DeepSeek-V4 verifier projections: ") + why);
    };
    const auto *norm = graph.getNode(normalizedReady);
#ifdef HAVE_CUDA
    const bool nativeIngress = device.is_cuda();
#else
    constexpr bool nativeIngress = false;
#endif
    require((device.is_cpu() || nativeIngress) && norm && norm->device == device && original.layer >= 0 && rows > 0 && rows <= workspace.geometry().maxRows &&
            positions.owner == device && positions.data && positions.capacity >= static_cast<std::size_t>(rows) &&
            (!nativeIngress || positions.capacity == static_cast<std::size_t>(rows)),
            "missing original normalized edge or exact native coordinate rows");
    const auto layerPrefix = "blk." + std::to_string(original.layer) + ".";
    const auto prefix = deepSeekV4VerifierProjectionPrefix(original.layer);
    const auto weight = [&](const WeightBinding *source, std::string_view suffix) -> const WeightBinding & {
        require(source && source->tensor && source->immutable && source->identity.model_id == store.modelId() &&
                source->identity.layer == original.layer && source->identity.canonical_name == layerPrefix + std::string(suffix),
                "frozen operand does not belong to the original target layer and store");
        return *source;
    };
    const auto view = [&](BufferId id) -> FloatBinding {
        auto *root = dynamic_cast<TensorBase *>(arena.getTensor(id));
        require(root && root->native_type() == TensorType::FP32 && root->transferStorageOwner() == root &&
                root->home_device() == device, "required original participant FP32 activation role is absent");
        return {*root, id};
    };
    const auto matrix = [&](BufferId id, std::size_t columns) {
        const auto binding = view(id);
        const auto &shape = binding.tensor->shape();
        require(shape.size() == 2 && shape[0] >= static_cast<std::size_t>(rows) && shape[1] == columns,
                "compressed projection cannot reinterpret the original activation row stride");
        return FP32ArenaReshape::fromArenaRange(arena, id, {static_cast<std::size_t>(rows), columns}, 0, device);
    };
    const auto project = [&](const char *name, const WeightBinding &w, BufferId input, BufferId output, const std::string &dep) {
        const auto &shape = w.tensor->shape();
        const auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
        require(shape.size() == 2 && shape[0] > 0 && shape[0] <= limit && shape[1] > 0 && shape[1] <= limit &&
                w.prepared && w.prepared->model_id == store.modelId() && w.prepared->device == device &&
                w.prepared->binding_id == w.binding_id && store.gemmKernel(*w.prepared) && input != output,
                "projection needs its original prepared matrix and disjoint FP32 intervals");
        auto in = matrix(input, shape[1]), out = matrix(output, shape[0]);
        const auto node = prefix + name;
        graph.addNode(node, std::make_unique<GEMMArenaReshapeStage>(GEMMStage::Params{
            .device_id = device, .B = w.tensor, .m = rows, .n = static_cast<int>(shape[0]), .k = static_cast<int>(shape[1]),
            .gemm_context = GemmContext::ATTN, .force_decode_equivalent_verifier_prefill = true,
            .prepared_ref = w.prepared, .prepared_store = &store}, std::move(in), std::move(out)), device);
        graph.addDependency(node, dep);
        return node;
    };
    const auto primitive = [&](const char *name, Ops::Operation operation, const std::string &dep) {
        const auto node = prefix + name;
        const auto live = liveRows ? std::optional<IntInput>{NativeIntInput{device, liveRows, 1}} : std::nullopt;
        graph.addNode(node, std::make_unique<Ops>(Ops::Params{.device_id = device, .rows = {rows, live},
            .operation = std::move(operation)}), device);
        graph.addDependency(node, dep);
        return node;
    };
    const auto coordinate = policy.rope.ropeDim > 0 ? std::optional{IntInput(positions)} : std::nullopt;
    RopePolicy unrotated;
    unrotated.ropeDim = 0;
    const int localHeads = workspace.geometry().heads, hd = model.headDim();
    const float eps = model.normEps();
    const auto qa = project("q_a", weight(weights.q_a, "attn_q_a.weight"), roots.normalized, roots.lowRankQuery, normalizedReady);
    const auto qNorm = primitive("q_a_norm", Ops::HeadNormRope{1, model.qLoraRank(), true, eps,
        ImmutableWeightBinding(*weight(weights.q_a_norm, "attn_q_a_norm.weight").tensor), unrotated,
        false, ActivationQuant::None, std::nullopt, view(roots.lowRankQuery)}, qa);
    const auto qb = project("q_b", weight(weights.q_b, "attn_q_b.weight"), roots.lowRankQuery, roots.query, qNorm);
    const auto queryReady = primitive("q_rotary", Ops::HeadNormRope{localHeads, hd, true, eps, std::nullopt,
        policy.rope, false, ActivationQuant::None, coordinate, view(roots.query)}, qb);
    // One prepared projection workspace belongs to this participant. Order
    // projections at their owner boundary without splitting the input rows.
    const auto kv = project("kv", weight(weights.kv, "attn_kv.weight"), roots.normalized, roots.key, queryReady);
    const auto keyReady = primitive("kv_rotary_qat", Ops::HeadNormRope{1, hd, true, eps,
        ImmutableWeightBinding(*weight(weights.kv_norm, "attn_kv_a_norm.weight").tensor), policy.rope,
        false, ActivationQuant::FP8NopeBF16Rope, coordinate, view(roots.key)}, kv);
    std::optional<DeepSeekV4VerifierQueryInputs::Indexer> indexer;
    auto projectionFence = keyReady;
#ifdef HAVE_CUDA
    std::optional<std::string> indexQueryGemm;
#endif
    if (policy.ratio == 4)
    {
        const auto iq = project("idx_q", weight(weights.indexer_q_b, "indexer.attn_q_b.weight"), roots.lowRankQuery, roots.indexerQuery, keyReady);
        const auto iqReady = primitive("idx_rotary_qat", Ops::HeadNormRope{model.indexerHeads(), model.indexerHeadDim(), false,
            eps, std::nullopt, policy.rope, false, decodeRows && PackedIndexerKeyFormat{model.indexerHeadDim(), *decodeRows}.fp8()
                ? ActivationQuant::HadamardE4M3 : ActivationQuant::HadamardFP4, coordinate, view(roots.indexerQuery)}, iq);
        const auto iw = project("idx_w", weight(weights.indexer_proj, "indexer.proj.weight"), roots.normalized, roots.indexerWeights, iqReady);
        indexer.emplace(view(roots.indexerQuery), view(roots.indexerWeights), iqReady, iw);
        projectionFence = iw;
#ifdef HAVE_CUDA
        indexQueryGemm = iq;
#endif
    }
    auto pending = appendDeepSeekV4CPUVerifierBankAttention(graph, arena, workspace, model, localModelLayer, participantLayer,
        original, weights, store, rows, frontier, {roots.normalized, projectionFence, view(roots.key), keyReady},
        {view(roots.query), view(roots.attended), queryReady, indexer}, decodeRows);
#ifdef HAVE_CUDA
    if (nativeIngress)
    {
        const GraphComposer composer(graph);
        DecodeIngressRegion region{composer.ref(normalizedReady), composer.ref(qa), composer.ref(qNorm),
            composer.ref(qb), composer.ref(queryReady), composer.ref(kv), composer.ref(keyReady)};
        const auto carryRegion = [&](const DeepSeekV4VerifierBankProducers::ProjectionEdges &edges) {
            return DecodeCompressorRegion{composer.ref(edges.kv), composer.ref(edges.score), std::nullopt};
        };
        if (pending.attentionProjection) region.compressor = carryRegion(*pending.attentionProjection);
        if (indexer)
        {
            require(pending.indexerProjection && indexQueryGemm, "missing original CSA projection region");
            region.indexer = DecodeIndexerRegion{carryRegion(*pending.indexerProjection),
                composer.ref(indexer->weightsReady), composer.ref(*indexQueryGemm), composer.ref(indexer->queryReady)};
        }
        // Keep pack, compression and sparse consumers outside the projection cut.
        // Region retirement redirects those edges to the one native producer.
        lowerAttentionIngress(graph, ExactVerifierIngressRows{rows, positions, liveRows}, std::move(region));
        if (pending.attentionProjection) *pending.attentionProjection = {queryReady, queryReady};
        if (pending.indexerProjection) *pending.indexerProjection = {queryReady, queryReady};
    }
#endif
    const auto &outputA = weight(weights.output_a, "attn_output_a.weight");
    const auto &aShape = outputA.tensor->shape();
    const int rank = model.outputLoraRank();
    require(aShape.size() == 2 && rank > 0 && aShape[0] % static_cast<std::size_t>(rank) == 0 && aShape[0] / rank > 0 &&
            aShape[0] / rank <= static_cast<std::size_t>(model.outputGroups()), "grouped native output projection has foreign rows");
    const int groups = static_cast<int>(aShape[0] / rank);
    require(localHeads <= std::numeric_limits<int>::max() / hd && localHeads * hd % groups == 0 &&
            aShape[1] == static_cast<std::size_t>(localHeads * hd / groups), "output grouping differs from original local head stride");
    const auto low = primitive("wo_a", Ops::GroupedProjection{groups, rank, localHeads * hd / groups,
        DeepSeekV4NativeWeightBinding(*outputA.tensor), view(roots.attended), view(roots.lowRankOutput)}, pending.attention);
    const auto &wo = weight(weights.output_b, "attn_output_b.weight");
    if (!nativeIngress)
        return {std::move(pending), project("wo_b", wo, roots.lowRankOutput, roots.output, low)};
#ifdef HAVE_CUDA
    const auto &shape = wo.tensor->shape();
    require(shape.size() == 2 && shape[0] == static_cast<std::size_t>(model.hidden()) &&
        shape[1] == static_cast<std::size_t>(groups)*rank && wo.prepared && wo.prepared->device == device &&
        wo.prepared->model_id == store.modelId() && wo.prepared->binding_id == wo.binding_id && store.gemmKernel(*wo.prepared),
        "CUDA verifier output lost the original prepared Wo matrix");
    const auto out = prefix + "wo_b";
    graph.addNode(out, std::make_unique<GEMMStage>(GEMMStage::Params{.device_id = device,
        .A = view(roots.lowRankOutput).tensor, .B = wo.tensor, .C = view(roots.output).tensor, .m = rows,
        .n = model.hidden(), .k = static_cast<int>(shape[1]), .a_buffer_id = roots.lowRankOutput,
        .c_buffer_id = roots.output, .prepared_ref = wo.prepared, .prepared_store = &store}), device);
    graph.addDependency(out, low);
    // The layer joins these stages into one grid as soon as the previous FFN is attached to the ingress.
    return {std::move(pending), out, queryReady, low};
#else
    throw std::logic_error("CUDA verifier output is not compiled");
#endif
}

/**
 * @brief Join the first half of an appended CUDA layer into its one cooperative grid.
 * @param graph Cold graph that still holds every member of the layer.
 * @param device CUDA participant of the layer.
 * @param rows Exact rows of this verifier graph.
 * @param layer Edges returned by appendDeepSeekV4VerifierAttentionLayer().
 * @param decodeRows The memory of rows that run as ordinary decode rows, when the layer was appended that way.
 * @note The grid completes the previous layer's FFN. Attach that FFN to the ingress before this call.
 */
inline void joinDeepSeekV4VerifierFirstHalf(ComputeGraph &graph, DeviceId device, int rows,
    const DeepSeekV4VerifierAttentionLayerEdges &layer
#ifdef HAVE_CUDA
    , std::optional<VerifierDecodeRows> decodeRows = std::nullopt
#endif
    )
{
#ifdef HAVE_CUDA
    const GraphComposer composer(graph);
    const auto optional = [&](const std::optional<std::string> &name) {
        return name ? std::optional{composer.ref(*name)} : std::nullopt;
    };
    const auto &banks = layer.tentative;
    lowerVerifierPreSum(graph, device, rows, {composer.ref(layer.ingress),
        decodeRows ? std::nullopt : std::optional{composer.ref(banks.raw)},
        optional(banks.attentionCompressor), optional(banks.indexerCompressor), optional(banks.selection),
        composer.ref(banks.attention), composer.ref(layer.lowRank), composer.ref(layer.output), std::move(decodeRows)});
#else
    (void)graph; (void)device; (void)rows; (void)layer;
    throw std::logic_error("CUDA verifier output is not compiled");
#endif
}
} // namespace llaminar2::deepseek4

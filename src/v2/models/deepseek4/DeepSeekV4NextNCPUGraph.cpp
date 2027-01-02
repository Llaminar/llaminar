/**
 * @file DeepSeekV4NextNCPUGraph.cpp
 * @brief Compose the NextN context append and proposal step from prepared CPU operands.
 */
#include "DeepSeekV4NextNCPUGraph.h"
#include "DeepSeekV4BufferId.h"

#include "DeepSeekV4DSparkCPUExactProjectionStage.h"
#include "execution/compute_stages/stages/EmbeddingStage.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4PrimitiveStage.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "kernels/common/SamplingMath.h"
#include "kernels/cpu/sampling/CPUSamplerPrimitives.h"
#include "kernels/deepseek4/DeepSeekV4DSparkVerification.h"
#include "kernels/deepseek4/DeepSeekV4NextNKernels.h"
#include "memory/BufferArena.h"
#include "tensors/Tensors.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>

namespace llaminar2::deepseek4
{
namespace
{
using B = BufferId;
using G = DrafterGlobalWeight;
using S = DrafterStageWeight;
using Ops = DeepSeekV4PrimitiveStage;
using Drafter = DeepSeekV4PreparedDrafter;

/** @brief Report a broken NextN graph contract. */
void require(bool valid, const char *why)
{
    if (!valid) throw std::invalid_argument(std::string("DeepSeek-V4 NextN CPU graph: ") + why);
}

/** @return One original admitted CPU arena root. */
TensorBase &root(const BufferArena &arena, B id, DeviceId device)
{
    auto *t = dynamic_cast<TensorBase *>(arena.getTensor(id));
    require(t && t->home_device() == device && t->raw_data() && !t->is_view() && t->transferStorageOwner() == t,
        "missing original CPU arena root");
    return *t;
}

/** @return Mutable FP32 or INT32 storage of one root. */
template <class T> T *cells(const BufferArena &arena, B id, DeviceId device)
{
    auto &t = root(arena, id, device);
    require(t.native_type() == (std::is_same_v<T, float> ? TensorType::FP32 : TensorType::INT32), "arena root has another type");
    return static_cast<T *>(t.raw_mutable_data());
}

/** @brief One arena declaration. */
GraphArenaStorageEntry entry(B id, DeviceId device, std::size_t rows, std::size_t columns, BufferTensorType type, BufferRole role)
{
    return {id, {.name = deepseek4::bufferIdName(id), .role = role, .shape = {rows, columns}, .tensor_type = type, .device = device}};
}

/** @brief A small host operation with a declared arena contract and immutable captured operands. */
class NextNStage final : public IComputeStage
{
public:
    NextNStage(std::shared_ptr<const Drafter> owner, const char *name, ComputeStageType type, StageBufferContract contract,
        std::function<void()> run)
        : IComputeStage(owner->device()), owner_(std::move(owner)), name_(name), type_(type), contract_(std::move(contract)),
          run_(std::move(run)) {}
    /** @brief Run the bound operation on the owning CPU participant. */
    bool execute(IDeviceContext *context) override
    {
        if (!ensureContext(context, name_)) return false;
        run_();
        return true;
    }
    ComputeStageType type() const override { return type_; }
    std::string name() const override { return name_; }
    bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::CPU; }
    StageBufferContract bufferContract() const override { return contract_; }
    /** @return A first token or an empty tail legitimately leaves zero rows. */
    bool allowsZeroOutput() const override { return true; }

protected:
    StageDumpInfo buildDumpInfoImpl() const override { return {}; }

private:
    std::shared_ptr<const Drafter> owner_; ///< Pins the gains read by run_.
    const char *name_;
    ComputeStageType type_;
    StageBufferContract contract_;
    std::function<void()> run_;
};

/** @brief Token lookup whose row tokens come from an arena root written by the same graph. */
class RowEmbeddingStage final : public EmbeddingStage
{
public:
    using EmbeddingStage::EmbeddingStage;
    StageBufferContract bufferContract() const override
    { return EmbeddingStage::bufferContract().addInput(deepseek4::NEXTN_ROW_TOKENS, "INT32"); }
};

/** @brief Shared node factory of both graphs. */
class Builder
{
public:
    Builder(ComputeGraph &graph, std::shared_ptr<const Drafter> owner, const BufferArena &arena, std::string prefix)
        : graph(graph), owner(std::move(owner)), arena(arena), prefix(std::move(prefix)), device(this->owner->device()),
          m(this->owner->manifest()) {}

    std::string add(const char *name, std::unique_ptr<IComputeStage> stage, const std::optional<std::string> &after)
    {
        const auto node = prefix + name;
        graph.addNode(node, std::move(stage), device);
        if (after) graph.addDependency(node, *after);
        return node;
    }
    std::string host(const char *name, ComputeStageType type, StageBufferContract contract, std::function<void()> run,
        const std::optional<std::string> &after)
    { return add(name, std::make_unique<NextNStage>(owner, name, type, std::move(contract), std::move(run)), after); }
    std::string primitive(const char *name, int rows, Ops::Operation op, const std::string &after)
    {
        return add(name, std::make_unique<Ops>(Ops::Params{.device_id = device, .rows = {rows, std::nullopt},
            .operation = std::move(op)}), after);
    }
    FloatBinding f(B id) const { return FloatBinding(root(arena, id, device), id); }
    float *floats(B id) const { return cells<float>(arena, id, device); }
    std::int32_t *ints(B id) const { return cells<std::int32_t>(arena, id, device); }
    const float *gain(G role) const
    {
        const auto *t = owner->global(role).tensor;
        require(t->native_type() == TensorType::FP32 && t->raw_data(), "RMS gain is not resident FP32");
        return static_cast<const float *>(t->raw_data());
    }
    std::string project(const char *name, const WeightBinding &w, PreparedWeightStore &store, B input, B output, int rows,
        const std::string &after)
    {
        require(w.prepared && w.prepared->device == device && w.prepared->binding_id == w.binding_id && store.gemmKernel(*w.prepared),
            "projection has no original prepared matrix");
        return add(name, std::make_unique<DSparkCPUExactProjectionStage>(GEMMStage::Params{.device_id = device,
            .A = f(input).tensor, .B = w.tensor, .C = f(output).tensor, .m = rows, .n = static_cast<int>(w.tensor->shape()[0]),
            .k = static_cast<int>(w.tensor->shape()[1]), .a_buffer_id = input, .c_buffer_id = output,
            .prepared_ref = w.prepared, .prepared_store = &store}, owner), after);
    }

    /**
     * @brief Lower token rows and residuals to the layer's input residual in NEXTN_CONTEXT_TRUNK.
     * @param leading Residual of row 0, or nullptr if `residuals` starts there.
     */
    std::string input(PreparedWeightStore &store, TensorBase &embedding, int rows, const float *leading, const float *residuals,
        B residualRoot, const std::string &after)
    {
        const auto &g = m.block();
        const auto embedded = add(".embedding", std::make_unique<RowEmbeddingStage>(EmbeddingStage::Params{.device_id = device,
            .embed_table = &embedding, .token_ids = ints(deepseek4::NEXTN_ROW_TOKENS), .output = f(deepseek4::NEXTN_EMBEDDING).tensor,
            .num_tokens = rows, .d_model = m.hidden(), .vocab_size = g.vocab, .local_vocab_size = g.vocab,
            .output_buffer_id = deepseek4::NEXTN_EMBEDDING}), after);
        const NextNJoinArgs join{.rows = rows, .hc = g.hc, .hidden = m.hidden(), .normEps = m.normEps(),
            .positions = ints(deepseek4::NEXTN_ROW_POSITIONS), .embedding = floats(deepseek4::NEXTN_EMBEDDING), .leading = leading,
            .residuals = residuals, .embeddingGain = gain(G::EmbeddingNorm), .hiddenGain = gain(G::HiddenNorm),
            .output = floats(deepseek4::NEXTN_JOINT)};
        auto contract = StageBufferContract::build().addInput(deepseek4::NEXTN_EMBEDDING, "FP32").addInput(deepseek4::NEXTN_ROW_POSITIONS, "INT32")
            .addInput(residualRoot, "FP32").addOutput(deepseek4::NEXTN_JOINT, "FP32");
        if (leading) contract.addInput(deepseek4::DSPARK_RING, "INT32");
        const auto joined = host(".join", ComputeStageType::MTP_VERIFIER_PREPARATION, std::move(contract),
            [join] { runCPUDeepSeekV4NextNJoin(join); }, embedded);
        return project(".joint_projection", owner->global(G::JointProjection), store, deepseek4::NEXTN_JOINT, deepseek4::NEXTN_CONTEXT_TRUNK,
            rows * g.hc, joined);
    }

    ComputeGraph &graph;
    std::shared_ptr<const Drafter> owner;
    const BufferArena &arena;
    const std::string prefix;
    const DeviceId device;
    const DeepSeekV4DrafterManifest &m;
};

/** @brief Require every declared root with its exact admitted shape. */
void requireRoots(std::span<const GraphArenaStorageEntry> entries, const BufferArena &arena, DeviceId device)
{
    for (const auto &[id, spec] : entries)
    {
        const auto &t = root(arena, id, device);
        const auto type = spec.tensor_type == BufferTensorType::FP32 ? TensorType::FP32 : TensorType::INT32;
        require(t.shape() == spec.shape && t.native_type() == type, "arena root differs from its admitted declaration");
    }
}
} // namespace

const WeightBinding &borrowedTargetTable(const DeepSeekV4DrafterManifest &manifest, const FrozenModelWeightSet &target,
    DrafterGlobalWeight role, DeviceId device)
{
    const auto &source = manifest.global(role).tensor;
    const auto purpose = role == G::TargetEmbedding ? WeightRole::Embedding : WeightRole::LMHead;
    const auto *binding = target.optionalLayerForDevice(-1, source.name, device);
    require(binding && binding->tensor && binding->tensor_owner && binding->immutable && binding->identity.role == purpose &&
        binding->identity.model_id == target.strategy().model_id && binding->tensor->shape() == source.dimensions &&
        binding->tensor->native_type() == ggufToTensorType(source.type), "target table is missing or was replaced");
    return *binding;
}

std::vector<GraphArenaStorageEntry> makeNextNCPUContextWorkspace(const DeepSeekV4DrafterManifest &m, DeviceId device)
{
    require(device.is_cpu() && device.is_valid() && m.method() == DrafterMethod::LearnedNextN, "context needs a CPU NextN drafter");
    using T = BufferTensorType;
    using R = BufferRole;
    const auto &g = m.block();
    const std::size_t rows = m.window(), hidden = m.hidden(), streams = rows * g.hc, ring = m.contextLayout().ringBytes();
    require(ring % sizeof(std::int32_t) == 0, "packed ring is not word-aligned");
    return {entry(deepseek4::DSPARK_CONTEXT_CAPTURE, device, m.captureRows(), m.captureWidth(), T::FP32, R::INOUT),
        entry(deepseek4::DSPARK_RING, device, 1, ring / sizeof(std::int32_t), T::INT32, R::INOUT),
        entry(deepseek4::NEXTN_ROW_TOKENS, device, rows, 1, T::INT32, R::SCRATCH),
        entry(deepseek4::NEXTN_ROW_POSITIONS, device, rows, 1, T::INT32, R::SCRATCH),
        entry(deepseek4::NEXTN_EMBEDDING, device, rows, hidden, T::FP32, R::SCRATCH),
        entry(deepseek4::NEXTN_JOINT, device, streams, 2 * hidden, T::FP32, R::SCRATCH),
        entry(deepseek4::NEXTN_CONTEXT_TRUNK, device, streams, hidden, T::FP32, R::SCRATCH),
        entry(deepseek4::NEXTN_CONTEXT_MIX, device, rows, g.hc, T::FP32, R::SCRATCH),
        entry(deepseek4::NEXTN_CONTEXT_NORM, device, rows, hidden, T::FP32, R::SCRATCH),
        entry(deepseek4::DSPARK_CONTEXT_LATENT, device, rows, m.kvFormat().headDim, T::FP32, R::SCRATCH)};
}

std::vector<GraphArenaStorageEntry> makeNextNCPUProposalWorkspace(const DeepSeekV4DrafterManifest &m, DeviceId device,
    int proposals, int support)
{
    require(device.is_cpu() && m.method() == DrafterMethod::LearnedNextN && proposals > 0 && proposals <= m.proposalLimit() &&
        proposals < m.window() && support > 0 && support <= m.block().vocab && support <= sampling_math::kMaxTopK,
        "proposal capacity is outside the drafter's contract");
    using T = BufferTensorType;
    using R = BufferRole;
    const std::size_t rows = proposals, k = support, vocab = m.block().vocab;
    const auto words = static_cast<std::size_t>(m.kvFormat().entryBytes()) * rows;
    require(words % sizeof(std::int32_t) == 0, "packed record is not word-aligned");
    return {entry(deepseek4::NEXTN_PENDING_RAW, device, 1, words / sizeof(std::int32_t), T::INT32, R::SCRATCH),
        entry(deepseek4::DSPARK_HEAD_RAW, device, 1, m.hidden(), T::FP32, R::SCRATCH),
        entry(deepseek4::DSPARK_LOGITS, device, 1, vocab, T::FP32, R::SCRATCH),
        entry(deepseek4::DSPARK_TOPK_VALS, device, 1, 2 * k, T::FP32, R::SCRATCH),
        entry(deepseek4::DSPARK_TOPK_IDS, device, 1, k, T::INT32, R::SCRATCH),
        entry(deepseek4::DSPARK_CONFIDENCE, device, rows, 1, T::FP32, R::OUTPUT),
        entry(deepseek4::DSPARK_SUPPORT, device, rows, k, T::INT32, R::OUTPUT),
        entry(deepseek4::DSPARK_PROPOSALS, device, rows, 1, T::INT32, R::OUTPUT),
        entry(deepseek4::DSPARK_PROBABILITY, device, rows, k, T::FP32, R::OUTPUT)};
}

std::string appendNextNCPUCommittedContext(ComputeGraph &graph, const std::optional<std::string> &predecessor,
    const std::string &prefix, std::shared_ptr<const Drafter> owner, TensorBase &embedding, NextNCommittedRows committed,
    const BufferArena &arena)
{
    require(owner && owner->device().is_cpu() && !prefix.empty() && committed.rows > 0 && committed.tokens && committed.positions,
        "committed context needs its prepared owner and exact host rows");
    const auto &m = owner->manifest();
    const auto &g = m.block();
    const auto device = owner->device();
    requireRoots(makeNextNCPUContextWorkspace(m, device), arena, device);
    Builder b(graph, owner, arena, prefix);
    auto &store = owner->store();
    const int window = m.window(), rows = std::min(committed.rows, window), skipped = committed.rows - rows;
    // The capture holds the last min(rows, window + 1) residuals. If it starts at
    // the first committed row, the residual before that row is the carried one.
    const bool leads = skipped == 0;
    const int captured = std::min(committed.rows, m.captureRows());
    const auto width = static_cast<std::size_t>(m.captureWidth());
    auto *const ring = reinterpret_cast<std::uint8_t *>(b.ints(deepseek4::DSPARK_RING));
    auto *const carry = reinterpret_cast<float *>(ring + m.contextLayout().carryOffset());
    const auto *const tape = b.floats(deepseek4::DSPARK_CONTEXT_CAPTURE);
    auto *const tokens = b.ints(deepseek4::NEXTN_ROW_TOKENS);
    auto *const positions = b.ints(deepseek4::NEXTN_ROW_POSITIONS);
    const auto ingress = b.host(".rows", ComputeStageType::MTP_VERIFIER_PREPARATION,
        StageBufferContract::build().addOutput(deepseek4::NEXTN_ROW_TOKENS, "INT32").addOutput(deepseek4::NEXTN_ROW_POSITIONS, "INT32"),
        [=, vocab = g.vocab] {
            for (int row = 0; row < rows; ++row)
            {
                tokens[row] = committed.tokens[skipped + row];
                positions[row] = committed.positions[skipped + row] - 1;
                require(tokens[row] >= 0 && tokens[row] < vocab, "committed row is not a text token");
            }
        }, predecessor);
    const auto trunk = b.input(store, embedding, rows, leads ? carry : nullptr, tape, deepseek4::DSPARK_CONTEXT_CAPTURE, ingress);
    const auto weight = [&](S role) -> const WeightBinding & { return owner->stage(0, role); };
    const auto gain = [&](S role) { return ImmutableWeightBinding(*weight(role).tensor); };
    // A key needs only the pre-attention read, whose coefficients are the first
    // hc rows of the mixer; post and residual mixes feed no key.
    const auto mixed = b.primitive(".hc_mix", rows, Ops::GroupedProjection{1, g.hc, g.hcWidth,
        DeepSeekV4NativeWeightBinding(*weight(S::HCAttnFn).tensor), b.f(deepseek4::NEXTN_CONTEXT_TRUNK), b.f(deepseek4::NEXTN_CONTEXT_MIX)}, trunk);
    const auto normalized = b.primitive(".hc_read", rows, Ops::HCRead{.hc = g.hc, .hidden = m.hidden(), .head = true,
        .normEps = m.normEps(), .hcEps = g.hcEps, .outputEps = m.normEps(), .sinkhornIters = g.sinkhornIterations,
        .trunk = b.f(deepseek4::NEXTN_CONTEXT_TRUNK), .mixes = b.f(deepseek4::NEXTN_CONTEXT_MIX), .scale = gain(S::HCAttnScale),
        .base = gain(S::HCAttnBase), .gain = gain(S::AttentionNorm), .mixed = std::nullopt,
        .output = b.f(deepseek4::NEXTN_CONTEXT_NORM), .post = std::nullopt, .comb = std::nullopt}, mixed);
    const auto latent = b.project(".kv", weight(S::KV), store, deepseek4::NEXTN_CONTEXT_NORM, deepseek4::DSPARK_CONTEXT_LATENT, rows, normalized);
    const auto rotated = b.primitive(".kv_norm_rope", rows, Ops::HeadNormRope{1, m.kvFormat().headDim, true, m.normEps(),
        gain(S::KVNorm), m.rope(), false, ActivationQuant::None,
        IntInput{root(arena, deepseek4::NEXTN_ROW_POSITIONS, device), deepseek4::NEXTN_ROW_POSITIONS}, b.f(deepseek4::DSPARK_CONTEXT_LATENT)}, latent);
    const NextNStoreArgs keys{.rows = rows, .window = window, .format = m.kvFormat(), .positions = positions,
        .latent = b.floats(deepseek4::DSPARK_CONTEXT_LATENT), .ring = ring};
    return b.host(".store", ComputeStageType::MTP_VERIFIER_PREPARATION,
        StageBufferContract::build().addInput(deepseek4::DSPARK_CONTEXT_LATENT, "FP32").addInput(deepseek4::NEXTN_ROW_POSITIONS, "INT32")
            .addInput(deepseek4::DSPARK_CONTEXT_CAPTURE, "FP32").addPreallocatedInOut(deepseek4::DSPARK_RING, "INT32"),
        [=] {
            runCPUDeepSeekV4NextNStore(keys);
            std::copy_n(tape + static_cast<std::size_t>(captured - 1) * width, width, carry);
        }, rotated);
}

void appendNextNCPUPrefillSuffix(ComputeGraph &graph, std::shared_ptr<const Drafter> owner, const BufferArena &arena,
    TensorBase &embedding, const std::int32_t *tokens, const std::int32_t *positions, int rows)
{
    require(!graph.terminalNode().empty(), "prefill has no target terminal");
    graph.setTerminalNode(appendNextNCPUCommittedContext(graph, graph.terminalNode(), "dspark.prefill_context", std::move(owner),
        embedding, {tokens, positions, rows}, arena));
}

ComputeGraph buildNextNCPUStepGraph(std::shared_ptr<const Drafter> owner, const FrozenModelWeightSet &target,
    NextNStepControl control, DSparkDraftHeadPolicy policy, const BufferArena &arena)
{
    require(owner && owner->device().is_cpu() && control.frontier && control.anchor && control.step &&
        (policy.selection == DSparkDraftSelection::Greedy || control.seed), "step needs its prepared owner and host cells");
    const auto &m = owner->manifest();
    const auto &g = m.block();
    const auto device = owner->device();
    const int hidden = m.hidden(), vocab = g.vocab;
    const auto stride = static_cast<int>(arena.getCols(deepseek4::DSPARK_SUPPORT));
    const auto capacity = static_cast<int>(arena.getRows(deepseek4::DSPARK_PROPOSALS));
    requireRoots(makeNextNCPUContextWorkspace(m, device), arena, device);
    requireRoots(makeNextNCPUProposalWorkspace(m, device, capacity, stride), arena, device);
    require(policy.topK > 0 && policy.topK <= stride && (policy.selection == DSparkDraftSelection::Greedy ||
        (policy.topK == stride && std::isfinite(policy.temperature) && policy.temperature > 0.f && policy.topP > 0.f && policy.topP <= 1.f)),
        "proposal law differs from its admitted support");
    auto &targetStore = owner->targetStore();
    require(target.strategy().model_id == targetStore.modelId(), "target tables belong to another prepared store");
    const auto &embedding = borrowedTargetTable(m, target, G::TargetEmbedding, device);
    const auto &head = borrowedTargetTable(m, target, G::TargetOutput, device);

    ComputeGraph graph;
    Builder b(graph, owner, arena, "nextn.step");
    auto &store = owner->store();
    const auto width = static_cast<std::size_t>(g.hcWidth);
    auto *const tokens = b.ints(deepseek4::NEXTN_ROW_TOKENS);
    auto *const positions = b.ints(deepseek4::NEXTN_ROW_POSITIONS);
    auto *const query = b.ints(deepseek4::DSPARK_POSITIONS);
    auto *const proposals = b.ints(deepseek4::DSPARK_PROPOSALS);
    auto *const trunk = b.floats(deepseek4::DSPARK_TRUNK);
    const auto *const carry = reinterpret_cast<const float *>(
        reinterpret_cast<const std::uint8_t *>(b.ints(deepseek4::DSPARK_RING)) + m.contextLayout().carryOffset());
    // Step zero continues the carried target residual, later steps the layer's
    // own output. Both enter through the same root, so the graph is reusable.
    const auto ingress = b.host(".ingress", ComputeStageType::MTP_VERIFIER_PREPARATION,
        StageBufferContract::build().addInput(deepseek4::DSPARK_RING, "INT32").addPreallocatedInOut(deepseek4::DSPARK_PROPOSALS, "INT32")
            .addPreallocatedInOut(deepseek4::DSPARK_TRUNK, "FP32").addOutput(deepseek4::NEXTN_ROW_TOKENS, "INT32")
            .addOutput(deepseek4::NEXTN_ROW_POSITIONS, "INT32").addOutput(deepseek4::DSPARK_POSITIONS, "INT32"),
        [=, limit = m.contextLimit()] {
            const int step = *control.step, position = *control.frontier - 1 + step;
            require(step >= 0 && step < capacity && *control.frontier > 0 && position < limit, "step is outside its transaction");
            tokens[0] = step ? proposals[step - 1] : *control.anchor;
            require(tokens[0] >= 0 && tokens[0] < vocab, "step has no realized predecessor");
            positions[0] = query[0] = position;
            if (step == 0) std::copy_n(carry, width, trunk);
        }, std::nullopt);
    const auto projected = b.input(store, *embedding.tensor, 1, nullptr, trunk, deepseek4::DSPARK_TRUNK, ingress);
    const auto *const input = b.floats(deepseek4::NEXTN_CONTEXT_TRUNK);
    const auto started = b.host(".trunk", ComputeStageType::MTP_VERIFIER_PREPARATION,
        StageBufferContract::build().addInput(deepseek4::NEXTN_CONTEXT_TRUNK, "FP32").addPreallocatedInOut(deepseek4::DSPARK_TRUNK, "FP32"),
        [=] { std::copy_n(input, width, trunk); }, projected);
    const auto last = DSparkCPUDraftFFNGraph::appendBlocks(graph, started, owner, arena, control.step);
    const auto gain = [&](G role) { return ImmutableWeightBinding(*owner->global(role).tensor); };
    const auto mix = b.primitive(".head_mix", 1, Ops::GroupedProjection{1, g.hc, g.hcWidth,
        DeepSeekV4NativeWeightBinding(*owner->global(G::HCHeadFn).tensor), b.f(deepseek4::DSPARK_TRUNK), b.f(deepseek4::DSPARK_HC_MIX)}, last);
    const auto normalized = b.primitive(".head_norm", 1, Ops::HCRead{.hc = g.hc, .hidden = hidden, .head = true,
        .normEps = m.normEps(), .hcEps = g.hcEps, .outputEps = m.normEps(), .sinkhornIters = g.sinkhornIterations,
        .trunk = b.f(deepseek4::DSPARK_TRUNK), .mixes = b.f(deepseek4::DSPARK_HC_MIX), .scale = gain(G::HCHeadScale), .base = gain(G::HCHeadBase),
        .gain = gain(G::OutputNorm), .mixed = b.f(deepseek4::DSPARK_HEAD_RAW), .output = b.f(deepseek4::DSPARK_NORMALIZED),
        .post = std::nullopt, .comb = std::nullopt}, mix);
    const auto scored = b.project(".target_lm", head, targetStore, deepseek4::DSPARK_NORMALIZED, deepseek4::DSPARK_LOGITS, 1, normalized);
    const auto *const logits = b.floats(deepseek4::DSPARK_LOGITS);
    auto *const values = b.floats(deepseek4::DSPARK_TOPK_VALS);
    auto *const topIds = b.ints(deepseek4::DSPARK_TOPK_IDS);
    auto *const support = b.ints(deepseek4::DSPARK_SUPPORT);
    auto *const mass = b.floats(deepseek4::DSPARK_PROBABILITY);
    auto *const confidence = b.floats(deepseek4::DSPARK_CONFIDENCE);
    graph.setTerminalNode(b.host(".publish", ComputeStageType::MTP_DRAFT_TOKEN_PUBLICATION,
        StageBufferContract::build().addInput(deepseek4::DSPARK_LOGITS, "FP32").addOutput(deepseek4::DSPARK_TOPK_VALS, "FP32")
            .addOutput(deepseek4::DSPARK_TOPK_IDS, "INT32").addPreallocatedInOut(deepseek4::DSPARK_CONFIDENCE, "FP32")
            .addPreallocatedInOut(deepseek4::DSPARK_SUPPORT, "INT32").addPreallocatedInOut(deepseek4::DSPARK_PROPOSALS, "INT32")
            .addPreallocatedInOut(deepseek4::DSPARK_PROBABILITY, "FP32"),
        [=] {
            const int step = *control.step;
            auto *const ids = support + static_cast<std::size_t>(step) * stride;
            auto *const probs = mass + static_cast<std::size_t>(step) * stride;
            const int count = cpu_sampling::select_topk(logits, vocab, policy.topK, values, topIds);
            require(count > 0 && std::isfinite(values[0]), "proposal produced no finite support");
            // This layer has no confidence head. Its own top probability estimates
            // acceptance; it is known before this proposal is drawn, so using it to
            // select the verified depth cannot bias the emitted distribution.
            double others = 0.0;
            for (int t = 0; t < vocab; ++t)
                if (t != topIds[0]) others += std::exp(static_cast<double>(logits[t]) - values[0]);
            confidence[step] = static_cast<float>(-std::log(std::max(others, 1e-12)));
            if (policy.selection == DSparkDraftSelection::Greedy)
            {
                *ids = topIds[0]; *probs = 1.f; proposals[step] = topIds[0];
                return;
            }
            std::fill_n(ids, stride, -1);
            std::fill_n(probs, stride, 0.f);
            require(sampling_math::build_topk_topp_distribution_from_sorted(values, topIds, count, policy.topP, policy.temperature,
                ids, probs, values + stride) > 0, "proposal distribution is empty");
            const auto draw = sampling_math::mtp_spec_threshold_from_seed(*control.seed ^ kDSparkMarkovRNGDomain,
                *control.frontier + step, 0);
            proposals[step] = sampleDSparkProbabilityRow(DSparkProbabilityRow::compact(ids, probs, stride, vocab), draw);
            require(proposals[step] >= 0, "proposal draw left its support");
        }, scored));
    return graph;
}
} // namespace llaminar2::deepseek4

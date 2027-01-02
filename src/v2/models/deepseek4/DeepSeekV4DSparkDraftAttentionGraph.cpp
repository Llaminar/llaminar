/**
 * @file DeepSeekV4DSparkDraftAttentionGraph.cpp
 * @brief Compose CPU native draft projections, noncausal attention, and the residual write.
 *
 * The stage ordinal selects a read-only segment of the existing packed ring.
 * Its terminal orders scratch reuse; no committed frontier is published.
 */
#include "DeepSeekV4DSparkDraftAttentionGraph.h"
#include "DeepSeekV4BufferId.h"

#include "DeepSeekV4DSparkCPUExactProjectionStage.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4PrimitiveStage.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "kernels/deepseek4/DeepSeekV4DSparkKernels.h"
#include "kernels/deepseek4/DeepSeekV4NextNKernels.h"
#include "memory/BufferArena.h"
#include "tensors/Tensors.h"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace llaminar2::deepseek4
{
namespace
{
using B = BufferId;
using S = DrafterStageWeight;
using Ops = DeepSeekV4PrimitiveStage;

/** @brief Report a broken draft graph binding before lowering any other operation. */
void require(bool valid, const char *why)
{
    if (!valid) throw std::invalid_argument(std::string("DeepSeek-V4 DSpark CPU attention: ") + why);
}

/** @brief Bind only original CPU arena roots, not caller-selected aliases. */
TensorBase &root(const BufferArena &arena, BufferId id, DeviceId device)
{
    auto *t = dynamic_cast<TensorBase *>(arena.getTensor(id));
    require(t && t->home_device() == device && t->raw_data() && !t->is_view() &&
            t->transferStorageOwner() == t, "missing admitted CPU arena root");
    return *t;
}

/** @brief Join the prepared query/KV producers and retain the original prepared source owner. */
class DraftBlockAttentionStage final : public IComputeStage
{
public:
    /** @brief Bind fixed work over one layer's read-only committed ring segment. */
    DraftBlockAttentionStage(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
        std::size_t layer, const BufferArena &arena, const std::int32_t *step, int queryRows = 0)
        : IComputeStage(owner->device()), owner_(std::move(owner)),
          q_(root(arena, deepseek4::DSPARK_QUERY, device())), kv_(root(arena, deepseek4::DSPARK_KV, device())),
          positions_(root(arena, deepseek4::DSPARK_POSITIONS, device())), ring_(root(arena, deepseek4::DSPARK_RING, device())),
          out_(root(arena, deepseek4::DSPARK_ATTN, device())), decoded_(root(arena, deepseek4::DSPARK_CPU_DECODED_CONTEXT, device())),
          sinks_(*owner_->stage(layer, S::AttentionSinks).tensor), ringOffset_(layer * owner_->manifest().contextLayout().stageBytes()),
          scale_(1.f / std::sqrt(static_cast<float>(owner_->manifest().kvFormat().headDim))), step_(step),
          pending_(step ? &root(arena, deepseek4::NEXTN_PENDING_RAW, device()) : nullptr),
          queryRows_(queryRows > 0 ? queryRows : owner_->manifest().blockSize())
    {
        require((owner_->manifest().method() == DrafterMethod::LearnedNextN) == (step_ != nullptr),
                "only a NextN draft row is ordered by a proposal step");
        require(queryRows_ > 0 && queryRows_ <= owner_->manifest().blockSize(),
                "draft attention query rows must lie within the admitted block");
        require(sinks_.native_type() == TensorType::FP32 && sinks_.raw_data() &&
                sinks_.size_bytes() == sizeof(float) * owner_->manifest().block().heads,
                "sink weight must be the exact manifested FP32 row");
    }

    /** @brief Evaluate the exact original fixed block, without changing ring or positions. */
    bool execute(IDeviceContext *ctx) override
    {
        if (!ensureContext(ctx, "DraftBlockAttentionStage")) return false;
        const auto &m = owner_->manifest();
        const auto format = m.kvFormat();
        if (step_)
        {
            require((*step_ + 1) * static_cast<std::size_t>(format.entryBytes()) <= pending_->size_bytes(), "proposal step exceeds its bank");
            runCPUDeepSeekV4NextNAttention({.heads = m.block().heads, .window = m.window(), .format = format, .scale = scale_,
                .rope = m.rope(), .position = *static_cast<const std::int32_t *>(positions_.raw_data()), .step = *step_,
                .query = static_cast<const float *>(q_.raw_data()), .key = static_cast<const float *>(kv_.raw_data()),
                .ring = static_cast<const std::uint8_t *>(ring_.raw_data()) + ringOffset_,
                .pending = static_cast<std::uint8_t *>(pending_->raw_mutable_data()),
                .sinks = static_cast<const float *>(sinks_.raw_data()), .output = static_cast<float *>(out_.raw_mutable_data()),
                .arithmetic = deepseek4::DeepSeekV4AttentionArithmetic::TileBF16WithFP32Totals},
                {static_cast<float *>(decoded_.raw_mutable_data()), decoded_.size_bytes() / sizeof(float)});
            return true;
        }
        runCPUDeepSeekV4DSparkBlockAttention({.blockRows = m.blockSize(), .heads = m.block().heads,
            .format = format, .window = m.window(), .scale = scale_,
            .rope = m.rope(), .positions = static_cast<const std::int32_t *>(positions_.raw_data()),
            .query = static_cast<const float *>(q_.raw_data()), .blockKV = static_cast<const float *>(kv_.raw_data()),
            .ring = static_cast<const std::uint8_t *>(ring_.raw_data()) + ringOffset_,
            .sinks = static_cast<const float *>(sinks_.raw_data()), .output = static_cast<float *>(out_.raw_mutable_data()),
            .queryRows = queryRows_,
            .arithmetic = deepseek4::DeepSeekV4AttentionArithmetic::TileBF16WithFP32Totals},
            {static_cast<float *>(decoded_.raw_mutable_data()), decoded_.size_bytes() / sizeof(float)});
        return true;
    }

    /** @return Noncausal block attention runs inside the retained OpenMP team on CPU. */
    CPURetainedTeamMode cpuRetainedTeamMode() const noexcept override
    { return device().is_cpu() ? CPURetainedTeamMode::CollectiveTeam : CPURetainedTeamMode::None; }
    /** @return Base attention category; this stage has a distinct draft-only name and contract. */
    ComputeStageType type() const override { return ComputeStageType::MODEL_ATTENTION; }
    /** @return Specific DeepSeek-V4 sparse attention stage label. */
    const char *stageTypeName() const override { return "DEEPSEEK_V4_SPARSE_ATTENTION"; }
    /** @return Fixed noncausal draft attention stage. */
    std::string name() const override { return "dspark_block_attention"; }
    /** @return Only the prepared CPU participant may execute this stage. */
    bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::CPU; }
    /** @return Original read-only ring and ingress roots with separate output and decode scratch. */
    StageBufferContract bufferContract() const override
    {
        StageBufferContract result;
        result.addInput(deepseek4::DSPARK_QUERY, "FP32").addInput(deepseek4::DSPARK_KV, "FP32")
            .addInput(deepseek4::DSPARK_POSITIONS, "INT32").addInput(deepseek4::DSPARK_RING, "INT32");
        result.addWeight(&sinks_);
        result.addOutput(deepseek4::DSPARK_ATTN, "FP32").addOutput(deepseek4::DSPARK_CPU_DECODED_CONTEXT, "FP32");
        if (pending_) result.addPreallocatedInOut(deepseek4::NEXTN_PENDING_RAW, "INT32");
        return result;
    }

protected:
    /** @return The fixed work declaration without observing live CPU state. */
    StageDumpInfo buildDumpInfoImpl() const override
    {
        StageDumpInfo result;
        result.addScalarInt("block_rows", owner_->manifest().blockSize());
        result.addScalarInt("query_rows", queryRows_);
        result.addScalarInt("window", owner_->manifest().window());
        return result;
    }

private:
    std::shared_ptr<const DeepSeekV4PreparedDrafter> owner_; ///< Pins all weight handles for the local graph.
    TensorBase &q_, &kv_, &positions_, &ring_, &out_, &decoded_;
    TensorBase &sinks_;
    std::size_t ringOffset_; ///< Byte offset into the same committed root, never a second ring.
    float scale_; ///< Original head-width normalization.
    const std::int32_t *step_; ///< NextN proposal index, absent for a DSpark block.
    TensorBase *pending_; ///< NextN proposal records.
    int queryRows_; ///< Live query rows (<= blockSize; Track 113 terminal-layer exact trimming).
};
} // namespace

std::array<GraphArenaStorageEntry, 13> makeDSparkCPUDraftAttentionWorkspace(
    const DeepSeekV4DrafterManifest &m, DeviceId device)
{
    require(device.is_cpu() && device.is_valid(), "workspace requires its original CPU participant");
    const auto &g = m.block();
    const auto rows = static_cast<std::size_t>(m.blockSize());
    const auto d = static_cast<std::size_t>(m.kvFormat().headDim);
    const auto make = [&](BufferId id, std::size_t n, std::size_t width, BufferTensorType type, BufferRole role) -> GraphArenaStorageEntry {
        return {id, {.name = deepseek4::bufferIdName(id), .role = role, .shape = {n, width}, .tensor_type = type, .device = device}};
    };
    const auto scratch = [&](BufferId id, std::size_t width) {
        return make(id, rows, width, BufferTensorType::FP32, BufferRole::SCRATCH);
    };
    return {make(deepseek4::DSPARK_TRUNK, rows, g.hcWidth, BufferTensorType::FP32, BufferRole::INOUT),
        make(deepseek4::DSPARK_POSITIONS, rows, 1, BufferTensorType::INT32, BufferRole::INOUT),
        scratch(deepseek4::DSPARK_HC_MIX, g.hcMix), scratch(deepseek4::DSPARK_HC_POST, g.hc), scratch(deepseek4::DSPARK_HC_COMB, g.hc * g.hc),
        scratch(deepseek4::DSPARK_NORMALIZED, m.hidden()), scratch(deepseek4::DSPARK_QUERY_RANK, g.queryRank),
        scratch(deepseek4::DSPARK_QUERY, g.queryWidth), scratch(deepseek4::DSPARK_KV, d), scratch(deepseek4::DSPARK_ATTN, g.queryWidth),
        scratch(deepseek4::DSPARK_OUT_RANK, g.outputWidth), scratch(deepseek4::DSPARK_OUT, m.hidden()),
        make(deepseek4::DSPARK_CPU_DECODED_CONTEXT, m.window(), d, BufferTensorType::FP32, BufferRole::SCRATCH)};
}

std::string DSparkCPUDraftAttentionGraph::append(ComputeGraph &graph, const std::string &predecessor,
    const std::string &prefix, std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
    std::size_t layer, const BufferArena &arena, const std::int32_t *step, int terminalQueryRows)
{
    require(owner && owner->device().is_cpu() && arena.isAllocated() && !prefix.empty() && graph.getNode(predecessor),
            "missing prepared sidecar, materialized arena or original predecessor");
    const auto &m = owner->manifest();
    require(layer < m.stages(), "draft layer is outside its manifest");
    const auto device = owner->device();
    auto &store = *owner->manager_->preparedWeightStore();
    const auto &g = m.block();
    const int rows = m.blockSize(), hidden = m.hidden(), hd = m.kvFormat().headDim;
    const int liveQueryRows = (terminalQueryRows > 0 && !step) ? terminalQueryRows : rows;
    require(liveQueryRows > 0 && liveQueryRows <= rows, "terminal query rows must lie in [1, blockSize]");
    const auto inventory = makeDSparkCPUDraftAttentionWorkspace(m, device);
    const auto &ring = root(arena, deepseek4::DSPARK_RING, device);
    require(ring.native_type() == TensorType::INT32 && ring.size_bytes() == m.contextLayout().ringBytes(),
            "draft attention must consume its original complete committed ring");
    for (const auto &[id, spec] : inventory)
    {
        const auto &t = root(arena, id, device);
        const auto type = spec.tensor_type == BufferTensorType::FP32 ? TensorType::FP32 : TensorType::INT32;
        require(t.shape() == spec.shape && t.native_type() == type && t.size_bytes() == spec.sizeBytes(),
                "draft attention arena does not match the admitted workspace");
    }
    const auto f = [&](BufferId id) { return FloatBinding(root(arena, id, device), id); };
    const IntInput positions{root(arena, deepseek4::DSPARK_POSITIONS, device), deepseek4::DSPARK_POSITIONS};
    const auto trunk = f(deepseek4::DSPARK_TRUNK), post = f(deepseek4::DSPARK_HC_POST), comb = f(deepseek4::DSPARK_HC_COMB);
    const auto mixes = f(deepseek4::DSPARK_HC_MIX), normalized = f(deepseek4::DSPARK_NORMALIZED), queryRank = f(deepseek4::DSPARK_QUERY_RANK);
    const auto queries = f(deepseek4::DSPARK_QUERY), kv = f(deepseek4::DSPARK_KV), attended = f(deepseek4::DSPARK_ATTN);
    const auto outputRank = f(deepseek4::DSPARK_OUT_RANK), output = f(deepseek4::DSPARK_OUT);
    const auto add = [&](const char *name, std::unique_ptr<IComputeStage> stage, std::initializer_list<std::string> deps) {
        const auto node = prefix + name;
        graph.addNode(node, std::move(stage), device);
        for (const auto &dep : deps) graph.addDependency(node, dep);
        return node;
    };
    const auto primitiveRows = [&](const char *name, int opRows, Ops::Operation op, std::initializer_list<std::string> deps) {
        return add(name, std::make_unique<Ops>(Ops::Params{
            .device_id = device, .rows = {opRows, std::nullopt}, .operation = std::move(op)}), deps);
    };
    const auto projectionRows = [&](const char *name, int opRows, S role, FloatBinding x, FloatBinding y,
                                    int k, int n, const std::string &dep) {
        const auto &w = owner->stage(layer, role);
        require(w.prepared && w.prepared->device == device && w.prepared->binding_id == w.binding_id && store.gemmKernel(*w.prepared) &&
                w.tensor->shape() == std::vector<std::size_t>{static_cast<std::size_t>(n), static_cast<std::size_t>(k)},
                "draft projection is not prepared on this participant");
        return add(name, std::make_unique<DSparkCPUExactProjectionStage>(GEMMStage::Params{
            .device_id = device, .A = x.tensor, .B = w.tensor, .C = y.tensor, .m = opRows, .n = n, .k = k,
            .a_buffer_id = x.buffer, .c_buffer_id = y.buffer, .prepared_ref = w.prepared, .prepared_store = &store}, owner), {dep});
    };
    const auto gain = [&](S role) { return ImmutableWeightBinding(*owner->stage(layer, role).tensor); };
    const auto native = [&](S role) { return DeepSeekV4NativeWeightBinding(*owner->stage(layer, role).tensor); };
    // Track 113 tight_rows: pre-attention HC and KV stay at all blockRows so every live query sees all B temporary keys.
    const auto mix = primitiveRows(".hc_mix", rows, Ops::GroupedProjection{1, g.hcMix, g.hcWidth, native(S::HCAttnFn), trunk, mixes}, {predecessor});
    const auto norm = primitiveRows(".hc_read", rows, Ops::HCRead{.hc = g.hc, .hidden = hidden, .head = false,
        .normEps = m.normEps(), .hcEps = g.hcEps, .outputEps = m.normEps(), .sinkhornIters = g.sinkhornIterations,
        .trunk = trunk, .mixes = mixes, .scale = gain(S::HCAttnScale), .base = gain(S::HCAttnBase), .gain = gain(S::AttentionNorm),
        .mixed = std::nullopt, .output = normalized, .post = post, .comb = comb}, {mix});
    const auto qa = projectionRows(".q_a", liveQueryRows, S::QueryA, normalized, queryRank, hidden, g.queryRank, norm);
    const auto qr = primitiveRows(".q_a_norm", liveQueryRows, Ops::HeadNormRope{1, g.queryRank, true, m.normEps(), gain(S::QueryANorm), {.ropeDim = 0},
        false, ActivationQuant::None, std::nullopt, queryRank}, {qa});
    const auto qb = projectionRows(".q_b", liveQueryRows, S::QueryB, queryRank, queries, g.queryRank, g.queryWidth, qr);
    const auto q = primitiveRows(".q_norm_rope", liveQueryRows, Ops::HeadNormRope{g.heads, hd, true, m.normEps(), std::nullopt, m.rope(),
        false, ActivationQuant::None, positions, queries}, {qb});
    const auto kvProjected = projectionRows(".kv", rows, S::KV, normalized, kv, hidden, hd, norm);
    const auto kvRope = primitiveRows(".kv_norm_rope", rows, Ops::HeadNormRope{1, hd, true, m.normEps(), gain(S::KVNorm), m.rope(),
        false, ActivationQuant::FP8NopeBF16Rope, positions, kv}, {kvProjected});
    const auto attention = add(".block_attention", std::make_unique<DraftBlockAttentionStage>(owner, layer, arena, step, liveQueryRows), {q, kvRope});
    const auto oa = primitiveRows(".wo_a", liveQueryRows, Ops::GroupedProjection{g.outputGroups, g.outputRank, g.queryWidth / g.outputGroups,
        native(S::AttentionOutputA), attended, outputRank}, {attention});
    const auto ob = projectionRows(".wo_b", liveQueryRows, S::AttentionOutputB, outputRank, output, g.outputWidth, hidden, oa);
    return primitiveRows(".hc_write", liveQueryRows, Ops::HCWrite{g.hc, hidden, output, post, comb, trunk, trunk}, {ob});
}
} // namespace llaminar2::deepseek4

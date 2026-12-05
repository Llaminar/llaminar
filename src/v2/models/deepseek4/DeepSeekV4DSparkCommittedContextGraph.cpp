/**
 * @file DeepSeekV4DSparkCommittedContextGraph.cpp
 * @brief Publish accepted target captures through prepared draft projections to packed committed state.
 *
 * Temporary context projections retire after the final stage. The canonical
 * frontier advance is deliberately outside this graph fragment; the parent
 * must join all original target banks and this draft publication first.
 */
#include "DeepSeekV4DSparkCommittedContextGraph.h"

#include "DeepSeekV4DSparkContextLayout.h"
#include "DeepSeekV4DSparkWeightPlan.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4PrimitiveStage.h"
#include "loaders/PreparedWeightStore.h"
#include "tensors/Tensors.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace llaminar2::deepseek4
{
namespace
{
/** @brief Report an invalid publication contract before building an executable. */
void require(bool valid, const char *why)
{
    if (!valid) throw std::invalid_argument(std::string("DeepSeek-V4 DSpark committed context graph: ") + why);
}

/**
 * @brief An existing native GEMM bound to the exact suffix, not its surrounding prompt.
 *
 * Ordinary workspace families may widen the primary graph to the admitted
 * prompt envelope. That geometry cannot enlarge these already packed operands:
 * their prefixes, native scratch and ring writes are bounded by the manifest's
 * surviving W rows. Keep query and execution on the same immutable shape.
 */
class DSparkExactContextProjection final : public GEMMStage
{
public:
    /** @brief Bind original prepared arithmetic at this exact packed invocation shape. */
    DSparkExactContextProjection(Params params, std::shared_ptr<const DeepSeekV4DSparkPreparedSidecar> owner)
        : GEMMStage(params), owner_(std::move(owner)), m_(params.m), n_(params.n), k_(params.k) {}

    /** @return Native scratch of the actual packed rows, independent of global family hints. */
    WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override
    {
        return GEMMStage::getWorkspaceRequirements(m_, n_, k_);
    }

private:
    std::shared_ptr<const DeepSeekV4DSparkPreparedSidecar> owner_; ///< Pins all prepared weights used by this leaf.
    int m_, n_, k_;
};

} // namespace

std::array<GraphArenaStorageEntry, 3> makeDSparkCommittedContextWorkspace(
    const DeepSeekV4DSparkManifest &m, DeviceId device)
{
    require(device.is_valid() && device.is_cpu(), "context workspace requires its original CPU participant");
    const auto root = [&](BufferId id, int width, BufferRole role) -> GraphArenaStorageEntry {
        require(std::size_t(m.window()) <= std::numeric_limits<std::size_t>::max() / sizeof(float) / std::size_t(width),
                "context workspace extent overflows allocator geometry");
        return {id, {.name = bufferIdName(id), .role = role, .shape = {std::size_t(m.window()), std::size_t(width)},
                     .tensor_type = BufferTensorType::FP32, .device = device}};
    };
    return {root(BufferId::DSPARK_CONTEXT_CAPTURE, m.captureWidth(), BufferRole::INOUT),
            root(BufferId::DSPARK_CONTEXT_PROJECTED, m.hidden(), BufferRole::SCRATCH),
            root(BufferId::DSPARK_CONTEXT_LATENT, m.kvFormat().headDim, BufferRole::SCRATCH)};
}

std::string DSparkCPUCommittedContextGraph::append(ComputeGraph &graph, const std::optional<std::string> &predecessor,
    const std::string &prefix, std::shared_ptr<const DeepSeekV4DSparkPreparedSidecar> owner,
    int liveRows, const DSparkContextAppendArena &a)
{
    require(static_cast<bool>(owner), "missing original prepared sidecar owner");
    const auto &m = owner->manifest();
    const auto device = owner->device();
    auto &store = *owner->manager_->preparedWeightStore();
    require(device.is_cpu() && liveRows > 0 && liveRows <= m.window() &&
            !prefix.empty() && (!predecessor || graph.getNode(*predecessor)),
            "missing designated committed input edge or exact live extent");
    const auto &format = m.kvFormat();
    const int hidden = m.hidden(), hd = format.headDim;
    const DeepSeekV4DSparkContextLayout layout(m.contextLimit(), m.window(), m.stages(), format.entryBytes());
    const auto resident = [&](const TensorBase *t) {
        return t && !t->is_view() && t->transferStorageOwner() == t && t->raw_data() && t->home_device() == device;
    };
    const auto checkIntView = [&](Qwen4ExpIntBinding b, std::size_t bytes, std::size_t alignment) {
        return resident(b.tensor) && b.buffer < BufferId::_COUNT && b.tensor->native_type() == TensorType::INT32 &&
            b.byteOffset % alignment == 0 && b.byteOffset <= b.tensor->size_bytes() &&
            bytes <= b.tensor->size_bytes() - b.byteOffset;
    };
    require(checkIntView(a.committedRing, layout.ringBytes(), 8), "committed ring does not own every manifested stage slot");
    const std::array<std::pair<BufferId, const TensorBase *>, 4> roles{{{a.capture.buffer, a.capture.tensor},
        {a.projected.buffer, a.projected.tensor}, {a.latent.buffer, a.latent.tensor}, {a.committedRing.buffer, a.committedRing.tensor}}};
    for (std::size_t i = 0; i < roles.size(); ++i)
        for (std::size_t j = 0; j < i; ++j)
            require(roles[i].first != roles[j].first && roles[i].second != roles[j].second,
                    "context capture, scratch, position and ring roots may not alias");
    const auto checkMatrix = [&](Qwen4ExpFloatBinding b, int width) {
        require(resident(b.tensor) && b.buffer < BufferId::_COUNT && b.tensor->native_type() == TensorType::FP32 && b.byteOffset == 0 &&
                b.tensor->shape().size() == 2 && b.tensor->shape()[0] >= static_cast<std::size_t>(liveRows) &&
                b.tensor->shape()[1] == static_cast<std::size_t>(width), "pipeline GEMM must read complete root rows");
    };
    checkMatrix(a.capture, m.captureWidth()); checkMatrix(a.projected, hidden); checkMatrix(a.latent, hd);
    const auto positionBytes = std::size_t(liveRows) * sizeof(std::int32_t);
    if (const auto *bound = std::get_if<Qwen4ExpIntBinding>(&a.positions.value))
    {
        require(checkIntView(*bound, positionBytes, alignof(std::int32_t)), "committed append lacks its original position view");
        for (const auto &[id, tensor] : roles)
            require(bound->buffer != id && bound->tensor != tensor, "position view aliases a committed context root");
    }
    else
    {
        const auto &native = std::get<Qwen4ExpNativeIntInput>(a.positions.value);
        const auto positions = reinterpret_cast<std::uintptr_t>(native.data);
        require(device.is_cpu() && native.owner == device && native.data &&
                positions % alignof(std::int32_t) == 0 && native.capacity == static_cast<std::size_t>(liveRows),
            "native context positions must be the exact original CPU forward span");
        for (const auto &[id, tensor] : roles)
        {
            (void)id;
            const auto storage = reinterpret_cast<std::uintptr_t>(tensor->raw_data());
            require(positions < storage ? storage - positions >= positionBytes : positions - storage >= tensor->size_bytes(),
                "native CPU positions overlap a committed context root");
        }
    }
    using Ops = DeepSeekV4PrimitiveStage;
    using G = DSparkGlobalWeight;
    using S = DSparkStageWeight;
    const auto add = [&](std::string name, std::unique_ptr<IComputeStage> stage, const std::optional<std::string> &dependency) {
        graph.addNode(name, std::move(stage), device);
        if (dependency) graph.addDependency(name, *dependency);
        return name;
    };
    const auto projection = [&](std::string name, const WeightBinding &w, const GGUFTensorInfo &source,
                                Qwen4ExpFloatBinding x, Qwen4ExpFloatBinding y, const std::optional<std::string> &edge) {
        require(w.tensor && w.tensor->shape() == source.dimensions && w.tensor->native_type() == ggufToTensorType(source.type) &&
                w.prepared && w.prepared->device == device && w.prepared->binding_id == w.binding_id && store.gemmKernel(*w.prepared),
                "exact native sidecar projection was not prepared");
        return add(std::move(name), std::make_unique<DSparkExactContextProjection>(GEMMStage::Params{
            .device_id = device, .A = x.tensor, .B = w.tensor, .C = y.tensor, .m = liveRows,
            .n = static_cast<int>(source.dimensions[0]), .k = static_cast<int>(source.dimensions[1]),
            .a_buffer_id = x.buffer, .c_buffer_id = y.buffer, .prepared_ref = w.prepared, .prepared_store = &store}, owner), edge);
    };
    const auto primitive = [&](std::string name, Ops::Operation op, const std::string &edge) {
        return add(std::move(name), std::make_unique<Ops>(Ops::Params{
            .device_id = device, .rows = {liveRows, std::nullopt}, .operation = std::move(op)}), edge);
    };
    const auto root = [&](G r) -> const WeightBinding & { return owner->global(r); };
    const auto projected = projection(prefix + ".context_fc", root(G::MainProjection), m.global(G::MainProjection).tensor,
                                      a.capture, a.projected, predecessor);
    auto ready = primitive(prefix + ".context_norm", Ops::HeadNormRope{1, hidden, true, m.normEps(),
        Qwen4ExpImmutableWeightBinding(*root(G::MainNorm).tensor), {.ropeDim = 0}, false, ActivationQuant::None,
        std::nullopt, a.projected}, projected);
    const auto &position = a.positions;
    for (std::size_t l = 0; l < m.stages(); ++l)
    {
        const auto layer = prefix + ".context" + std::to_string(l);
        const auto &kv = m.stage(l, S::KV);
        const auto &norm = owner->stage(l, S::KVNorm);
        const auto lat = projection(layer + ".kv", owner->stage(l, S::KV),
                                    kv.tensor, a.projected, a.latent, ready);
        const auto rotated = primitive(layer + ".rotate", Ops::HeadNormRope{1, hd, true, m.normEps(),
            Qwen4ExpImmutableWeightBinding(*norm.tensor), m.rope(), false, ActivationQuant::None, position, a.latent}, lat);
        auto ring = a.committedRing;
        ring.byteOffset += l * layout.stageBytes();
        // rawStore performs the one QAT/pack. Separate stage writes are joined
        // before sequential reuse of latent scratch and before frontier advance.
        ready = primitive(layer + ".store", Ops::RawStore{format, m.window(), position, a.latent, ring}, rotated);
    }
    return ready;
}

void appendDSparkCPUCommittedPrefillSuffix(ComputeGraph &graph,
    std::shared_ptr<const DeepSeekV4DSparkPreparedSidecar> owner, int livePromptRows, DSparkContextAppendArena arena)
{
    require(static_cast<bool>(owner), "missing original prepared sidecar owner");
    const auto &manifest = owner->manifest();
    const auto device = owner->device();
    const auto *full = std::get_if<Qwen4ExpNativeIntInput>(&arena.positions.value);
    require(device.is_cpu() && full && full->owner == device && full->data && livePromptRows > 0 &&
        livePromptRows <= manifest.contextLimit() && full->capacity == static_cast<std::size_t>(livePromptRows) &&
        !graph.terminalNode().empty(), "CPU prefill needs the original exact forward graph and position span");
    const auto count = std::min(livePromptRows, manifest.window());
    // The target HC taps publish the same surviving suffix contiguously, so
    // only the borrowed position input starts at an offset. Scratch and ring
    // remain the original roots and are joined by the returned terminal.
    arena.positions = Qwen4ExpNativeIntInput{device, full->data + (livePromptRows - count), static_cast<std::size_t>(count)};
    graph.setTerminalNode(DSparkCPUCommittedContextGraph::append(graph, graph.terminalNode(), "dspark.prefill_context",
        std::move(owner), count, arena));
}

} // namespace llaminar2::deepseek4

/**
 * @file DeepSeekV4DSparkCPUWorkspace.cpp
 * @brief Quote actual prepared projection and CPU routed storage from an active DSpark manifest.
 *
 * Slot sizes come from the same native contracts used by the bound stages.
 * Routed/ordinary numerical laws and actual K/N orientation remain explicit;
 * neither a tensor's byte size nor the target format is a proxy for its owner.
 */
#include "DeepSeekV4DSparkCPUWorkspace.h"

#include "DeepSeekV4DrafterManifest.h"
#include "DeepSeekV4PlanningGeometry.h"
#include "kernels/cpu/CPUInvocationWorkspace.h"
#include "kernels/cpu/gemm/CPUProjectionWorkspaceContract.h"
#include "loaders/ModelLoader.h"
#include "memory/CPUGroupedMoEStorageLayout.h"
#include "memory/CPURouterQ8StorageLayout.h"
#include "planning/PlanningModelMetadata.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace llaminar2::deepseek4
{
std::shared_ptr<const DSparkCPUWorkspacePlan> DSparkCPUWorkspacePlan::declare(ModelLoader &loader,
    std::shared_ptr<const PlanningTensorIndex> target, int width, DeviceId device, int context)
{
    const auto *manifest = loader.drafterManifest();
    if (!manifest || !target || !device.is_cpu() || !device.is_valid() ||
        loader.predictorMaterialization() != SharedPredictorMaterialization::Active || !loader.drafterArtifactIdentity())
        throw std::invalid_argument("DeepSeek-V4 drafter CPU workspace requires its original active paired source and allocator");
    const auto &m = *manifest;
    const auto &profile = target->profile();
    if (profile.architecture != "deepseek4" || profile.mtp_layer_count != 0 || !deepseek4::memoryGeometry(profile) ||
        profile.d_model != m.hidden() || profile.vocab_size != m.block().vocab ||
        width <= 0 || width - 1 > m.proposalLimit() || width > m.window() || context < width || context > m.contextLimit() ||
        profile.serialize() != ModelMemoryProfile::fromGGUF(loader.getModel()).serialize())
        throw std::invalid_argument("DeepSeek-V4 DSpark CPU workspace differs from its original target/draft graph geometry");

    auto &draft = loader.requireActiveDrafterSource();
    const auto projection = [&](const DrafterWeightSource &source, bool routed) -> Projection {
        auto &owner = source.file == DrafterFile::Draft ? draft : loader;
        const auto &name = source.tensor.name;
        const auto *selected = owner.getModel().findTensor(name);
        if (!selected || selected->type != source.tensor.type || selected->dimensions != source.tensor.dimensions)
            throw std::invalid_argument("DeepSeek-V4 DSpark CPU workspace lost its manifested source: " + name);
        // Use the same canonical K/N/outer declaration as native preparation.
        // Tensor-info axes are intentionally different for matrices and stacks.
        const auto original = owner.nativeWeightSourceGeometry(name);
        const auto &dims = original.original_shape;
        constexpr auto max = static_cast<std::size_t>(std::numeric_limits<int>::max());
        if (dims.size() != (routed ? 3u : 2u) || (routed && dims[2] != static_cast<std::size_t>(m.block().experts)) ||
            dims[0] == 0 || dims[0] > max || dims[1] == 0 || dims[1] > max)
            throw std::invalid_argument("DeepSeek-V4 DSpark CPU workspace needs its original exact matrix: " + name);
        return {original.original_type, static_cast<int>(dims[1]), static_cast<int>(dims[0]),
            routed ? CPUProjectionNumericalPolicy::GPUAlignedExpert : CPUProjectionNumericalPolicy::BackendNative};
    };
    using G = DrafterGlobalWeight;
    using S = DrafterStageWeight;
    const int block = m.blockSize();
    const auto &g = m.block();
    const bool nextn = m.method() == DrafterMethod::LearnedNextN;
    auto input = projection(m.global(nextn ? G::JointProjection : G::MainProjection), false);
    if (nextn) input.rows_per_row = g.hc;
    std::vector context_projections{input};
    std::vector<Invocation> draft_projections{{projection(m.global(G::TargetOutput), false), block, 0}};
    if (nextn) draft_projections.push_back({input, 1, 0});
    else draft_projections.push_back({projection(m.global(G::MarkovOutput), false), 1, 0});
    // Native HC, grouped wo_a, embedding, norm and confidence primitives use
    // their arena views directly. Only these actual prepared GEMM sites own
    // named invocation buffers. The same KV weight also serves the context FC/KV suffix.
    for (std::size_t layer = 0; layer < m.stages(); ++layer)
    {
        const auto matrix = [&](S role, bool routed = false) { return projection(m.stage(layer, role), routed); };
        context_projections.push_back(matrix(S::KV));
        for (auto role : {S::QueryA, S::QueryB, S::KV, S::AttentionOutputB, S::SharedGate, S::SharedUp})
            draft_projections.push_back({matrix(role), block, 0});
        draft_projections.push_back({matrix(S::SharedDown), block, block});
        for (auto role : {S::ExpertGate, S::ExpertUp})
            draft_projections.push_back({matrix(role, true), block, 0});
        // Batched down dispatch admits a simultaneously live top-k bundle
        // even at smaller M, but its source transform consumes block rows.
        draft_projections.push_back({matrix(S::ExpertDown, true), std::max(block, g.selectedExperts), block});
    }
    return std::shared_ptr<const DSparkCPUWorkspacePlan>(new DSparkCPUWorkspacePlan(std::move(target), device,
        context, width, m.window(), block, m.hidden(), g.expertWidth, g.experts, g.selectedExperts,
        std::move(context_projections), std::move(draft_projections)));
}

DSparkCPUWorkspacePlan::DSparkCPUWorkspacePlan(std::shared_ptr<const PlanningTensorIndex> target, DeviceId device,
    int context, int width, int window, int block, int hidden, int intermediate, int experts, int top_k,
    std::vector<Projection> context_projections, std::vector<Invocation> draft_projections)
    : target_(std::move(target)), device_(device), context_(context), target_width_(width), window_(window),
      block_(block), hidden_(hidden), intermediate_(intermediate), experts_(experts), top_k_(top_k),
      context_projections_(std::move(context_projections)), draft_projections_(std::move(draft_projections))
{}

void DSparkCPUWorkspacePlan::requireOriginal(const ModelMemoryProfile &profile, DeviceId device, int context) const
{
    target_->requireProfile(profile);
    if (device != device_ || context != context_)
        throw std::invalid_argument("DeepSeek-V4 DSpark CPU workspace quote names a foreign original participant or context");
}

WorkspaceRequirements DSparkCPUWorkspacePlan::projectionRequirements(const Projection &projection,
    int rows, int workers, CPUExecutionGeometry execution)
{
    return CPUProjectionWorkspaceContract::sourceNative(projection.format,
        {.rows = rows * projection.rows_per_row, .n = projection.n, .k = projection.k, .workers = workers,
         .execution = execution, .numerical_policy = projection.arithmetic});
}

WorkspaceRequirements DSparkCPUWorkspacePlan::contextRequirements(int rows, int workers, CPUExecutionGeometry execution) const
{
    if (rows <= 0 || rows > window_ || rows > context_)
        throw std::invalid_argument("DeepSeek-V4 DSpark CPU context workspace requires an admitted positive suffix extent");
    WorkspaceRequirements result;
    for (const auto &projection : context_projections_)
        result.merge(projectionRequirements(projection, rows, workers, execution));
    return result;
}

WorkspaceRequirements DSparkCPUWorkspacePlan::draftRequirements(int workers, CPUExecutionGeometry execution) const
{
    WorkspaceRequirements result;
    result.cpu_grouped_moe_storage = std::make_shared<const CPUGroupedMoEStorageLayout>(
        CPUGroupedMoEStorageLayout::declare(block_, hidden_, intermediate_, experts_, top_k_, device_));
    result.cpu_router_q8_storage = std::make_shared<const CPURouterQ8StorageLayout>(
        CPURouterQ8StorageLayout::declare(block_, hidden_, device_));
    // CPU execution orders the routed and shared stages on the original team.
    // These are invocation-owned requirements; the two stages never own
    // concurrent copies of the named quantizer or input transform.
    for (const auto &invocation : draft_projections_)
    {
        result.merge(projectionRequirements(invocation.projection, invocation.rows, workers, execution));
        if (invocation.swiglu_rows)
            result.merge(cpuSwiGLUWorkspaceRequirements(invocation.swiglu_rows, invocation.projection.k));
    }
    return result;
}

int DSparkCPUWorkspacePlan::prefillSuffixRows(int prefill_rows) const
{
    if (prefill_rows <= 0 || prefill_rows > context_)
        throw std::invalid_argument("DeepSeek-V4 DSpark CPU prefill workspace requires the original chunk envelope");
    return std::min(prefill_rows, window_);
}
} // namespace llaminar2::deepseek4

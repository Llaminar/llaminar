/**
 * @file DeepSeekV4DSparkWeightPlan.cpp
 * @brief Map draft semantics to original, prepared, and expert-slab load roles.
 *
 * This builder contributes only declarative source requirements. WeightManager
 * and PhysicalMemoryAuthority still own preparation, allocation and retirement.
 */
#include "DeepSeekV4DSparkWeightPlan.h"
#include <limits>
#include <stdexcept>
#include <utility>


namespace llaminar2::deepseek4
{
namespace
{
using G = DSparkGlobalWeight;
using S = DSparkStageWeight;

/** @brief Dispatch class says how a graph consumes the original source bytes. */
enum class Access { RawGain, RawMatrix, PreparedMatrix, NativeLookup, Router, ExpertSlab };

/** @brief Weight-plan role and preparation intent, derived from one manifested operand. */
struct Usage
{
    WeightRole role;
    Access access;
};

/** @return Graph consumption of a root-sidecar role; borrowing target tensors is not a load. */
Usage globalUsage(G role)
{
    switch (role)
    {
    case G::MainProjection:
    case G::MarkovOutput: return {WeightRole::PredictorProjection, Access::PreparedMatrix};
    case G::MainNorm:
    case G::OutputNorm:
    case G::HCHeadBase:
    case G::HCHeadScale: return {WeightRole::DeepSeekV4Operator, Access::RawGain};
    case G::HCHeadFn:
    case G::Confidence: return {WeightRole::DeepSeekV4NativeProjection, Access::RawMatrix};
    case G::MarkovInput: return {WeightRole::Embedding, Access::NativeLookup};
    case G::TargetEmbedding:
    case G::TargetOutput:
    case G::Count: break;
    }
    throw std::invalid_argument("DeepSeek-V4 DSpark: target-only or invalid draft plan role");
}

/** @return One stage's original native format consumer, independent of fixture geometry. */
Usage stageUsage(S role)
{
    switch (role)
    {
    case S::AttentionNorm: case S::FFNNorm:
    case S::HCAttnBase: case S::HCAttnScale: case S::HCFFNBase: case S::HCFFNScale:
    case S::AttentionSinks: case S::QueryANorm: case S::KVNorm: case S::RouterBias:
        return {WeightRole::DeepSeekV4Operator, Access::RawGain};
    case S::HCAttnFn: case S::HCFFNFn: case S::AttentionOutputA:
        return {WeightRole::DeepSeekV4NativeProjection, Access::RawMatrix};
    case S::QueryA: case S::QueryB:
        return {WeightRole::AttentionQ, Access::PreparedMatrix};
    case S::KV: return {WeightRole::AttentionK, Access::PreparedMatrix};
    case S::AttentionOutputB: return {WeightRole::AttentionWO, Access::PreparedMatrix};
    case S::Router: return {WeightRole::MoERouter, Access::Router};
    case S::ExpertGate: return {WeightRole::MoEExpertGate, Access::ExpertSlab};
    case S::ExpertDown: return {WeightRole::MoEExpertDown, Access::ExpertSlab};
    case S::ExpertUp: return {WeightRole::MoEExpertUp, Access::ExpertSlab};
    case S::SharedGate: return {WeightRole::SharedExpertGate, Access::PreparedMatrix};
    case S::SharedDown: return {WeightRole::SharedExpertDown, Access::PreparedMatrix};
    case S::SharedUp: return {WeightRole::SharedExpertUp, Access::PreparedMatrix};
    case S::Count: break;
    }
    throw std::invalid_argument("DeepSeek-V4 DSpark: invalid draft layer plan role");
}

/** @brief Bind original source shape and ordinary weight-store preparation, without materialization. */
void append(WeightPlan &out, const DSparkWeightSource &operand, DeviceId device, int layer, Usage usage)
{
    if (operand.file != DSparkFile::Draft)
        throw std::invalid_argument("DeepSeek-V4 DSpark: draft plan attempted to claim a target tensor");
    WeightRequirement r;
    const auto &info = operand.tensor;
    r.canonical_name = info.name;
    r.source_name = info.name;
    r.role = usage.role;
    r.layer = layer;
    r.target_device = device;
    r.lookup_device = device;
    r.bypass_tensor_parallel = true;
    r.host_policy = device.is_cpu() ? WeightHostPolicy::RequiredForCPUExecution
                                   : WeightHostPolicy::RequiredUntilGraphMaterialized;
    switch (usage.access)
    {
    case Access::RawGain: case Access::RawMatrix: case Access::Router:
        r.expected_prepared_kind = device.is_cpu() ? PreparedWeightKind::CPUResidentTensor : PreparedWeightKind::None;
        break;
    case Access::PreparedMatrix:
        r.expected_prepared_kind = device.is_cpu() ? PreparedWeightKind::CpuPackedGemm : PreparedWeightKind::CudaInt8PackedGemm;
        break;
    case Access::NativeLookup:
        if (device.is_cuda() && info.isQuantized()) r.expected_prepared_kind = PreparedWeightKind::PreparedEmbedding;
        else
        {
            // Floating lookup consumes the existing native table, not a GEMM
            // pack or the prepared quantized embedding protocol.
            r.role = WeightRole::DeepSeekV4NativeProjection;
            r.expected_prepared_kind = device.is_cpu() ? PreparedWeightKind::CPUResidentTensor : PreparedWeightKind::None;
        }
        break;
    case Access::ExpertSlab:
        r.residency_category = device.is_cuda() ? WeightResidencyCategory::AcceleratorRoutedExpert
                                               : WeightResidencyCategory::CpuFallbackExpert;
        // A rank-three parent establishes exact source geometry; the weight
        // pipeline, not the graph, prepares one native triplet per expert.
        r.expected_prepared_kind = PreparedWeightKind::None;
        break;
    }
    // Explicit CPU lookup on a GPU plan denotes source-only storage, not a
    // raw operand transferable to the graph. Use that purpose only where a
    // prepared owner consumes the bytes without a device view of the source.
    if (device.is_cuda() && (usage.access == Access::PreparedMatrix || usage.access == Access::ExpertSlab ||
                             r.expected_prepared_kind == PreparedWeightKind::PreparedEmbedding))
        r.lookup_device = DeviceId::cpu();
    if (usage.access == Access::PreparedMatrix || usage.access == Access::NativeLookup)
    {
        r.slice.source_rows = r.slice.row_count = info.dimensions.at(0);
        r.slice.source_cols = r.slice.col_count = info.dimensions.at(1);
    }
    out.add(std::move(r));
}

} // namespace

WeightPlan makeDSparkWeightPlan(const DeepSeekV4DSparkManifest &m, ModelContextId id, DeviceId device)
{
    if (!device.is_valid() || (!device.is_cpu() && !device.is_cuda()) || id.value == 0 ||
        m.stages() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("DeepSeek-V4 DSpark: invalid draft context or weight participant");
    WeightPlan result({.mode = WeightInferenceMode::SingleDevice, .model_id = id, .devices = {device}},
                      PhysicalMemoryOwner::AdditionalModelWeights);
    for (std::size_t i = 0; i < static_cast<std::size_t>(G::Count); ++i)
    {
        const auto role = static_cast<G>(i);
        const auto &operand = m.global(role);
        if (operand.file == DSparkFile::Draft) append(result, operand, device, -1, globalUsage(role));
    }
    for (std::size_t layer = 0; layer < m.stages(); ++layer)
        for (std::size_t i = 0; i < static_cast<std::size_t>(S::Count); ++i)
        {
            const auto role = static_cast<S>(i);
            append(result, m.stage(layer, role), device, static_cast<int>(layer), stageUsage(role));
        }
    return result;
}
} // namespace llaminar2::deepseek4

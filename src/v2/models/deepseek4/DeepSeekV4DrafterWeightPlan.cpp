/**
 * @file DeepSeekV4DrafterWeightPlan.cpp
 * @brief Map draft semantics to original, prepared, and expert-slab load roles.
 *
 * This builder contributes only declarative source requirements. WeightManager
 * and PhysicalMemoryAuthority still own preparation, allocation and retirement.
 */
#include "DeepSeekV4DrafterWeightPlan.h"
#include "DeepSeekV4DrafterHalfLoad.h"

#include "kernels/common/NativeEmbeddingLayout.h"
#include "kernels/cpu/gemm/CPUWeightPreparationGeometry.h"
#include "loaders/BoundedGPUExpertSource.h"
#include "kernels/cpu/gemm/CPUWeightPreparationMemory.h"
#include "loaders/ModelLoader.h"
#include "loaders/PreparedWeightIdentityContract.h"
#include "loaders/PreparedWeightRepresentationContract.h"
#include "loaders/gpu_pipeline/LoadOrchestrator.h"
#include "utils/DebugEnv.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace llaminar2::deepseek4
{
namespace
{
using G = DrafterGlobalWeight;
using S = DrafterStageWeight;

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
    case G::JointProjection:
    case G::MarkovOutput: return {WeightRole::PredictorProjection, Access::PreparedMatrix};
    case G::MainNorm:
    case G::EmbeddingNorm:
    case G::HiddenNorm:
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
    throw std::invalid_argument("DeepSeek-V4 drafter: target-only or invalid draft plan role");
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
    throw std::invalid_argument("DeepSeek-V4 drafter: invalid draft layer plan role");
}

/** @brief Bind original source shape and ordinary weight-store preparation, without materialization. */
void append(WeightPlan &out, const DrafterWeightSource &operand, DeviceId device, int layer, Usage usage)
{
    if (operand.file != DrafterFile::Draft)
        throw std::invalid_argument("DeepSeek-V4 drafter: draft plan attempted to claim a target tensor");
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

/** @return Product of one original matrix population and its physical extent, or fail before quoting. */
std::size_t checkedProduct(std::size_t a, std::size_t b)
{
    if (b && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::overflow_error("DeepSeek-V4 drafter source extent overflows");
    return a * b;
}

/** @return The exact source declared by one draft requirement, never the main target's tensor. */
const DrafterWeightSource &originalDraftSource(const DeepSeekV4DrafterManifest &m, const WeightRequirement &req)
{
    // NextN stores its global roles under the block name (blk.N.nextn.*), and the
    // plan infers a layer from that name, so the layer does not tell the two apart.
    for (std::size_t i = 0; i < static_cast<std::size_t>(G::Count); ++i)
    {
        const auto role = static_cast<G>(i);
        if (!m.has(role)) continue;
        const auto &w = m.global(role);
        if (w.file == DrafterFile::Draft && w.tensor.name == req.source_name) return w;
    }
    if (req.layer >= m.sourceLayer(0) && static_cast<std::size_t>(req.layer - m.sourceLayer(0)) < m.stages())
        for (std::size_t i = 0; i < static_cast<std::size_t>(S::Count); ++i)
        {
            const auto &w = m.stage(static_cast<std::size_t>(req.layer - m.sourceLayer(0)), static_cast<S>(i));
            if (w.tensor.name == req.source_name) return w;
        }
    throw std::logic_error("DeepSeek-V4 drafter lost the exact source role: " + req.source_name);
}

/** @return Original geometry after the supplied loader proves the same model-local source role. */
NativeWeightSourceGeometry checkedDraftGeometry(const DeepSeekV4DrafterManifest &m, ModelLoader &loader,
                                                const WeightRequirement &req)
{
    const auto &original = originalDraftSource(m, req).tensor;
    const auto *descriptor = loader.getModel().findTensor(req.source_name);
    if (!descriptor || descriptor->dimensions != original.dimensions || descriptor->type != original.type)
        throw std::invalid_argument("DeepSeek-V4 drafter quote source differs from the original pair: " + req.source_name);
    return loader.nativeWeightSourceGeometry(req.source_name);
}

/** @brief Add one corresponding original storage charge, rejecting unrepresentable bytes. */
void addBytes(std::size_t &total, std::size_t next)
{
    if (next > std::numeric_limits<std::size_t>::max() - total)
        throw std::overflow_error("DeepSeek-V4 drafter retained weight BOM overflows");
    total += next;
}

/** @return Exact raw CPU root quote when the prepared graph aliases final tensor bytes. */
std::size_t cpuRawRoot(const NativeWeightSourceProjection &source, CPUStoragePlacement placement,
                       TensorType originalType, WeightPrecision precision)
{
    const auto elements = checkedProduct(checkedProduct(source.finalRows(), source.finalColumns()), source.matrix_count);
    if (precision == WeightPrecision::CONVERT_TO_FP32 || (precision == WeightPrecision::NATIVE && originalType == TensorType::FP32))
        return placement.physicalBytes<float>(elements);
    if (precision == WeightPrecision::CONVERT_TO_FP16 || precision == WeightPrecision::CONVERT_TO_BF16 ||
        (precision == WeightPrecision::NATIVE && (originalType == TensorType::FP16 || originalType == TensorType::BF16)))
        return placement.physicalBytes<std::uint16_t>(elements);
    if (precision == WeightPrecision::NATIVE)
        return placement.physicalBytes<std::uint8_t>(checkedProduct(source.range.nativeBytes(), source.matrix_count));
    throw std::invalid_argument("DeepSeek-V4 drafter CPU quote has no explicitly admitted final representation");
}
} // namespace

WeightPlan makeDrafterWeightPlan(const DeepSeekV4DrafterManifest &m, ModelContextId id, DeviceId device)
{
    if (!device.is_valid() || (!device.is_cpu() && !device.is_cuda()) || id.value == 0 ||
        m.stages() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("DeepSeek-V4 drafter: invalid draft context or weight participant");
    WeightPlan result({.mode = WeightInferenceMode::SingleDevice, .model_id = id, .devices = {device}},
                      PhysicalMemoryOwner::AdditionalModelWeights);
    for (std::size_t i = 0; i < static_cast<std::size_t>(G::Count); ++i)
    {
        const auto role = static_cast<G>(i);
        if (!m.has(role)) continue;
        const auto &operand = m.global(role);
        if (operand.file == DrafterFile::Draft) append(result, operand, device, -1, globalUsage(role));
    }
    for (std::size_t layer = 0; layer < m.stages(); ++layer)
        for (std::size_t i = 0; i < static_cast<std::size_t>(S::Count); ++i)
        {
            const auto role = static_cast<S>(i);
            append(result, m.stage(layer, role), device, m.sourceLayer(layer), stageUsage(role));
        }
    return result;
}

DrafterCPUWeightMemory quoteDrafterCPUWeightMemory(const DeepSeekV4DrafterManifest &m, ModelLoader &loader,
                                                ModelContextId id, DeviceId device)
{
    if (!device.is_valid() || !device.is_cpu())
        throw std::invalid_argument("DeepSeek-V4 drafter CPU weight quote requires the explicit CPU sidecar source");
    const auto plan = makeDrafterWeightPlan(m, id, device);
    if (plan.size() != m.ownedTensors())
        throw std::invalid_argument("DeepSeek-V4 drafter CPU quote incomplete original sidecar directory");
    const auto placement = loader.nativeWeightSourcePlacement();
    const auto budget = configuredNativeWeightLoadStagingBudgetBytes();
    const auto &policy = debugEnv().gemm;
    DrafterCPUWeightMemory result;
    for (const auto &req : plan.requirements())
    {
        const auto shape = checkedDraftGeometry(m, loader, req);
        const auto originalType = shape.original_type;
        const auto repr = PreparedWeightRepresentationContract::resolve(req.role, originalType, req.canonical_name,
            loader.architecture(), policy.gdn_projection_arithmetic, policy.moe_router_arithmetic);
        const auto operand = PreparedWeightRepresentationContract::operandPrecision(req.role, originalType, req.canonical_name,
            loader.architecture(), policy.gdn_projection_arithmetic, policy.moe_router_arithmetic);
        const auto precision = PreparedWeightRepresentationContract::resolveCPUWeightPrecision(
            req.role, originalType, WeightPrecision::NATIVE, repr, operand);
        const bool expert = isRoutedExpertRole(req.role);
        const bool prepared = expert || req.expected_prepared_kind == PreparedWeightKind::CpuPackedGemm;
        const auto classification = PreparedWeightIdentityContract::classifyOriginalMatrix(req.role, device);
        if (!expert && shape.original_shape.size() == 2 && classification != PreparedGemmClassification::RequiresSchema &&
            prepared != (classification == PreparedGemmClassification::Gemm))
            throw std::logic_error("DeepSeek-V4 drafter CPU quote changed the native plan's consumer: " + req.source_name);
        for (const auto &projection : projectNativeWeightSource(req, shape))
        {
            const auto rows = projection.finalRows(), columns = projection.finalColumns();
            const auto staging = quoteCPUWeightPreparation(originalType, rows, columns, precision,
                prepared ? CPUWeightConsumer::PreparedGemm : CPUWeightConsumer::ResidentTensor, operand);
            if (staging)
                result.stagingPeakBytes = std::max(result.stagingPeakBytes,
                    resolveNativeWeightLoadStaging(*staging, placement, budget).physical_bytes);
            const bool floating = originalType == TensorType::FP32 || originalType == TensorType::FP16 ||
                                  originalType == TensorType::BF16;
            // Each logical expert uses a distinct padded prepared root, not one
            // packed matrix of E*N rows; this matches the CPU materializer.
            const auto bytes = prepared && !floating && precision == WeightPrecision::NATIVE
                ? placement.physicalBytes<std::uint8_t>(
                    CPUWeightPreparationMemory::sourceNative(tensorTypeName(originalType), rows, columns).persistent_payload_bytes)
                : cpuRawRoot(projection, placement, originalType, precision);
            addBytes(result.retainedBytes, bytes);
        }
    }
    return result;
}

DrafterCUDAWeightMemory quoteDrafterCUDAWeightMemory(const DeepSeekV4DrafterManifest &m, ModelLoader &loader,
                                                  ModelContextId id, DeviceId device, bool expertsInHalves)
{
    if (!device.is_valid() || !device.is_cuda())
        throw std::invalid_argument("DeepSeek-V4 drafter CUDA quote requires a CUDA participant");
    // The staging quote counts on a payload that stays in the file. Planning maps nothing because it reads the directory
    // only; a loader that was to map the file and could not would keep the payload in memory that nobody quoted.
    if (loader.usesMmap() && !loader.isMmapActive())
        throw std::runtime_error("DeepSeek-V4 drafter: the model file could not be mapped, and CUDA loads a drafter only from a mapped file");
    const auto plan = makeDrafterWeightPlan(m, id, device);
    if (plan.size() != m.ownedTensors())
        throw std::invalid_argument("DeepSeek-V4 drafter CUDA quote incomplete original sidecar directory");
    const auto stagingPolicy = configuredGPUWeightLoadMemoryPolicy();
    constexpr auto owner = PhysicalMemoryOwner::AdditionalModelWeights;
    LoadOrchestrator packed; // Planning-only: no native backend or allocation authority.
    packed.addDevice(device.ordinal);
    DrafterCUDAWeightMemory result;
    const auto &policy = debugEnv().gemm;
    for (const auto &req : plan.requirements())
    {
        const auto shape = checkedDraftGeometry(m, loader, req);
        if (PreparedWeightRepresentationContract::resolve(req.role, shape.original_type, req.canonical_name,
                loader.architecture(), policy.gdn_projection_arithmetic, policy.moe_router_arithmetic) !=
                ModelPreparedWeightRepresentation::SourceNative)
            throw std::invalid_argument("DeepSeek-V4 drafter CUDA plan requires original native operands: " + req.source_name);
        const auto &dims = shape.original_shape;
        const bool expert = isRoutedExpertRole(req.role);
        if (dims.empty() || dims.size() > 3 || expert != (dims.size() == 3) || dims[0] % shape.native_group_elements)
            throw std::invalid_argument("DeepSeek-V4 drafter CUDA source has foreign whole-tensor geometry");
        if (expert && expertsInHalves) continue;
        const auto columns = dims[0];
        // All logical matrices of one manifested expert parent are adjacent
        // and share K, format, and full-N stride. The loader coalesces them
        // into one physical run before applying the ordinary packed layout.
        const auto rows = dims.size() == 1 ? 1u : checkedProduct(dims[1], expert ? dims[2] : 1u);
        if (columns > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            rows > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::overflow_error("DeepSeek-V4 drafter CUDA matrix exceeds native loader geometry");
        const auto raw = checkedProduct(rows, checkedProduct(columns / shape.native_group_elements, shape.native_group_bytes));
        if (expert || req.expected_prepared_kind == PreparedWeightKind::CudaInt8PackedGemm)
        {
            if (const auto *format = native_quantised_formats::forQuantType(tensorTypeName(shape.original_type)))
            {
                constexpr auto layout = GPUPreparedWeightPoolLayout::SourceNative;
                const auto allocation = gpuPreparedWeightPoolAllocation(*format, layout);
                packed.planWeightForOwner(device.ordinal, req.canonical_name, static_cast<int>(rows), static_cast<int>(columns),
                    allocation.payload_bytes_per_block, allocation.has_mins, allocation.has_emins,
                    nativeQuantisedScalePlaneWidth(canonicalDeviceVnniCodebookId(*format)), raw, owner, {0},
                    gpuPreparedWeightCodedDeclaration(*format, layout, device));
            }
            else if (PreparedWeightRepresentationContract::isFloatingSource(shape.original_type))
                packed.planRawWeightForOwner(device.ordinal, req.canonical_name, static_cast<int>(rows), static_cast<int>(columns), raw, owner);
            else throw std::invalid_argument("DeepSeek-V4 drafter CUDA dense/expert codebook has no canonical preparation");
        }
        else if (req.expected_prepared_kind == PreparedWeightKind::PreparedEmbedding)
        {
            const auto layout = NativeEmbeddingLayout::forSource(shape.original_type, rows, columns);
            addBytes(result.retainedBytes, layout.byte_size);
            const auto staging = resolveGPUWeightLoadMemoryGeometry(layout.byte_size, stagingPolicy);
            result.hostStagingPeakBytes = std::max(result.hostStagingPeakBytes, staging.staging_slot_bytes);
        }
        else if (req.expected_prepared_kind == PreparedWeightKind::None && req.lookup_device == device)
            addBytes(result.rawWeightBytes, raw);
        else throw std::invalid_argument("DeepSeek-V4 drafter CUDA source is missing its exact execution representation");
    }
    addBytes(result.retainedBytes, result.rawWeightBytes);
    addBytes(result.retainedBytes, packed.plannedPersistentBytes(device.ordinal, owner));
    result.packedStaging = resolveGPUWeightLoadMemoryGeometry(packed.getPool(device.ordinal)->maximumPlannedStagingBytes(), stagingPolicy);
    result.hostStagingPeakBytes = std::max(result.hostStagingPeakBytes, result.packedStaging.host_staging_bytes);
    return result;
}

DrafterPairedWeightRequirements DrafterPairedWeightRequirements::declare(ModelLoader &target, DeviceId device,
    std::optional<unsigned> half)
{
    const auto *manifest = target.drafterManifest();
    if (!manifest || (!device.is_cpu() && !device.is_cuda()))
        throw std::invalid_argument("DeepSeek-V4 drafter weight requirements need the authenticated CPU/CUDA pair");
    auto &draft = target.requireActiveDrafterSource();
    // Like ModelContext's prepared identity, this identifies one live source owner.
    // Draft and target coexist and their same-name block roles must never share it.
    const ModelContextId id{reinterpret_cast<std::uintptr_t>(&draft)};
    auto weights = makeDrafterWeightPlan(*manifest, id, device);
    const bool fullHalves = hasDrafterHalves(*manifest);
    const bool expertHalves = !fullHalves && hasDrafterExpertHalves(*manifest);
    if (half && (!device.is_cuda() || *half >= DrafterHalfLayout::kParticipants || (!fullHalves && !expertHalves)))
        throw std::invalid_argument("DeepSeek-V4 drafter halves need one of two CUDA participants and BF16 matrices or MXFP4 experts of the published shape");
    if (device.is_cpu())
    {
        const auto quote = quoteDrafterCPUWeightMemory(*manifest, draft, id, device);
        return {*manifest, draft, std::move(weights), quote.retainedBytes, quote.stagingPeakBytes, 0};
    }
    const auto quote = quoteDrafterCUDAWeightMemory(*manifest, draft, id, device, half.has_value());
    if (!half) return {*manifest, draft, std::move(weights), quote.retainedBytes, quote.hostStagingPeakBytes, quote.packedStaging.staging_bytes};
    const auto halves = fullHalves ? quoteDrafterHalves(manifest->stages(), manifest->block().experts, device)
                                   : quoteDrafterExpertHalves(manifest->stages(), manifest->block().experts, device); // Loaded before the packed matrices, whose staging is not allocated yet.
    return {*manifest, draft, std::move(weights), quote.retainedBytes + halves.retainedBytes, std::max(quote.hostStagingPeakBytes, halves.hostStagingBytes),
        std::max(quote.packedStaging.staging_bytes, halves.staging.staging_bytes), half};
}

PhysicalMemoryPlanBuilder DrafterPairedWeightRequirements::extendColdPlan(const PhysicalMemoryPlan &target,
    PhysicalMemoryAllocatorIdentity participant, PhysicalMemoryAllocatorIdentity hostStaging,
    DrafterVocabularyTables tables) const
{
    const auto *execution = target.find(participant);
    const auto *host = target.find(hostStaging);
    constexpr auto staging = PhysicalMemoryOwner::WeightLoadStaging;
    constexpr auto additional = PhysicalMemoryOwner::AdditionalModelWeights;
    if (!execution || !host || participant.world_rank < 0 || participant.world_rank != hostStaging.world_rank ||
        !hostStaging.device.is_cpu() || weights_.strategy().devices != std::vector<DeviceId>{participant.device} ||
        (participant.device.is_cpu() ? participant != hostStaging || device_staging_bytes_ != 0 :
            !participant.device.is_cuda() || hostStaging == participant) ||
        (execution->bytes(additional) != 0) != (tables == DrafterVocabularyTables::MirroredBesideShard))
        throw std::invalid_argument("DeepSeek-V4 drafter cold quote needs original, unpaired execution and host allocators");

    PhysicalMemoryPlanBuilder retained, targetWindow, draftWindow;
    for (const auto &row : target.resources())
    {
        PhysicalMemoryBOMBuilder concurrent(row.resource());
        const auto allocator = PhysicalMemoryAllocatorIdentity{row.resource().world_rank, row.resource().device};
        for (std::size_t i = 0; i < PhysicalMemoryBOM::ownerCount(); ++i)
        {
            const auto owner = PhysicalMemoryBOM::ownerAt(i);
            const auto &charge = row.charge(owner);
            // Every unrelated allocator's staging stays concurrent. Only the
            // original two sides used by this one serial setup are replaced.
            if (owner == staging && (allocator == participant || allocator == hostStaging))
            {
                if (charge.already_resident_bytes != 0)
                    throw std::invalid_argument("DeepSeek-V4 drafter cold quote cannot fold a retained staging credit");
                targetWindow.add(row.resource(), owner, charge.planned_bytes);
            }
            else concurrent.add(owner, charge.planned_bytes, charge.already_resident_bytes);
        }
        retained.add(concurrent.build());
    }
    retained.add(execution->resource(), additional, retained_bytes_);
    draftWindow.add(host->resource(), staging, host_staging_bytes_);
    if (participant.device.is_cuda()) draftWindow.add(execution->resource(), staging, device_staging_bytes_);
    const std::array phases{targetWindow.build(), draftWindow.build()};
    retained.addMutuallyExclusive(phases);
    return retained;
}


} // namespace llaminar2::deepseek4

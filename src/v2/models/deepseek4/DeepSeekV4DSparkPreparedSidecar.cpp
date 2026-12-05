/**
 * @file DeepSeekV4DSparkPreparedSidecar.cpp
 * @brief Prepare the original DSpark draft operands in the target's admitted setup lifetime.
 *
 * Cold loading is serialized behind the original target upload frontier. Raw
 * tensors retain their own TransferEngine-owned claims; packed tensors and
 * expert slabs remain owned by the original WeightManager preparation store.
 */
#include "DeepSeekV4DSparkPreparedSidecar.h"
#include "backends/ExplicitGPUStream.h"
#include "backends/IWorkerGPUContext.h"
#include "backends/NativeContextPreparation.h"
#include "loaders/ExpertGemmRegistry.h"
#include "loaders/gpu_pipeline/ReleasedWeightLoadStaging.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include "transfer/TransferEngine.h"

namespace llaminar2::deepseek4
{
std::array<std::vector<DeviceNativeQuantisedMatrixDesc>, 3>
DeepSeekV4DSparkPreparedSidecar::inspectCUDAExpertDirectory(std::size_t layer) const
{
    if (!device_.is_cuda() || layer >= manifest().stages())
        throw std::invalid_argument("DeepSeek-V4 DSpark CUDA expert directory requires an original prepared draft layer");
    const auto &registry = manager_->expertGemmRegistry();
    const auto &g = manifest().block();
    using Role = ExpertGemmRegistry::WeightRole;
    constexpr std::array roles{Role::GATE, Role::UP, Role::DOWN};
    std::array<std::vector<DeviceNativeQuantisedMatrixDesc>, 3> result;
    for (std::size_t role = 0; role < roles.size(); ++role)
    {
        const auto n = role == 2 ? manifest().hidden() : g.expertWidth;
        const auto k = role == 2 ? g.expertWidth : manifest().hidden();
        auto &table = result[role];
        table.reserve(g.experts);
        for (int e = 0; e < g.experts; ++e)
        {
            DeviceNativeQuantisedMatrixDesc desc{};
            auto *engine = registry.getEngine(device_, static_cast<int>(layer), e, roles[role]);
            if (!engine || !engine->inspectPreparedNativeQuantisedMatrixDesc(desc) ||
                !desc.valid() || desc.n != n || desc.k != k ||
                desc.arithmeticPolicyCodebookId() != kNativeQuantisedMXFP4Codebook)
                throw std::invalid_argument("DeepSeek-V4 DSpark CUDA expert directory lost original MXFP4 geometry");
            table.push_back(desc);
        }
    }
    return result;
}

DeepSeekV4DSparkPreparedSidecar DeepSeekV4DSparkPreparedSidecar::materializeCPU(std::shared_ptr<ModelContext> target,
    const DSparkPairedWeightRequirements &quote, DeviceId device, std::shared_ptr<PhysicalMemoryAuthority> memory)
{
    if (!device.is_cpu()) throw std::invalid_argument("DeepSeek-V4 DSpark CPU preparation requires its original admitted CPU");
    return materialize(std::move(target), quote, device, std::move(memory), nullptr);
}

DeepSeekV4DSparkPreparedSidecar DeepSeekV4DSparkPreparedSidecar::materializeCUDA(std::shared_ptr<ModelContext> target,
    const DSparkPairedWeightRequirements &quote, const PreparedGPUContextUsePermit &original)
{
    if (!original.device().is_cuda())
        throw std::invalid_argument("DeepSeek-V4 DSpark CUDA preparation requires the original admitted CUDA worker");
    return materialize(std::move(target), quote, original.device(), original.memory(), &original);
}

DeepSeekV4DSparkPreparedSidecar DeepSeekV4DSparkPreparedSidecar::materialize(std::shared_ptr<ModelContext> target,
    const DSparkPairedWeightRequirements &quote, DeviceId device, std::shared_ptr<PhysicalMemoryAuthority> memory,
    const PreparedGPUContextUsePermit *cuda)
{
    if (!target || !memory || quote.weightPlan().strategy().devices != std::vector<DeviceId>{device})
        throw std::invalid_argument("DeepSeek-V4 DSpark preparation requires its original admitted participant");
    auto &loader = target->concreteLoader();
    if (loader.dsparkManifest() != &quote.manifest() || &loader.requireActiveDSparkSource() != &quote.draftLoader())
        throw std::invalid_argument("DeepSeek-V4 DSpark weight requirements belong to a foreign pair");
    const auto ordinary = target->concreteWeightManager();
    if (!ordinary || ordinary->physicalMemoryAuthority() != memory ||
        !ordinary->lifecycleGates().device_preparation_complete)
        throw std::logic_error("DeepSeek-V4 DSpark setup must follow ordinary weight preparation on the same PMA");
    auto targetStore = ordinary->preparedWeightStoreIfInitialized();
    if (!targetStore)
        throw std::logic_error("DeepSeek-V4 DSpark setup requires the original prepared target store");
    if (cuda)
    {
        const auto source = target->nativeContextPreparation();
        if (!source || source->memory() != memory)
            throw std::invalid_argument("DeepSeek-V4 DSpark CUDA weight preparation must borrow the original target's native source");
        // The target owner can mint this receipt only after retiring actual
        // host/device staging. A readiness flag alone cannot authorize reuse.
        const auto staging = ordinary->releasedWeightLoadStaging(device);
        staging.requireFor(memory, device, staging.slotBytes());
    }
    auto draft = std::make_unique<WeightManager>(quote.draftLoader());
    draft->setWeightShardingConfig(WeightShardingConfig{});
    draft->installPhysicalMemoryAuthority(memory);
    draft->setPreparedWeightStore(std::make_shared<PreparedWeightStore>(quote.weightPlan().strategy().model_id));
    auto frozen = draft->materialize(quote.weightPlan());
    auto prepared = DeepSeekV4DSparkPreparedSidecar(std::move(target), std::move(targetStore),
        std::move(draft), std::move(frozen), device);
    if (cuda) prepared.publishCUDARawOperands(quote, *cuda);
    if (!prepared.manager_->prepareWeightsForDevice(prepared.frozen_, device, /*include_expert_jobs=*/true))
        throw std::runtime_error("DeepSeek-V4 DSpark native paired weight preparation failed");
    return prepared;
}

void DeepSeekV4DSparkPreparedSidecar::publishCUDARawOperands(const DSparkPairedWeightRequirements &quote,
    const PreparedGPUContextUsePermit &original)
{
    if (frozen_.physicalMemoryOwner() != PhysicalMemoryOwner::AdditionalModelWeights || original.device() != device_)
        throw std::logic_error("DeepSeek-V4 DSpark CUDA raw publication lost its original admitted draft owner");
    const auto &draft = quote.draftLoader().getModel();
    std::vector<const WeightBinding *> raw;
    for (const auto &requirement : quote.weightPlan().requirements())
    {
        // Packed matrices, prepared embeddings and routed native expert slabs
        // have their own production providers. Do not retain duplicate raw roots.
        if (requirement.expected_prepared_kind != PreparedWeightKind::None || isRoutedExpertRole(requirement.role)) continue;
        if (requirement.lookup_device != device_ || requirement.target_device != device_)
            throw std::logic_error("DeepSeek-V4 DSpark raw operand has a foreign lookup namespace");
        const auto &name = requirement.source_name;
        const auto *source = draft.findTensor(name);
        std::string lookup = name;
        if (requirement.layer >= 0)
        {
            const auto prefix = "blk." + std::to_string(requirement.layer) + ".";
            if (!lookup.starts_with(prefix)) throw std::logic_error("DeepSeek-V4 DSpark raw operand lost its exact draft layer");
            lookup.erase(0, prefix.size());
        }
        const auto *binding = frozen_.optionalLayerForDevice(requirement.layer, lookup, device_);
        if (!source || !binding || !binding->immutable || !binding->tensor ||
            binding->identity.canonical_name != name || binding->identity.role != requirement.role ||
            binding->identity.model_id != frozen_.strategy().model_id || binding->tensor->shape() != source->dimensions ||
            binding->tensor->native_type() != ggufToTensorType(source->type))
            throw std::invalid_argument("DeepSeek-V4 DSpark raw preparation changed the original native operand: " + name);
        raw.push_back(binding);
    }
    const auto &worker = original.worker();
    original.requireWorker(worker);
    worker->submitAndWait([&] {
        auto *stream = ExplicitGPUStream(worker->defaultStream()).get();
        for (const auto *binding : raw)
        {
            if (binding->tensor->debugName().empty()) binding->tensor->setDebugName(binding->identity.canonical_name);
            TransferEngine::instance().admitAndUploadRawGPUWeight(*binding->tensor, original,
                PhysicalMemoryOwner::AdditionalModelWeights, stream);
        }
    });
}
} // namespace llaminar2::deepseek4

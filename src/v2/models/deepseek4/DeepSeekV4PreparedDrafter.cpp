/**
 * @file DeepSeekV4PreparedDrafter.cpp
 * @brief Prepare the original DSpark draft operands in the target's admitted setup lifetime.
 *
 * Cold loading is serialized behind the original target upload frontier. Raw
 * tensors retain their own TransferEngine-owned claims; packed tensors and
 * expert slabs remain owned by the original WeightManager preparation store.
 */
#include "DeepSeekV4PreparedDrafter.h"
#include "backends/ExplicitGPUStream.h"
#include "backends/BackendManager.h"
#include "backends/IWorkerGPUContext.h"
#include "backends/NativeContextPreparation.h"
#include "loaders/ExpertGemmRegistry.h"
#include "loaders/PreparedOverlaySourceRetirement.h"
#include "loaders/gpu_pipeline/ReleasedWeightLoadStaging.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include "transfer/TransferEngine.h"
#include "utils/Logger.h"

namespace llaminar2::deepseek4
{
std::array<std::vector<DeviceNativeQuantisedMatrixDesc>, 3>
DeepSeekV4PreparedDrafter::inspectCUDAExpertDirectory(std::size_t layer) const
{
    if (!device_.is_cuda() || layer >= manifest().stages() || halves_)
        throw std::invalid_argument("DeepSeek-V4 drafter CUDA expert directory requires an original prepared draft layer");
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
            auto *engine = registry.getEngine(device_, manifest().sourceLayer(layer), e, roles[role]);
            if (!engine || !engine->inspectPreparedNativeQuantisedMatrixDesc(desc) ||
                !desc.valid() || desc.n != n || desc.k != k ||
                desc.arithmeticPolicyCodebookId() != kNativeQuantisedMXFP4Codebook)
                throw std::invalid_argument("DeepSeek-V4 drafter CUDA expert directory lost original MXFP4 geometry");
            table.push_back(desc);
        }
    }
    return result;
}

DeepSeekV4PreparedDrafter DeepSeekV4PreparedDrafter::materializeCPU(std::shared_ptr<ModelContext> target,
    const DrafterPairedWeightRequirements &quote, DeviceId device, std::shared_ptr<PhysicalMemoryAuthority> memory)
{
    if (!device.is_cpu()) throw std::invalid_argument("DeepSeek-V4 drafter CPU preparation requires its original admitted CPU");
    return materialize(std::move(target), quote, device, std::move(memory), nullptr);
}

DeepSeekV4PreparedDrafter DeepSeekV4PreparedDrafter::materializeCUDA(std::shared_ptr<ModelContext> target,
    const DrafterPairedWeightRequirements &quote, const PreparedGPUContextUsePermit &original)
{
    if (!original.device().is_cuda())
        throw std::invalid_argument("DeepSeek-V4 drafter CUDA preparation requires the original admitted CUDA worker");
    return materialize(std::move(target), quote, original.device(), original.memory(), &original);
}

DeepSeekV4PreparedDrafter DeepSeekV4PreparedDrafter::materialize(std::shared_ptr<ModelContext> target,
    const DrafterPairedWeightRequirements &quote, DeviceId device, std::shared_ptr<PhysicalMemoryAuthority> memory,
    const PreparedGPUContextUsePermit *cuda)
{
    if (!target || !memory || quote.weightPlan().strategy().devices != std::vector<DeviceId>{device})
        throw std::invalid_argument("DeepSeek-V4 drafter preparation requires its original admitted participant");
    auto &loader = target->concreteLoader();
    if (loader.drafterManifest() != &quote.manifest() || &loader.requireActiveDrafterSource() != &quote.draftLoader())
        throw std::invalid_argument("DeepSeek-V4 drafter weight requirements belong to a foreign pair");
    const auto ordinary = target->concreteWeightManager();
    if (!ordinary || ordinary->physicalMemoryAuthority() != memory ||
        !ordinary->lifecycleGates().device_preparation_complete)
        throw std::logic_error("DeepSeek-V4 drafter setup must follow ordinary weight preparation on the same PMA");
    auto targetStore = ordinary->preparedWeightStoreIfInitialized();
    if (!targetStore)
        throw std::logic_error("DeepSeek-V4 drafter setup requires the original prepared target store");
    if (cuda)
    {
        const auto source = target->nativeContextPreparation();
        if (!source || source->memory() != memory)
            throw std::invalid_argument("DeepSeek-V4 drafter CUDA weight preparation must borrow the original target's native source");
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
    auto prepared = DeepSeekV4PreparedDrafter(std::move(target), std::move(targetStore),
        std::move(draft), std::move(frozen), device);
    if (cuda) prepared.publishCUDARawOperands(quote, *cuda);
    if (quote.half())
    {
        auto *backend = getBackendFor(device);
        if (!backend) throw std::logic_error("DeepSeek-V4 drafter halves have no CUDA backend");
        prepared.halves_ = DrafterHalves::load(prepared, *quote.half(), *backend, memory, hasDrafterHalves(prepared.manifest())); // The matrices still have their host source.
    }
    if (!prepared.manager_->prepareWeightsForDevice(prepared.frozen_, device, /*include_expert_jobs=*/!prepared.halves_)) // The halves hold this participant's part of the experts.
        throw std::runtime_error("DeepSeek-V4 drafter native paired weight preparation failed");
    if (cuda)
    {
        // All CUDA raw operands, FP8/MXFP4 halves, and prepared matrices are now device-resident;
        // retire the host source roots so the drafter does not retain duplicate multi-GB copies in RAM.
        if (const auto *metadata = prepared.manager_->weightMetadataRegistry())
        {
            const auto retired = retireMaterializedParticipantSources(prepared.frozen_, *metadata);
            if (retired > 0)
                LOG_INFO("[DeepSeekV4PreparedDrafter] retired " << (retired >> 20)
                         << " MiB of host source weights after CUDA upload on " << device.toString());
        }
    }
    return prepared;
}

void DeepSeekV4PreparedDrafter::publishCUDARawOperands(const DrafterPairedWeightRequirements &quote,
    const PreparedGPUContextUsePermit &original)
{
    if (frozen_.physicalMemoryOwner() != PhysicalMemoryOwner::AdditionalModelWeights || original.device() != device_)
        throw std::logic_error("DeepSeek-V4 drafter CUDA raw publication lost its original admitted draft owner");
    const auto &draft = quote.draftLoader().getModel();
    std::vector<const WeightBinding *> raw;
    for (const auto &requirement : quote.weightPlan().requirements())
    {
        // Packed matrices, prepared embeddings and routed native expert slabs
        // have their own production providers. Do not retain duplicate raw roots.
        if (requirement.expected_prepared_kind != PreparedWeightKind::None || isRoutedExpertRole(requirement.role)) continue;
        if (requirement.lookup_device != device_ || requirement.target_device != device_)
            throw std::logic_error("DeepSeek-V4 drafter raw operand has a foreign lookup namespace");
        const auto &name = requirement.source_name;
        const auto *source = draft.findTensor(name);
        std::string lookup = name;
        if (requirement.layer >= 0)
        {
            const auto prefix = "blk." + std::to_string(requirement.layer) + ".";
            if (!lookup.starts_with(prefix)) throw std::logic_error("DeepSeek-V4 drafter raw operand lost its exact draft layer");
            lookup.erase(0, prefix.size());
        }
        const auto *binding = frozen_.optionalLayerForDevice(requirement.layer, lookup, device_);
        if (!source || !binding || !binding->immutable || !binding->tensor ||
            binding->identity.canonical_name != name || binding->identity.role != requirement.role ||
            binding->identity.model_id != frozen_.strategy().model_id || binding->tensor->shape() != source->dimensions ||
            binding->tensor->native_type() != ggufToTensorType(source->type))
            throw std::invalid_argument("DeepSeek-V4 drafter raw preparation changed the original native operand: " + name);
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

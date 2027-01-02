/**
 * @file DeepSeekV4VerifierBankPublicationStage.cpp
 * @brief Bind accepted target state publication to admitted original arena and workspace owners.
 *
 * Immutable address metadata is uploaded once at the standard cold workspace
 * boundary; it is not a host mirror of target state. Both native paths derive
 * actual copy runs from the original transaction and leave frontier updates
 * to its completion join.
 */
#include "DeepSeekV4VerifierBankPublicationStage.h"
#include "DeepSeekV4BufferId.h"

#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "kernels/IKVCache.h"
#include "memory/BufferArena.h"
#include "transfer/TransferEngine.h"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <utility>

namespace llaminar2::deepseek4
{
namespace
{
constexpr char kDescriptors[] = "dspark_target_native_bank_descriptors";
constexpr char kSchedule[] = "dspark_target_live_bank_schedule";
using Kind = DeepSeekV4PendingBank;
using Layer = DeepSeekV4AuxiliaryState::Layer;
using OriginalBank = DeepSeekV4AuxiliaryState::Bank;

/** @brief Declarative binding of pending record kinds to the original target owner. */
struct OriginalSlot
{
    OriginalBank Layer::*field;
    BufferId buffer;
    TensorType type;
};
constexpr std::array kOriginalSlots{
    OriginalSlot{&Layer::ring, deepseek4::DSV4_RAW_RING, TensorType::INT32},
    OriginalSlot{&Layer::compPool, deepseek4::DSV4_COMP_POOL, TensorType::INT32},
    OriginalSlot{&Layer::idxPool, deepseek4::DSV4_IDX_POOL, TensorType::INT32},
    OriginalSlot{&Layer::compKV, deepseek4::DSV4_COMP_RING_KV, TensorType::FP32},
    OriginalSlot{&Layer::compScore, deepseek4::DSV4_COMP_RING_SCORE, TensorType::FP32},
    OriginalSlot{&Layer::idxKV, deepseek4::DSV4_IDX_RING_KV, TensorType::FP32},
    OriginalSlot{&Layer::idxScore, deepseek4::DSV4_IDX_RING_SCORE, TensorType::FP32},
};
static_assert(kOriginalSlots.size() == static_cast<std::size_t>(Kind::Count));

/** @brief Workspace-owned identity receipt; only external capture consumers hold allocation leases. */
struct PublishedBankTable
{
    const void *address;
};

/** @brief Reject foreign original owners before binding their addresses. */
void require(bool ok, const char *why)
{
    if (!ok) throw std::invalid_argument(std::string("DeepSeek-V4 verifier bank publication: ") + why);
}
}

std::unique_ptr<DeepSeekV4VerifierBankPublicationStage> DeepSeekV4VerifierBankPublicationStage::fromOriginalCache(
    BufferArena &arena, const DeepSeekV4VerifierWorkspace &workspace, const IKVCache &cache, DeepSeekV4VerifierBankReceipt receipt)
{
    const auto *owner = dynamic_cast<const DeepSeekV4AuxiliaryState *>(cache.auxiliaryState());
    const auto layers = cache.n_layers();
    const auto begin = cache.first_layer_index();
    require(!isGraphCaptureActive() && owner && &owner->cache() == &cache && owner->device() == workspace.geometry().device &&
            layers > 0 && begin >= 0 && layers - 1 <= std::numeric_limits<int>::max() - begin &&
            static_cast<std::size_t>(layers) == owner->archiveGeometry().layers.size(),
            "receipt does not name its initialized original model-bank cache");
    if (owner->device().is_cuda())
        require(receipt.originalFrontier && receipt.originalFrontier == cache.deviceSequenceCachedTokenCountPtr(),
                "CUDA receipt must borrow the original cache's resident sequence frontier");
    require(DeepSeekV4SpeculativeBankLayout(owner->archiveGeometry(), workspace.geometry().maxRows) == workspace.bankLayout(),
            "pending geometry differs from the original committed cache layout");
    const auto authenticate = [&](const DeepSeekV4AuxiliaryState::ReadBank &bank) -> OriginalBank {
        if (!bank.tensor) return {};
        auto *root = dynamic_cast<TensorBase *>(arena.getTensor(bank.buffer));
        require(root && root == bank.tensor, "write target is not the original cache-declared root");
        return {root, bank.buffer, bank.byteOffset};
    };
    std::vector<Layer> declarations;
    declarations.reserve(static_cast<std::size_t>(layers));
    for (int local = 0; local < layers; ++local)
    {
        const auto read = owner->readLayer(begin + local);
        require(read && read->participantLayer == static_cast<std::size_t>(local), "original target omitted a local bank layer");
        declarations.push_back({.layer = read->layer, .ring = authenticate(read->ring),
            .compKV = authenticate(read->compKV), .compScore = authenticate(read->compScore),
            .compPool = authenticate(read->compPool), .idxKV = authenticate(read->idxKV),
            .idxScore = authenticate(read->idxScore), .idxPool = authenticate(read->idxPool)});
    }
    return std::make_unique<DeepSeekV4VerifierBankPublicationStage>(arena, workspace, declarations, receipt);
}

DeepSeekV4VerifierBankPublicationStage::DeepSeekV4VerifierBankPublicationStage(BufferArena &arena,
    const DeepSeekV4VerifierWorkspace &workspace, std::span<const Layer> original, DeepSeekV4VerifierBankReceipt receipt)
    : IComputeStage(workspace.geometry().device), layout_(workspace.bankLayout()),
      geometry_{layout_.contextLimit(), layout_.rawWindow(), workspace.geometry().maxRows}, receipt_(receipt)
{
    const auto pointers = std::array{receipt.originalFrontier, receipt.executedRows, receipt.acceptedRows};
    require(receipt.owner == device() && original.size() == layout_.layers() && !original.empty() &&
            !isGraphCaptureActive(), "missing original participant, layer order, or cold declaration boundary");
#ifdef HAVE_CUDA
    require(device().is_cpu() || device().is_cuda(), "publication backend is neither CPU nor CUDA");
#else
    require(device().is_cpu(), "CUDA bank publication was not compiled");
#endif
    for (std::size_t i = 0; i < pointers.size(); ++i)
    {
        require(pointers[i] && reinterpret_cast<std::uintptr_t>(pointers[i]) % alignof(std::int32_t) == 0,
                "receipt must use three aligned native INT32 fields");
        for (std::size_t j = 0; j < i; ++j) require(pointers[i] != pointers[j], "receipt fields alias each other");
    }
    std::vector<TensorBase *> roots;
    const auto admit = [&](BufferId id, TensorBase *originalRoot, TensorType type) {
        auto root = arena.getSharedTensor(id);
        require(root && (!originalRoot || root.get() == originalRoot) && root->transferStorageOwner() == root.get() &&
                !root->is_view() && root->native_type() == type && (!device().is_cpu() || root->home_device() == device()),
                "tensor is not the original typed arena root");
        if (std::ranges::find(roots, root.get()) == roots.end()) roots.push_back(root.get());
        return root;
    };
    for (std::size_t b = 0; b < kBankCount; ++b)
    {
        const auto kind = static_cast<Kind>(b);
        const auto extent = layout_.rootBytes(kind);
        if (!extent) continue;
        const auto id = workspace.pending(0, kind).root;
        const auto native = kOriginalSlots[b].type;
        auto pending = admit(id, nullptr, native);
        require(pending->size_bytes() == extent, "pending arena root differs from its admitted byte quote");
        contract_.addInput(id, tensorTypeName(native));
        pendingRoots_[b] = std::move(pending);
    }
    for (std::size_t l = 0; l < original.size(); ++l)
    {
        const auto &layer = original[l];
        require(layer.layer >= 0 && (l == 0 || layer.layer > original[l - 1].layer), "original layers must be ascending and unique");
        for (std::size_t b = 0; b < kBankCount; ++b)
        {
            const auto kind = static_cast<Kind>(b);
            const auto geometry = layout_.view(l, kind);
            if (!geometry.capacityRows) continue;
            const auto &binding = kOriginalSlots[b];
            const auto &bank = layer.*binding.field;
            require(bank.tensor && bank.buffer == binding.buffer && bank.byteOffset % sizeof(std::uint32_t) == 0,
                    "original target bank lost its native interval or identity");
            auto root = admit(bank.buffer, bank.tensor, binding.type);
            const auto rows = static_cast<std::size_t>(layout_.committedRows(l, kind));
            require(rows > 0 && bank.byteOffset <= root->size_bytes() && rows <= (root->size_bytes() - bank.byteOffset) / geometry.rowBytes &&
                    geometry.rowBytes / sizeof(std::uint32_t) <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
                    "original target bank exceeds the admitted root or native stride");
            if (std::ranges::none_of(contract_.inouts, [&](const auto &port) { return port.id == bank.buffer; }))
                contract_.addPreallocatedInOut(bank.buffer, tensorTypeName(binding.type));
            banks_.push_back({l, kind, geometry, std::move(root), bank.byteOffset});
        }
    }
    require(!banks_.empty() && banks_.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max()), "native bank inventory is empty or too large");
    storage_.emplace(device(), roots);
    if (device().is_cpu()) prepareCPU();
}

void DeepSeekV4VerifierBankPublicationStage::requireSeparateReceipt() const
{
    const auto check = [&](const TensorBase &tensor) {
        const auto address = reinterpret_cast<std::uintptr_t>(device().is_cpu() ? tensor.raw_data() : tensor.gpu_data_ptr());
        for (const auto *word : {receipt_.originalFrontier, receipt_.executedRows, receipt_.acceptedRows})
        {
            const auto value = reinterpret_cast<std::uintptr_t>(word);
            require(address && !(value >= address && value - address < tensor.size_bytes()), "controller receipt aliases a physical bank");
        }
    };
    for (const auto &root : pendingRoots_) if (root) check(*root);
    for (const auto &bank : banks_) check(*bank.original);
}

void DeepSeekV4VerifierBankPublicationStage::prepareCPU()
{
    storage_->seal();
    requireSeparateReceipt();
    DeepSeekV4SpeculativeBankPublicationCPU::PendingRoots pending{};
    for (std::size_t b = 0; b < kBankCount; ++b)
        if (const auto &root = pendingRoots_[b])
            pending[b] = {static_cast<const std::byte *>(std::as_const(*root).raw_data()), root->size_bytes()};
    std::vector<DeepSeekV4SpeculativeBankPublicationCPU::OriginalLayer> original(layout_.layers());
    for (const auto &bank : banks_)
    {
        const auto bytes = static_cast<std::size_t>(layout_.committedRows(bank.layer, bank.kind)) * bank.pending.rowBytes;
        auto *base = static_cast<std::byte *>(bank.original->raw_mutable_data());
        original[bank.layer][static_cast<std::size_t>(bank.kind)] = {base + bank.originalOffset, bytes};
    }
    cpu_.emplace(layout_, pending, original);
}

WorkspaceRequirements DeepSeekV4VerifierBankPublicationStage::quoteCUDAWorkspace(const DeepSeekV4SpeculativeBankLayout &layout)
{
    std::size_t count = 0;
    for (std::size_t layer = 0; layer < layout.layers(); ++layer)
        for (std::size_t bank = 0; bank < kBankCount; ++bank)
            if (layout.view(layer, static_cast<Kind>(bank)).capacityRows > 0) ++count;
    require(count > 0 && count <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
            count <= std::numeric_limits<std::size_t>::max() /
                std::max(sizeof(DeepSeekV4VerifierBankDescriptor), sizeof(DeepSeekV4VerifierBankScheduleEntry)),
            "CUDA workspace quote exceeds native descriptor limits");
    using R = WorkspaceExecutionRegime;
    using L = WorkspaceContentLifetime;
    WorkspaceRequirements requirements;
    requirements.buffers.emplace_back(kDescriptors, count * sizeof(DeepSeekV4VerifierBankDescriptor),
        256, true, R::CompactDecodeOnly, L::SerialGraphFamily);
    requirements.buffers.emplace_back(kSchedule, count * sizeof(DeepSeekV4VerifierBankScheduleEntry),
        256, true, R::CompactDecodeOnly, L::ParticipantExecution);
    return requirements;
}

WorkspaceRequirements DeepSeekV4VerifierBankPublicationStage::getWorkspaceRequirements(int, int, int) const
{
    return device().is_cuda() ? quoteCUDAWorkspace(layout_) : WorkspaceRequirements{};
}

void DeepSeekV4VerifierBankPublicationStage::bindWorkspace(DeviceWorkspaceManager *workspace)
{
    require(!descriptor_ || workspace == workspace_, "cannot replace a sealed workspace owner");
    require(!workspace || workspace->device() == device(), "workspace belongs to a foreign participant");
    workspace_ = workspace;
}

void DeepSeekV4VerifierBankPublicationStage::unbindWorkspace()
{
    // A native graph may still retain the addresses. Retirement destroys this
    // immutable stage and its leases instead of allowing an implicit rebind.
    bindWorkspace(nullptr);
}

void DeepSeekV4VerifierBankPublicationStage::prepareCUDA(void *stream)
{
    require(stream && reinterpret_cast<std::uintptr_t>(stream) > 2 && !isGraphCaptureActive() &&
            workspace_ && workspace_->device() == device() && workspace_->id() && workspace_->isAllocated(),
            "CUDA table upload requires exact admitted native workspace and cold stream");
    if (descriptor_) { requireCUDASeal(stream); return; }
    storage_->seal();
    requireSeparateReceipt();
    std::vector<DeepSeekV4VerifierBankDescriptor> entries;
    entries.reserve(banks_.size());
    for (const auto &bank : banks_)
    {
        const auto b = static_cast<std::size_t>(bank.kind);
        const auto *pending = static_cast<const std::byte *>(std::as_const(*pendingRoots_[b]).gpu_data_ptr());
        auto *committed = static_cast<std::byte *>(bank.original->gpu_data_ptr());
        entries.push_back({bank.kind, layout_.ratio(bank.layer), static_cast<int>(bank.pending.rowBytes / sizeof(std::uint32_t)),
            bank.pending.capacityRows, layout_.committedRows(bank.layer, bank.kind),
            reinterpret_cast<const std::uint32_t *>(pending + bank.pending.offsetBytes),
            reinterpret_cast<std::uint32_t *>(committed + bank.originalOffset)});
    }
    validateDeepSeekV4VerifierBankDescriptors(geometry_, entries);
    auto schedule = workspace_->retainBuffer(kSchedule, 0, scheduleBytes());
    PersistentWorkspacePublicationKey key{.word0 = workspace_->id(), .word1 = 1,
        .word2 = entries.size(), .word3 = sizeof(DeepSeekV4VerifierBankDescriptor)};
    key.identity_words.reserve(3 + 7 * entries.size());
    for (const int size : {geometry_.contextLimit, geometry_.rawWindow, geometry_.maxVerifierRows})
        key.identity_words.push_back(static_cast<std::uint64_t>(size));
    for (const auto &entry : entries)
        for (const auto value : {static_cast<std::uint64_t>(entry.bank), static_cast<std::uint64_t>(entry.ratio),
                 static_cast<std::uint64_t>(entry.wordsPerRecord), static_cast<std::uint64_t>(entry.pendingCapacityRows),
                 static_cast<std::uint64_t>(entry.committedCapacityRows), static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(entry.pending)),
                 static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(entry.committed))})
            key.identity_words.push_back(value);
    // One immutable table per admitted serial workspace. A distinct identity
    // must not overwrite live descriptors retained by a sibling graph.
    const auto table = workspace_->getOrCreatePersistentPublication(kDescriptors, key, 1, [&](std::size_t slot) -> std::shared_ptr<void> {
        require(slot == 0, "immutable descriptor acquired a foreign workspace slot");
        const auto *native = workspace_->getPersistentSlotBuffer(kDescriptors, 1, slot, descriptorBytes());
        auto region = workspace_->retainBuffer(kDescriptors, 0, descriptorBytes());
        require(native == region->data(), "immutable descriptor lost the original workspace interval");
        TransferEngine::instance().initializeWorkspaceMetadata(*region, std::as_bytes(std::span{entries}), stream);
        // The registry belongs to the allocation manager. If it retained this
        // lease itself, the manager would diagnose a live external consumer
        // even after every captured graph and stage had been destroyed.
        return std::make_shared<PublishedBankTable>(PublishedBankTable{native});
    });
    require(static_cast<bool>(table), "different bank tables cannot reuse one live workspace");
    auto descriptor = workspace_->retainBuffer(kDescriptors, 0, descriptorBytes());
    require(descriptor->data() == std::static_pointer_cast<PublishedBankTable>(table.publication)->address,
        "immutable descriptor lease does not name its registered interval");
    descriptor_ = std::move(descriptor);
    schedule_ = std::move(schedule);
    workspaceId_ = workspace_->id();
    stream_ = stream;
    requireCUDASeal(stream);
}

void DeepSeekV4VerifierBankPublicationStage::requireCUDASeal(void *stream) const
{
    require(stream && stream == stream_ && workspace_ && workspace_->id() == workspaceId_ && descriptor_ && schedule_ &&
            descriptor_->device() == device() && schedule_->device() == device() &&
            descriptor_->sizeBytes() == descriptorBytes() && schedule_->sizeBytes() == scheduleBytes() &&
            workspace_->getBuffer(kDescriptors) == descriptor_->data() && workspace_->getBuffer(kSchedule) == schedule_->data(),
            "native workspace owner, generation or capture stream changed");
    storage_->validate();
}

bool DeepSeekV4VerifierBankPublicationStage::prepareGraphLaunch(IDeviceContext *context, void *stream)
{
    if (!ensureContext(context, "DeepSeek-V4 verifier bank publication")) return false;
    if (device().is_cuda()) prepareCUDA(stream);
    else require(!stream && cpu_.has_value(), "CPU publication lost its original prepared storage");
    return true;
}

bool DeepSeekV4VerifierBankPublicationStage::execute(IDeviceContext *context)
{
    if (!ensureContext(context, "DeepSeek-V4 verifier bank publication")) return false;
    if (device().is_cpu())
    {
        storage_->validate();
        (void)cpu_->publish(*receipt_.originalFrontier, *receipt_.executedRows, *receipt_.acceptedRows);
        return true;
    }
#ifdef HAVE_CUDA
    const auto execution = gpuExecution();
    const auto stream = execution.nativeStream();
    requireCUDASeal(stream);
    for (const auto &root : pendingRoots_) if (root) execution.requirePreparedInput(root.get());
    for (const auto &bank : banks_) execution.requirePreparedOutput(bank.original.get());
    runCUDADeepSeekV4SpeculativeBankPublish({geometry_, static_cast<int>(banks_.size()),
        static_cast<const DeepSeekV4VerifierBankDescriptor *>(descriptor_->data()),
        static_cast<DeepSeekV4VerifierBankScheduleEntry *>(schedule_->data()),
        receipt_.originalFrontier, receipt_.executedRows, receipt_.acceptedRows}, stream);
    return true;
#else
    throw std::logic_error("CUDA bank publication is not compiled");
#endif
}

bool DeepSeekV4VerifierBankPublicationStage::supportsBackend(ComputeBackendType backend) const
{
    return device().is_cpu() ? backend == ComputeBackendType::CPU : backend == ComputeBackendType::GPU_CUDA;
}

std::uint64_t DeepSeekV4VerifierBankPublicationStage::graphCaptureVariantSignature() const
{
    storage_->validateIfSealed();
    if (descriptor_) requireCUDASeal(stream_);
    std::uint64_t signature = 0x4453504b434d0001ULL;
    const auto mix = [&](std::uint64_t value) { signature = (signature ^ value) * 1099511628211ULL; };
    mix(static_cast<std::uint64_t>(device().type)); mix(device().ordinal);
    mix(geometry_.contextLimit); mix(geometry_.rawWindow); mix(geometry_.maxVerifierRows);
    for (auto *word : {receipt_.originalFrontier, receipt_.executedRows, receipt_.acceptedRows})
        mix(reinterpret_cast<std::uintptr_t>(word));
    for (const auto &bank : banks_)
    {
        const auto kind = static_cast<std::size_t>(bank.kind);
        mix(bank.layer); mix(kind); mix(layout_.ratio(bank.layer));
        mix(reinterpret_cast<std::uintptr_t>(pendingRoots_[kind].get())); mix(bank.pending.offsetBytes);
        mix(bank.pending.capacityRows); mix(bank.pending.rowBytes);
        mix(reinterpret_cast<std::uintptr_t>(bank.original.get())); mix(bank.originalOffset);
    }
    return signature ? signature : 1;
}

StageDumpInfo DeepSeekV4VerifierBankPublicationStage::buildDumpInfoImpl() const
{
    StageDumpInfo dump;
    dump.addScalarInt("admitted_target_banks", static_cast<int>(banks_.size()));
    return dump;
}

std::string appendDeepSeekV4VerifierBankPublication(ComputeGraph &graph,
    std::unique_ptr<DeepSeekV4VerifierBankPublicationStage> stage,
    std::span<const std::string> tentativeEnds, const std::string &decision)
{
    const std::string name = "dspark.target.accepted_banks";
    require(stage && !tentativeEnds.empty() && !graph.getNode(name), "missing producers or duplicate publication in this parent");
    const auto device = stage->device();
    const auto validateEdge = [&](const std::string &edge) {
        const auto *producer = graph.getNode(edge);
        require(producer && producer->device == device, "source of a tentative edge is absent from the participant graph");
    };
    validateEdge(decision);
    for (const auto &edge : tentativeEnds) validateEdge(edge);
    graph.addNode(name, std::move(stage), device);
    graph.addDependency(name, decision);
    for (const auto &edge : tentativeEnds) if (edge != decision) graph.addDependency(name, edge);
    return name;
}
} // namespace llaminar2::deepseek4

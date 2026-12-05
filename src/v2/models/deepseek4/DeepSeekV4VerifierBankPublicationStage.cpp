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

#include "execution/local_execution/graph/ComputeGraph.h"
#include "kernels/IKVCache.h"
#include "memory/BufferArena.h"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <utility>

namespace llaminar2::deepseek4
{
namespace
{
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
    OriginalSlot{&Layer::ring, BufferId::DSV4_RAW_RING, TensorType::INT32},
    OriginalSlot{&Layer::compPool, BufferId::DSV4_COMP_POOL, TensorType::INT32},
    OriginalSlot{&Layer::idxPool, BufferId::DSV4_IDX_POOL, TensorType::INT32},
    OriginalSlot{&Layer::compKV, BufferId::DSV4_COMP_RING_KV, TensorType::FP32},
    OriginalSlot{&Layer::compScore, BufferId::DSV4_COMP_RING_SCORE, TensorType::FP32},
    OriginalSlot{&Layer::idxKV, BufferId::DSV4_IDX_RING_KV, TensorType::FP32},
    OriginalSlot{&Layer::idxScore, BufferId::DSV4_IDX_RING_SCORE, TensorType::FP32},
};
static_assert(kOriginalSlots.size() == static_cast<std::size_t>(Kind::Count));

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
    : IComputeStage(workspace.geometry().device), layout_(workspace.bankLayout()), receipt_(receipt)
{
    const auto pointers = std::array{receipt.originalFrontier, receipt.executedRows, receipt.acceptedRows};
    require(device().is_cpu() && receipt.owner == device() && original.size() == layout_.layers() && !original.empty() &&
            !isGraphCaptureActive(), "missing original participant, layer order, or cold declaration boundary");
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
                !root->is_view() && root->native_type() == type && root->home_device() == device(),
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
    prepareCPU();
}

void DeepSeekV4VerifierBankPublicationStage::requireSeparateReceipt() const
{
    const auto check = [&](const TensorBase &tensor) {
        const auto address = reinterpret_cast<std::uintptr_t>(tensor.raw_data());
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

bool DeepSeekV4VerifierBankPublicationStage::execute(IDeviceContext *context)
{
    if (!ensureContext(context, "DeepSeek-V4 verifier bank publication")) return false;
    storage_->validate();
    (void)cpu_->publish(*receipt_.originalFrontier, *receipt_.executedRows, *receipt_.acceptedRows);
    return true;
}

bool DeepSeekV4VerifierBankPublicationStage::supportsBackend(ComputeBackendType backend) const
{
    return backend == ComputeBackendType::CPU;
}

std::uint64_t DeepSeekV4VerifierBankPublicationStage::graphCaptureVariantSignature() const
{
    storage_->validateIfSealed();
    std::uint64_t signature = 0x4453504b434d0001ULL;
    const auto mix = [&](std::uint64_t value) { signature = (signature ^ value) * 1099511628211ULL; };
    mix(static_cast<std::uint64_t>(device().type)); mix(device().ordinal);
    mix(layout_.contextLimit()); mix(layout_.rawWindow()); mix(layout_.maxVerifierRows());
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

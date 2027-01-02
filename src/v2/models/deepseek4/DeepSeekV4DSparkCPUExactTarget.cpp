/**
 * @file DeepSeekV4DSparkCPUExactTarget.cpp
 * @brief Bind retained exact CPU verifier widths to the ordinary target's native owners.
 */
#include "DeepSeekV4DSparkCPUExactTarget.h"

#include "DeepSeekV4AuxiliaryState.h"
#include "DeepSeekV4BufferId.h"
#include "DeepSeekV4Config.h"
#include "DeepSeekV4DrafterManifest.h"
#include "DeepSeekV4Graph.h"
#include "DeepSeekV4GraphExtension.h"
#include "kernels/IKVCache.h"
#include "loaders/ModelContext.h"
#include "memory/BufferArena.h"
#include "tensors/TensorClasses.h"

#include <stdexcept>
#include <vector>

namespace llaminar2::deepseek4
{
namespace
{
/** @brief Report a broken original binding without selecting another graph. */
void require(bool valid, const char *why)
{
    if (!valid) throw std::invalid_argument(std::string("DeepSeek-V4 CPU exact target: ") + why);
}

/** @brief One arena physical root declaration, reused verbatim by PMA quoting and preparation. */
GraphArenaStorageEntry operand(BufferId role, DeviceId device, std::size_t rows, std::size_t columns, BufferTensorType type)
{
    return {role, {.name = deepseek4::bufferIdName(role), .role = BufferRole::INOUT, .shape = {rows, columns},
                   .tensor_type = type, .device = device}};
}

/** @brief Borrow the original tape's committed bank declarations without casting away read permission. */
void requireOriginalBanks(const BufferArena &arena, const DeepSeekV4AuxiliaryState &state,
    const DeepSeekV4VerifierWorkspace &pending, int layers)
{
    require(state.archiveGeometry().layers.size() == static_cast<std::size_t>(layers) &&
        pending.bankLayout().layers() == static_cast<std::size_t>(layers) && state.device() == pending.geometry().device &&
        state.archiveGeometry().contextTokens == pending.bankLayout().contextLimit() &&
        state.archiveGeometry().window == pending.bankLayout().rawWindow(), "cache does not own the original target geometry");
    for (int l = 0; l < layers; ++l)
    {
        const auto layer = state.readLayer(l);
        require(layer && layer->participantLayer == static_cast<std::size_t>(l) &&
            state.archiveGeometry().layers[l].ratio == pending.bankLayout().ratio(l), "foreign cache layer order or compressor ratio");
        for (const auto &bank : {layer->ring, layer->compPool, layer->idxPool, layer->compKV,
                 layer->compScore, layer->idxKV, layer->idxScore})
            require(!bank.tensor || (isValidBufferId(bank.buffer) && arena.getTensor(bank.buffer) == bank.tensor),
                "committed cache bank is not in the original target arena");
    }
}
} // namespace

DSparkCPUExactTargetStorage::DSparkCPUExactTargetStorage(const DeepSeekV4DrafterManifest &manifest,
    const DeepSeekV4Config &target, DeviceId device, int contextLimit, int maxRows)
{
    require(device.is_cpu() && device.is_valid() && maxRows > 0 && maxRows - 1 <= manifest.proposalLimit() &&
        maxRows <= manifest.window() && maxRows <= contextLimit && contextLimit <= manifest.contextLimit() &&
        target.hidden() == manifest.hidden() && target.vocab() == manifest.block().vocab &&
        !manifest.targetLayers().empty() && manifest.targetLayers().back() < target.layers(),
        "retained CPU widths or target geometry differ from the original pair");
    pending_ = std::make_shared<const DeepSeekV4VerifierWorkspace>(deepSeekV4ArchiveGeometry(target, contextLimit),
        DeepSeekV4VerifierWorkspaceGeometry{device, maxRows, target.heads(), target.headDim(), target.indexerTopK()});
    using B = BufferId;
    using T = BufferTensorType;
    operands_ = {operand(B::MTP_VERIFIER_INPUT_TOKENS, device, 1, maxRows, T::INT32),
        operand(B::MTP_VERIFIER_POSITION_IDS, device, 1, maxRows, T::INT32),
        operand(B::ALL_POSITION_LOGITS, device, maxRows, target.vocab(), T::FP32)};
}

void DSparkCPUExactTargetStorage::requireMaterialized(const BufferArena &arena) const
{
    require(arena.isAllocated(), "arena has not materialized its admitted physical roots");
    std::vector<const TensorBase *> owners(kCoreBufferCount + deepseek4::kModelBufferCount, nullptr);
    const auto check = [&](const GraphArenaStorageEntry &entry) {
        const std::size_t slot = bufferIdSlotIndex(entry.id);
        const auto *root = dynamic_cast<const TensorBase *>(arena.getTensor(entry.id));
        const auto type = entry.descriptor.tensor_type == BufferTensorType::INT32 ? TensorType::INT32 : TensorType::FP32;
        require(slot < owners.size() && root && root->transferStorageOwner() == root && !root->is_view() && !root->isMapped() &&
            root->raw_data() && root->home_device() == entry.descriptor.device && root->native_type() == type &&
            root->shape() == entry.descriptor.shape,
            "verifier root does not match the admitted native shape and owner");
        require(owners[slot] == nullptr, "verifier physical roots may not alias");
        for (const TensorBase *other : owners)
            require(!other || (other != root && other->raw_data() != root->raw_data()),
                "verifier physical roots may not alias");
        owners[slot] = root;
    };
    for (const auto &entry : operands_) check(entry);
    for (const auto &entry : pending_->entries()) check(entry);
}

DSparkCPUExactTargetFamily::DSparkCPUExactTargetFamily(const DeepSeekV4Graph &original, IKVCache &cache,
    const DSparkCPUExactTargetStorage &storage)
    : cache_(cache)
{
    const auto &active = original.core_.config();
    const auto device = active.default_device;
    const auto *capture = std::get_if<DeepSeekV4Graph::CaptureManifest>(&original.cpu_capture_);
    const auto *state = dynamic_cast<const DeepSeekV4AuxiliaryState *>(cache.auxiliaryState());
    const auto &pending = storage.pending();
    const auto &active_ext = deepseek4::graphExtensionOrDefault(active);
    require(device.is_cpu() && original.core_.arena() && original.core_.preparedWeightStore() && original.core_.modelContext() &&
        original.core_.weightBindings().get_layer_weights && capture && *capture && state && &state->cache() == &cache &&
        active.n_layers == active_ext.config->layers() && !active_ext.verifier && !active.grouped_mtp_verifier &&
        !active.compute_all_position_logits && device == pending->geometry().device &&
        active.max_seq_len == pending->bankLayout().contextLimit(),
        "requires its prepared paired target, exact cache and admitted activation rows");
    auto &arena = *original.core_.arena();
    storage.requireMaterialized(arena);
    require(arena.getRows(BufferId::HIDDEN_STATE) >= static_cast<std::size_t>(pending->geometry().maxRows),
        "original target trunk cannot cover the retained widths");
    requireOriginalBanks(arena, *state, *pending, active.n_layers);
    auto grouped = active;
    grouped.grouped_mtp_verifier = true;
    grouped.compute_all_position_logits = true;
    deepseek4::updateGraphExtension(grouped, [&](deepseek4::DeepSeekV4GraphExtension &ext) {
        ext.verifier = pending;
    });
    verifier_ = std::make_unique<DeepSeekV4Graph>(grouped, original.core_.mpiContext());
    verifier_->setModelContext(original.core_.modelContext());
    verifier_->setWeightBindings(original.core_.weightBindings());
    verifier_->setPreparedWeightStore(original.core_.preparedWeightStore());
    verifier_->setArena(&arena);
    auto buffers = original.core_.buffers();
    buffers.logits = dynamic_cast<TensorBase *>(arena.getTensor(BufferId::ALL_POSITION_LOGITS));
    verifier_->setBuffers(buffers);
    manifest_ = *capture;
    if (const auto *table = original.core_.weightBindings().embedding_table) embedding_ = table->tensor;
    verifier_->sealCPUTargetCapture(manifest_);

    const auto input = [&](BufferId id) { return dynamic_cast<const INT32Tensor &>(*arena.getTensor(id)).typed_data(); };
    const auto *tokens = input(BufferId::MTP_VERIFIER_INPUT_TOKENS);
    const auto *positions = input(BufferId::MTP_VERIFIER_POSITION_IDS);
    const int widths = pending->geometry().maxRows;
    leaves_.reserve(widths);
    for (int width = 1; width <= widths; ++width)
    {
        ForwardInput f;
        f.device = device;
        f.kv_cache = &cache;
        f.execution_phase = ForwardExecutionPhase::Decode;
        f.execution_role = ForwardExecutionRole::GroupedMTPVerifier;
        f.seq_len = width;
        f.token_ids = tokens;
        f.position_ids = positions;
        ForwardOutput out;
        leaves_.push_back(verifier_->buildForwardGraph(f, out));
    }
}

DSparkCPUExactTargetFamily::~DSparkCPUExactTargetFamily() = default;

ComputeGraph &DSparkCPUExactTargetFamily::leaf(int rows)
{
    require(rows > 0 && static_cast<std::size_t>(rows) <= leaves_.size(), "live width is not admitted");
    return leaves_[static_cast<std::size_t>(rows - 1)];
}
} // namespace llaminar2::deepseek4

/**
 * @file DeepSeekV4DSparkCPUAcceptedState.cpp
 * @brief Publish the accepted target prefix and corresponding prepared draft state before advancing a CPU frontier.
 */
#include "DeepSeekV4DSparkCPUAcceptedState.h"
#include "DeepSeekV4BufferId.h"

#include "DeepSeekV4DSparkCommittedContextGraph.h"
#include "DeepSeekV4NextNCPUGraph.h"
#include "DeepSeekV4Graph.h"
#include "DeepSeekV4GraphExtension.h"
#include "execution/local_execution/device/WorkspaceAllocator.h"
#include "execution/local_execution/graph/DeviceGraphExecutor.h"
#include "memory/BufferArena.h"
#include "tensors/TensorClasses.h"

#include <stdexcept>

namespace llaminar2::deepseek4
{
namespace
{
/** @brief Report a broken receipt without entering either state writer. */
void require(bool valid, const char *why)
{
    if (!valid) throw std::invalid_argument(std::string("DeepSeek-V4 CPU accepted state: ") + why);
}
} // namespace

std::vector<GraphArenaStorageEntry> makeCPUPairedContextWorkspace(
    const DeepSeekV4DrafterManifest &manifest, DeviceId device)
{
    if (manifest.method() == DrafterMethod::LearnedNextN) return makeNextNCPUContextWorkspace(manifest, device);
    auto scratch = makeDSparkCommittedContextWorkspace(manifest, device);
    const auto ringBytes = manifest.contextLayout().ringBytes();
    require(ringBytes > 0 && ringBytes % sizeof(std::int32_t) == 0, "original packed draft ring is not word-aligned");
    constexpr auto ring = deepseek4::DSPARK_RING;
    return {std::move(scratch[0]), std::move(scratch[1]), std::move(scratch[2]),
        GraphArenaStorageEntry{ring, {.name = deepseek4::bufferIdName(ring), .role = BufferRole::INOUT,
            .shape = {1, ringBytes / sizeof(std::int32_t)}, .tensor_type = BufferTensorType::INT32, .device = device}}};
}

DSparkCPUAcceptedState::DSparkCPUAcceptedState(const DSparkCPUExactTargetFamily &target,
    DeepSeekV4VerifierBankReceipt receipt, std::shared_ptr<const DeepSeekV4PreparedDrafter> sidecar)
    : arena_(*target.verifier_->arena()), receipt_(receipt), contextLimit_(target.verifier_->config().max_seq_len)
{
    const auto &pending = *deepseek4::graphExtensionOrDefault(target.verifier_->config()).verifier;
    const int widths = pending.geometry().maxRows;
    const auto device = receipt.owner;
    require(sidecar && device.is_cpu() && sidecar->device() == device && pending.geometry().device == device &&
        &sidecar->manifest() == target.manifest_.get(), "draft and target do not share the original admitted participant and pair");
    auto bank = DeepSeekV4VerifierBankPublicationStage::fromOriginalCache(arena_, pending, target.cache_, receipt_);
    const auto operand = [&](BufferId id) -> TensorBase & {
        auto *root = dynamic_cast<TensorBase *>(arena_.getTensor(id));
        require(root && root->transferStorageOwner() == root && root->home_device() == device && root->raw_data(),
            "required capture, position or packed context root is missing");
        const auto start = reinterpret_cast<std::uintptr_t>(root->raw_data());
        for (const auto *word : {receipt.originalFrontier, receipt.executedRows, receipt.acceptedRows})
        {
            const auto address = reinterpret_cast<std::uintptr_t>(word);
            require(address < start || address - start >= root->size_bytes(), "controller receipt aliases a draft operand");
        }
        return *root;
    };
    using B = BufferId;
    auto &positions = operand(B::MTP_VERIFIER_POSITION_IDS);
    positions_ = &dynamic_cast<const INT32Tensor &>(positions);
    const auto expected = makeCPUPairedContextWorkspace(sidecar->manifest(), device);
    for (const auto &entry : expected)
        require(operand(entry.id).shape() == entry.descriptor.shape,
            "capture or ring geometry differs from the original paired context quote");
    banks_.addNode("dspark.target.accepted_banks", std::move(bank), device);
    banks_.setTerminalNode("dspark.target.accepted_banks");
    contextByRows_.resize(widths);
    if (sidecar->manifest().method() == DrafterMethod::LearnedNextN)
    {
        require(target.embedding_, "NextN context needs the target's token embedding");
        const auto &tokens = dynamic_cast<const INT32Tensor &>(operand(B::MTP_VERIFIER_INPUT_TOKENS));
        for (int rows = 1; rows <= widths; ++rows)
        {
            auto &leaf = contextByRows_[static_cast<std::size_t>(rows - 1)];
            leaf.setTerminalNode(appendNextNCPUCommittedContext(leaf, std::nullopt, "nextn.accepted_context", sidecar,
                *target.embedding_, {tokens.typed_data(), positions_->typed_data(), rows}, arena_));
        }
        return;
    }
    const DSparkContextAppendArena contextOperands{
        {operand(deepseek4::DSPARK_CONTEXT_CAPTURE), deepseek4::DSPARK_CONTEXT_CAPTURE},
        {operand(deepseek4::DSPARK_CONTEXT_PROJECTED), deepseek4::DSPARK_CONTEXT_PROJECTED},
        {operand(deepseek4::DSPARK_CONTEXT_LATENT), deepseek4::DSPARK_CONTEXT_LATENT},
        {positions, B::MTP_VERIFIER_POSITION_IDS},
        {operand(deepseek4::DSPARK_RING), deepseek4::DSPARK_RING}};
    for (int rows = 1; rows <= widths; ++rows)
    {
        auto &leaf = contextByRows_[static_cast<std::size_t>(rows - 1)];
        leaf.setTerminalNode(DSparkCPUCommittedContextGraph::append(leaf, std::nullopt, "dspark.accepted_context",
            sidecar, rows, contextOperands));
    }
}

void DSparkCPUAcceptedState::appendWorkspaceParticipants(std::vector<WorkspaceGraphParticipant> &family) const
{
    using W = WorkspaceGraphParticipantRole;
    family.push_back({.graph = &banks_, .role = W::GroupedVerifier});
    for (const auto &leaf : contextByRows_) family.push_back({.graph = &leaf, .role = W::Prefill});
}

void DSparkCPUAcceptedState::publish(DeviceGraphExecutor &executor, IDeviceContext &context)
{
    require(executor.arena() == &arena_ && context.deviceId() == receipt_.owner &&
        arena_.getTensor(BufferId::MTP_VERIFIER_POSITION_IDS) == positions_, "executor or positions are not from the bound original participant");
    const int old = *receipt_.originalFrontier, evaluated = *receipt_.executedRows, accepted = *receipt_.acceptedRows;
    require(old >= 0 && old <= contextLimit_ && evaluated >= 0 && evaluated <= static_cast<int>(contextByRows_.size()) &&
        evaluated <= contextLimit_ - old && accepted >= 0 && accepted <= evaluated,
        "decision does not refer to an admitted evaluated extent and accepted prefix");
    if (!accepted) return; // EOS/empty state has no positive accepted work on either owner.
    const auto *positions = positions_->typed_data();
    require(positions, "original verifier position storage was retired");
    for (int row = 0; row < accepted; ++row)
        require(positions[row] == old + row, "accepted draft rows do not match the target's original frontier");
    // CPU execution returns on completion. Both original writers are joined
    // before return, and neither writes the controller frontier or response.
    if (!executor.execute(contextByRows_[static_cast<std::size_t>(accepted - 1)], &context) ||
        !executor.execute(banks_, &context))
        throw std::runtime_error("DeepSeek-V4 CPU accepted state publication did not complete");
}
} // namespace llaminar2::deepseek4

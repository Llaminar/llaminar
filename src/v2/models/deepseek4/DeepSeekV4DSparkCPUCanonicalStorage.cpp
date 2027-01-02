/**
 * @file DeepSeekV4DSparkCPUCanonicalStorage.cpp
 * @brief Prepare one PMA-owned inventory for all native CPU DSpark operands without a second live ledger.
 */
#include "DeepSeekV4DSparkCPUCanonicalStorage.h"

#include "DeepSeekV4BufferId.h"
#include "DeepSeekV4Config.h"
#include "DeepSeekV4NextNCPUGraph.h"
#include "memory/BufferArena.h"
#include "memory/CPUTensorStorageDeclaration.h"
#include "tensors/TensorClasses.h"

#include <algorithm>
#include <limits>
#include <vector>

namespace llaminar2::deepseek4
{
namespace
{
using B = BufferId;
constexpr auto owner = PhysicalMemoryOwner::ActivationArena;

/** @brief Report a wrong original owner or unmaterialized native declaration. */
void require(bool valid, const char *why)
{
    if (!valid) throw std::invalid_argument(std::string("DeepSeek-V4 CPU canonical storage: ") + why);
}

/** @return Borrow the physical INT32 root checked by cold binding. */
std::span<std::int32_t> ints(BufferArena &arena, B id)
{
    auto &tensor = dynamic_cast<INT32Tensor &>(*arena.getTensor(id));
    return {tensor.mutable_typed_data(), tensor.numel()};
}

/** @return Borrow the physical FP32 root checked by cold binding. */
std::span<float> floats(BufferArena &arena, B id)
{
    auto &tensor = dynamic_cast<FP32Tensor &>(*arena.getTensor(id));
    return {tensor.mutable_typed_data(), tensor.numel()};
}
} // namespace

DSparkCPUCanonicalStorage::DSparkCPUCanonicalStorage(const DeepSeekV4DrafterManifest &manifest,
    const DeepSeekV4Config &target, DeviceId device, int contextLimit, int maxRows, int proposalSupport, int targetSupport)
    : target_(manifest, target, device, contextLimit, maxRows), device_(device), contextLimit_(contextLimit),
      maxRows_(maxRows), vocab_(target.vocab()), proposalSupport_(proposalSupport), targetSupport_(targetSupport),
      transaction_(1, owner, device), comparisons_(static_cast<std::size_t>(maxRows_ - 1), owner, device,
          CPUStoragePlacement::local(), CPUStorageInitialization::Uninitialized)
{
    require(targetSupport_ > 0 && targetSupport_ <= vocab_ && targetSupport_ <= sampling_math::kMaxTopK,
        "target compact capacity is outside its original vocabulary");
    const auto append = [&](const auto &inventory) {
        for (const auto &entry : inventory)
        {
            require(!std::ranges::any_of(entries_, [&](const auto &known) { return entry.id == known.id; }),
                "declared arena roles must never duplicate another physical root");
            entries_.push_back(entry);
        }
    };
    append(target_.operands());
    append(target_.pending()->entries());
    append(makeCPUPairedContextWorkspace(manifest, device));
    append(makeDSparkCPUDraftAttentionWorkspace(manifest, device));
    append(makeDSparkCPUDraftFFNWorkspace(manifest, device));
    if (manifest.method() == DrafterMethod::LearnedNextN)
        append(makeNextNCPUProposalWorkspace(manifest, device, std::max(1, maxRows_ - 1), proposalSupport_));
    else append(makeDSparkCPUProposalWorkspace(manifest, device, proposalSupport_));
    const auto operand = [&](B id, std::size_t rows, std::size_t columns, BufferTensorType type) -> GraphArenaStorageEntry {
        return {id, {.name = deepseek4::bufferIdName(id), .role = BufferRole::INOUT, .shape = {rows, columns},
                    .tensor_type = type, .device = device_}};
    };
    using T = BufferTensorType;
    append(std::array{operand(B::MTP_CONDITION_TOKEN, 1, 1, T::INT32),
        operand(B::MTP_GENERATION_CONTROL, 1, sampling_math::kDeviceGenerationControlCount, T::INT32),
        operand(B::MTP_GENERATION_RESPONSE_TOKENS, 1, contextLimit_, T::INT32),
        operand(B::STOCHASTIC_TARGET_TOKEN_IDS, maxRows_, targetSupport_, T::INT32),
        operand(B::STOCHASTIC_TARGET_PROBS, maxRows_, targetSupport_, T::FP32),
        operand(B::STOCHASTIC_TOPK_PARTIAL_VALS, 1, 2 * targetSupport_, T::FP32)});
}

std::size_t DSparkCPUCanonicalStorage::activationBytes() const
{
    std::size_t sum = 0;
    const auto add = [&](std::size_t bytes) {
        if (bytes > std::numeric_limits<std::size_t>::max() - sum)
            throw std::overflow_error("DeepSeek-V4 CPU canonical activation quote overflows");
        sum += bytes;
    };
    for (const auto &entry : entries_) add(CPUTensorStorageDeclaration::fromDescriptor(entry.descriptor, owner).physicalBytes());
    add(transaction_.physicalBytes());
    add(comparisons_.physicalBytes());
    return sum;
}

void DSparkCPUCanonicalStorage::registerIn(BufferArena &arena) const
{
    require(!arena.isAllocated() && !std::ranges::any_of(entries_, [&](const auto &entry) { return arena.isRegistered(entry.id); }),
        "paired inventory overlaps an existing or already materialized arena declaration");
    for (const auto &entry : entries_)
        if (!arena.registerBuffer(entry.id, entry.descriptor))
            throw std::logic_error("DeepSeek-V4 CPU canonical arena registration failed: " + entry.descriptor.name);
}

DSparkCPUCanonicalBinding DSparkCPUCanonicalStorage::bind(BufferArena &arena, std::shared_ptr<PhysicalMemoryAuthority> memory) const
{
    require(memory && arena.usesPhysicalMemoryAuthority(*memory) && arena.isAllocated(),
        "controls must share the materialized arena's exact PMA");
    std::vector<const void *> physical;
    physical.reserve(entries_.size());
    for (const auto &entry : entries_)
    {
        const auto *tensor = dynamic_cast<const TensorBase *>(arena.getTensor(entry.id));
        const auto type = entry.descriptor.tensor_type == BufferTensorType::INT32 ? TensorType::INT32 : TensorType::FP32;
        require(tensor && !tensor->isMapped() && !tensor->is_view() && tensor->transferStorageOwner() == tensor &&
            tensor->home_device() == device_ && tensor->raw_data() && tensor->native_type() == type &&
            tensor->shape() == entry.descriptor.shape && tensor->size_bytes() == entry.descriptor.sizeBytes(),
            "required native physical operand differs from the admitted declaration");
        require(std::find(physical.begin(), physical.end(), tensor->raw_data()) == physical.end(),
            "physical arena roots may not alias");
        physical.push_back(tensor->raw_data());
    }
    auto transaction = transaction_.allocate(memory);
    auto comparisons = comparisons_.allocate(std::move(memory));
    return DSparkCPUCanonicalBinding(arena, std::move(transaction), std::move(comparisons), maxRows_, contextLimit_, vocab_, proposalSupport_);
}

DSparkCPUCanonicalBinding::DSparkCPUCanonicalBinding(BufferArena &arena, AlignedVector<DSparkCPUTransactionWords> transaction,
    AlignedVector<DSparkVerificationRow> comparisons, int width, int context, int vocab, int proposalSupport)
    : transaction_(std::move(transaction)), comparisons_(std::move(comparisons)),
      views_{.transaction = transaction_[0], .response = {ints(arena, B::MTP_GENERATION_CONTROL).data(),
          ints(arena, B::MTP_GENERATION_RESPONSE_TOKENS).data(), ints(arena, B::MTP_CONDITION_TOKEN).data(), context, vocab},
        .targetInput = {ints(arena, deepseek4::DSPARK_PROPOSALS).data(), ints(arena, B::MTP_VERIFIER_INPUT_TOKENS).data(),
          ints(arena, B::MTP_VERIFIER_POSITION_IDS).data(), width}, .logits = floats(arena, B::ALL_POSITION_LOGITS),
        .confidence = floats(arena, deepseek4::DSPARK_CONFIDENCE).data(),
        .draft = {ints(arena, deepseek4::DSPARK_SUPPORT), floats(arena, deepseek4::DSPARK_PROBABILITY), proposalSupport},
        .targetIds = ints(arena, B::STOCHASTIC_TARGET_TOKEN_IDS), .targetMass = floats(arena, B::STOCHASTIC_TARGET_PROBS),
        .targetScratch = floats(arena, B::STOCHASTIC_TOPK_PARTIAL_VALS), .comparisons = {comparisons_.data(), comparisons_.size()}}
{}
} // namespace llaminar2::deepseek4

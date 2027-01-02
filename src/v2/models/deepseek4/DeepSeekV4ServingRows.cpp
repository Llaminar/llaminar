/**
 * @file DeepSeekV4ServingRows.cpp
 * @brief The inventory of the grouped verifier rows, without what only speculation needs.
 */
#include "models/deepseek4/DeepSeekV4ServingRows.h"

#include "kernels/common/ServingStepRules.h"
#include "kernels/deepseek4/DeepSeekV4RowsFlow.h"
#include "models/deepseek4/DeepSeekV4TensorParallelGeometry.h"

#include <algorithm>
#include <stdexcept>

namespace llaminar2::deepseek4
{
std::shared_ptr<const DeepSeekV4ServingRows> DeepSeekV4ServingRows::declare(const DeepSeekV4MemoryGeometry &model, const Request &request)
{
    const auto require = [](bool ok, const char *why) {
        if (!ok) throw std::invalid_argument(std::string("DeepSeek-V4 serving rows: ") + why);
    };
    require(request.device.is_cuda() && request.context > 0 && request.vocabulary > 0, "they need a CUDA card, a context and a vocabulary");
    require(request.rows > 0 && request.rows <= static_cast<int>(serving_step::kMaxBodyRows), "one launch does not take that many rows");
    require(request.cards >= 1 && request.vocabulary % request.cards == 0, "they need equal shards across one or more cards");
    // The decode dataflow folds all experts of a row on the card. With CPU experts the rows use the exact verifier kernels instead.
    const bool decodeRows = request.cards > 1 && !request.cpu_experts && requiresGroupedRoutedPrefillWorkspace(request.arithmetic);
    require(request.cards == 1 || decodeRows || request.cpu_experts, "multi-card serving rows require the grouped BF16 decode dataflow or CPU experts");
    const auto partition = DeepSeekV4TensorParallelGeometry::partition(model, request.cards);
    const int heads = partition.shard(0).head_count;
    for (int card = 1; card < request.cards; ++card) require(partition.shard(card).head_count == heads, "the cards have different numbers of heads");

    // The planner's archive has the layers sorted by kind. A layer of the graph looks for its own place, so here they stand in the order of the model.
    auto banks = deepSeekV4ArchiveGeometry(model.withIndexerStorage(indexerStorage(request.arithmetic)), request.context);
    decltype(banks.layers) ordered;
    for (const auto ratio : model.compress_ratios)
        ordered.push_back(*std::ranges::find_if(banks.layers, [&](const auto &layer) { return layer.ratio == static_cast<int>(ratio); }));
    require(ordered.size() == banks.layers.size(), "the model has no complete list of its layers");
    banks.layers = std::move(ordered);

    auto rows = std::shared_ptr<DeepSeekV4ServingRows>(new DeepSeekV4ServingRows);
    rows->workspace_ = std::make_shared<const DeepSeekV4VerifierWorkspace>(banks, DeepSeekV4VerifierWorkspaceGeometry{
        request.device, request.rows, heads, static_cast<int>(model.head_dim), static_cast<int>(model.index_topk), decodeRows, !decodeRows});
    rows->entries_.assign(rows->workspace_->entries().begin(), rows->workspace_->entries().end());
    if (request.cards > 1)
        rows->entries_.push_back({BufferId::ALL_POSITION_LOGITS_LOCAL, {.name = "serving_logits_local", .role = BufferRole::SCRATCH,
            .shape = {static_cast<std::size_t>(request.rows), static_cast<std::size_t>(request.vocabulary / request.cards)},
            .tensor_type = BufferTensorType::FP32, .device = request.device}});
    for (const auto &entry : rows->entries_) rows->bytes_ += entry.descriptor.sizeBytes();
    return rows;
}
} // namespace llaminar2::deepseek4

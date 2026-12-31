/**
 * @file PooledSparseAttentionStage.cpp
 * @brief Selected attention of a CPU serving step, over the pages of its requests.
 */
#include "PooledSparseAttentionStage.h"

#include "../PooledKVBlockForward.h"
#include "kernels/common/KVHadamardQ81Contract.h"
#include "kernels/cpu/attention/CPUQwenSparsePages.h"
#include "kernels/kvcache/KVStorageLayout.h"
#include "tensors/BlockStructures.h"
#include "tensors/Tensors.h"

#include <stdexcept>

namespace llaminar2
{
namespace
{
using namespace qwen4exp;

/** @brief Describe K and V of one layer in the first page of a request to the sparse kernels. */
QwenSparseKV describe(const PooledKVBlockForward &seat, PhysicalPagePool::FrameSection section, const CPUPagedRows &rows,
    const attention::AttentionKeyCachePolicy &policy)
{
    const auto layout = KVNativeStorageLayout::forCPUPages(seat.format(), seat.kvHeads(), seat.headDim()).page();
    const auto bank = [&](std::size_t offset, std::size_t bytes) {
        QwenSparseNativeBank result;
        result.data = rows(0) + offset;
        result.head_stride_bytes = bytes / static_cast<std::size_t>(seat.kvHeads());
        result.token_stride_bytes = layout.rowBytes();
        return result;
    };
    QwenSparseKV kv{.keys = bank(0, layout.key_bytes), .values = bank(layout.key_bytes, layout.value_bytes), .key_policy = policy};
    switch (seat.format())
    {
    case KVStorageFormat::FP32: kv.keys.codec = kv.values.codec = TensorType::FP32; break;
    case KVStorageFormat::FP16: kv.keys.codec = kv.values.codec = TensorType::FP16; break;
    case KVStorageFormat::Q16_1:
        kv.keys.codec = kv.values.codec = TensorType::Q16_1;
        kv.keys.q16_block_size = kv.values.q16_block_size =
            static_cast<int>(q16_block_size_elements(Q16KVBlockLayout::forHead(seat.headDim()).blockSize()));
        break;
    case KVStorageFormat::Q8_1:
        kv.keys.codec = TensorType::AQ8;
        kv.keys.anchor = seat.keyBasis(section);
        kv.values.codec = TensorType::Q8_1;
        kv.values.q81_hadamard_basis = kv_hadamard::resolveKVHadamardValueBasis(seat.headDim());
        break;
    default: throw std::invalid_argument("Sparse attention pages hold fp32, fp16, q16_1 or q8_1");
    }
    return kv;
}

/** @return FP32 elements from @p row on, checked against the extent of the tensor. */
template <class Tensor>
auto *rowsFrom(Tensor *tensor, std::size_t row, std::size_t rows, std::size_t width)
{
    if (tensor->numel() / width < row + rows)
        throw std::invalid_argument("Pooled sparse attention needs a tensor with every row of the step");
    if constexpr (std::is_const_v<Tensor>) return tensor->fp32_data() + row * width;
    else return tensor->mutable_fp32_data() + row * width;
}
} // namespace

PooledSparseAttentionStage::PooledSparseAttentionStage(Params params)
    : IComputeStage(params.device_id), params_(std::move(params))
{
    const auto &p = params_;
    const auto complete = [](const Request &request) {
        return request.seat && request.partial_keys && request.seat->headDim() == QwenSparseHeadDim &&
            request.seat->kvHeads() == QwenSparseKVHeads;
    };
    if (!p.device_id.is_cpu() || p.requests.empty() || p.rows <= 0 || p.rows % static_cast<int>(p.requests.size()) ||
        p.section < 0 || p.query_heads != QwenSparseQueryHeads || p.key_policy.transformsOnRead() || !p.query ||
        !p.index_keys || !p.output || !p.selected || !p.selected_count || !p.query_norm || !p.key_norm ||
        !std::ranges::all_of(p.requests, complete))
        throw std::invalid_argument("Pooled sparse attention needs complete CPU operands and the seats of its requests");
    frequencies_ = makeQwenSparsePowerFrequencies(p.rope_theta, 64);
}

void PooledSparseAttentionStage::attend(const Request &request, std::size_t first_row, int rows) const
{
    const auto &p = params_;
    auto &seat = *request.seat;
    const PhysicalPagePool::FrameSection kv_section{static_cast<std::size_t>(p.section)};
    const PhysicalPagePool::FrameSection index_section{kv_section.index + 1};
    const auto count = static_cast<std::size_t>(rows);
    const QwenSparseReplay replay{.prefix_tokens = seat.position(), .live_rows = rows};
    // The queries of a request that still sees all its tokens are not used.
    const bool ranks = replay.prefix_tokens + rows > QwenSparseFirstRankingLogicalRow;
    if (ranks && (!p.index_query || !p.prepared_query || !p.scores))
        throw std::logic_error("Sparse attention that ranks pools needs its query projection");
    auto *selected = reinterpret_cast<std::int32_t *>(p.selected->raw_mutable_data()) + first_row * QwenSparseSelected;
    auto *selected_count = reinterpret_cast<std::int32_t *>(p.selected_count->raw_mutable_data()) + first_row;

    const QwenSparseIndexer indexer{
        .replay = &replay,
        .query = ranks ? rowsFrom(p.index_query, first_row, count, QwenSparseIndexHeads * QwenSparseIndexDim) : nullptr,
        .raw_keys = rowsFrom(p.index_keys, first_row, count, QwenSparseIndexDim),
        .partial_keys = request.partial_keys,
        .query_norm = ranks ? p.query_norm->fp32_data() : nullptr,
        .key_norm = p.key_norm->fp32_data(),
        .prepared_query = ranks ? rowsFrom(p.prepared_query, first_row, count, QwenSparseIndexHeads * QwenSparseIndexDim) : nullptr,
        .scores = ranks ? rowsFrom(p.scores, first_row, count, p.scores->cols()) : nullptr,
        .selected = selected,
        .selected_count = selected_count,
        .row_capacity = rows,
        .token_capacity = p.token_capacity,
        .block_capacity = (p.token_capacity + QwenSparsePool - 1) / QwenSparsePool,
        .position_capacity = p.position_capacity,
        .norm_epsilon = p.norm_epsilon,
        .rotary_source = QwenSparseRotarySource::AnalyticTheta,
        .rope_theta = p.rope_theta,
        .inverse_frequencies = frequencies_,
        .query_demand = ranks ? QwenSparseQueryDemand::AllLive : QwenSparseQueryDemand::ProvenNoRanking,
    };
    cpuQwenSparseIndexer(indexer, seat.openRows(index_section));
    seat.completeRows(index_section);

    const auto kv_rows = seat.readRows(kv_section);
    const auto layout = KVNativeStorageLayout::forCPUPages(seat.format(), seat.kvHeads(), seat.headDim()).page();
    const auto width = static_cast<std::size_t>(p.query_heads) * QwenSparseHeadDim;
    cpuQwenSparseAttention({
            .replay = &replay,
            .query = rowsFrom(p.query, first_row, count, width),
            .kv = describe(seat, kv_section, kv_rows, p.key_policy),
            .selected = selected,
            .selected_count = selected_count,
            .output = rowsFrom(p.output, first_row, count, width),
            .row_capacity = rows,
            .token_capacity = p.token_capacity,
            .query_heads = p.query_heads,
            .kv_heads = seat.kvHeads(),
            .kv_rotation = p.kv_rotation,
        }, kv_rows.part(0, layout.key_bytes), kv_rows.part(layout.key_bytes, layout.value_bytes));

    if (!p.keeps_partial) return;
    cpuQwenSparseCommitPartial({.replay = &replay, .prior_partial = request.partial_keys, .raw_keys = indexer.raw_keys,
        .acceptance = AcceptedRequestPrefixes::counted(DeviceRequestRowRanges::deviceCounted(1, rows, &replay.live_rows),
            &replay.live_rows),
        .partial_keys = request.partial_keys});
}

bool PooledSparseAttentionStage::execute(IDeviceContext *)
{
    const auto rows = params_.rows / static_cast<int>(params_.requests.size());
    std::size_t first = 0;
    for (const auto &request : params_.requests)
    {
        attend(request, first, rows);
        first += static_cast<std::size_t>(rows);
    }
    return true;
}

StageDumpInfo PooledSparseAttentionStage::buildDumpInfoImpl() const
{
    StageDumpInfo info;
    info.addInput("query", params_.query, static_cast<std::size_t>(params_.rows), params_.query->cols());
    info.addInput("index_keys", params_.index_keys, static_cast<std::size_t>(params_.rows), params_.index_keys->cols());
    info.addOutput("output", params_.output, static_cast<std::size_t>(params_.rows), params_.output->cols());
    info.addScalarInt("section", params_.section);
    info.addScalarInt("requests", static_cast<int>(params_.requests.size()));
    return info;
}
} // namespace llaminar2

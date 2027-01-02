/**
 * @file DeepSeekV4VerifierBankStage.cpp
 * @brief Authenticate tentative participant-local graph writers against the original arena and controller.
 */
#include "DeepSeekV4VerifierBankStage.h"

#include "memory/BufferArena.h"
#include "models/deepseek4/DeepSeekV4BufferId.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "kernels/deepseek4/DeepSeekV4VerifierScratchGeometry.h"
#include "tensors/Tensors.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace llaminar2::deepseek4
{
namespace
{
/** @brief Reject broken native declarations before entering a retained leaf. */
void require(bool valid, const char *why)
{
    if (!valid) throw std::invalid_argument(std::string("DeepSeek-V4 verifier bank stage: ") + why);
}
} // namespace

DeepSeekV4VerifierBankStage::DeepSeekV4VerifierBankStage(DeviceId participant, const BufferArena &arena,
    Frame frame, Operation operation)
    : IComputeStage(participant), frame_(frame), operation_(std::move(operation))
{
    require(participant.is_valid() && (participant.is_cpu() || participant.is_cuda()) && arena.isAllocated() &&
        frame_.rows > 0 && frame_.rows <= frame_.contextLimit && frame_.window > 1, "invalid retained child geometry");
    const auto frontier = frame_.originalFrontier;
    require(frontier.owner == participant && frontier.data && frontier.capacity == 1 &&
        reinterpret_cast<std::uintptr_t>(frontier.data) % alignof(std::int32_t) == 0,
        "frontier must be the one native scalar borrowed from the transaction owner");
    std::visit([&](const auto &op) { declare(arena, op); }, operation_);
    std::vector<TensorBase *> roots;
    roots.reserve(ports_.size() + weights_.size());
    for (const auto &p : ports_) roots.push_back(p.root);
    // A tensor-parallel weight is a slice whose device bytes belong to the tensor inside it.
    for (const auto *w : weights_) roots.push_back(const_cast<TensorBase *>(w)->transferStorageOwner());
    storage_.emplace(participant, roots);
    if (device().is_cpu()) sealStorage();
}

template<TensorType Type>
void DeepSeekV4VerifierBankStage::add(const BufferArena &arena, ArenaBinding<Type> view, std::size_t bytes, Access access)
{
    static_assert(Type == TensorType::FP32 || Type == TensorType::INT32);
    if (!(isValidBufferId(view.buffer) && view.tensor &&
          (view.tensor->home_device() == device() ||
            (device().is_cuda() && (access == Access::Read || std::holds_alternative<DecodeRows>(operation_)) && view.tensor->current_device() == device() &&
             (view.buffer == deepseek4::DSV4_RAW_RING || view.buffer == deepseek4::DSV4_COMP_POOL ||
              view.buffer == deepseek4::DSV4_IDX_POOL || view.buffer == deepseek4::DSV4_COMP_RING_KV ||
              view.buffer == deepseek4::DSV4_COMP_RING_SCORE || view.buffer == deepseek4::DSV4_IDX_RING_KV ||
              view.buffer == deepseek4::DSV4_IDX_RING_SCORE))) &&
          arena.getTensor(view.buffer) == view.tensor && view.tensor->native_type() == Type &&
          bytes && bytes % sizeof(std::uint32_t) == 0 && view.byteOffset % alignof(std::uint32_t) == 0 &&
          view.byteOffset <= view.tensor->size_bytes() && bytes <= view.tensor->size_bytes() - view.byteOffset))
        throw std::invalid_argument(std::string("DeepSeek-V4 verifier bank interval has foreign geometry: ") +
            deepseek4::bufferIdName(view.buffer) + " offset=" + std::to_string(view.byteOffset) + " bytes=" + std::to_string(bytes));
    // Native activation addresses are authenticated by the cold storage seal,
    // not by graph declaration: the ordinary arena may still be unmaterialized.
    for (const auto &other : ports_)
    {
        require((other.id == view.buffer) == (other.root == view.tensor), "ambiguous arena root identity");
        if (other.root == view.tensor && other.offset < view.byteOffset + bytes && view.byteOffset < other.offset + other.bytes)
            require(access == Access::Read && other.access == Access::Read, "writable bank intervals overlap");
    }
    ports_.push_back({view.tensor, view.buffer, view.byteOffset, bytes, access});
}

void DeepSeekV4VerifierBankStage::add(ImmutableWeightBinding weight, std::size_t elements)
{
    // Immutable CUDA weights can retain a CPU source home. Their captured
    // allocation is authenticated on the actual participant by the seal.
    require(weight.tensor && (device().is_cuda() ? weight.tensor->current_device() == device() : weight.tensor->home_device() == device()) &&
            weight.tensor->native_type() == TensorType::FP32 && elements > 0 &&
            weight.tensor->numel() == elements &&
            std::ranges::none_of(ports_, [&](const Port &p) { return p.root == weight.tensor->transferStorageOwner(); }),
            "immutable FP32 operator operand has foreign geometry or aliases an arena root");
    weights_.push_back(weight.tensor);
}

void DeepSeekV4VerifierBankStage::declare(const BufferArena &arena, const PackRaw &op)
{
    require(op.format.valid() && op.format.headDim <= kMaxHeadDim && op.pending.buffer == deepseek4::DSPARK_VERIFY_PENDING_RAW,
            "invalid raw record format or non-tentative destination");
    const auto rows = static_cast<std::size_t>(frame_.rows);
    add(arena, op.current, rows * op.format.headDim * sizeof(float), Access::Read);
    add(arena, op.pending, rows * op.format.entryBytes(), Access::Write);
}

void DeepSeekV4VerifierBankStage::declare(const BufferArena &arena, const Compress &op)
{
    const auto &g = op.geometry;
    require((g.ratio == 4 || g.ratio == 128) && g.headDim > 0 && g.headDim <= kMaxHeadDim &&
            g.poolRows >= frame_.contextLimit / g.ratio && std::isfinite(op.epsilon) && op.epsilon > 0.0f &&
            (g.stream == CompressedStream::Attention
                ? PackedKVEntryFormat{g.headDim, g.ropeDim}.valid() && g.ropeDim == op.rope.ropeDim
                : g.stream == CompressedStream::Indexer && g.ratio == 4 && g.indexerStorage == IndexerStorage::MXFP4 &&
                  PackedIndexerKeyFormat{g.headDim}.valid()),
            "invalid original compressor geometry or operator parameters");
    const auto width = static_cast<std::size_t>(g.projectionWidth());
    const auto projection = frame_.rows * width * sizeof(float);
    const auto state = g.stateRows() * width * sizeof(float);
    const bool indexer = g.stream == CompressedStream::Indexer;
    require(op.pendingKV.buffer == (indexer ? deepseek4::DSPARK_VERIFY_PENDING_IDX_KV : deepseek4::DSPARK_VERIFY_PENDING_ATTN_KV) &&
            op.pendingGate.buffer == (indexer ? deepseek4::DSPARK_VERIFY_PENDING_IDX_SCORE : deepseek4::DSPARK_VERIFY_PENDING_ATTN_SCORE) &&
            op.committedKV.buffer == (indexer ? deepseek4::DSV4_IDX_RING_KV : deepseek4::DSV4_COMP_RING_KV) &&
            op.committedScore.buffer == (indexer ? deepseek4::DSV4_IDX_RING_SCORE : deepseek4::DSV4_COMP_RING_SCORE),
            "compressor cannot change the original carry bank");
    add(arena, op.pendingKV, projection, Access::Read);
    add(arena, op.pendingGate, projection, Access::InOut);
    add(arena, op.committedKV, state, Access::Read);
    add(arena, op.committedScore, state, Access::Read);
    const int completed = std::min(frame_.contextLimit / g.ratio, 1 + (frame_.rows - 1) / g.ratio);
    require(op.pendingPool.has_value() == (completed != 0) && (!op.pendingPool ||
            op.pendingPool->buffer == (indexer ? deepseek4::DSPARK_VERIFY_PENDING_IDX_POOL : deepseek4::DSPARK_VERIFY_PENDING_ATTN_POOL)),
            "compressor destination must be the admitted tentative pool");
    if (op.pendingPool) add(arena, *op.pendingPool, static_cast<std::size_t>(completed) * g.entryBytes(), Access::Write);
    add(op.ape, g.ratio * width);
    add(op.gain, g.headDim);
}

void DeepSeekV4VerifierBankStage::declarePool(const BufferArena &arena, const std::optional<PackedPool> &pool,
    CompressedStream stream, int ratio, int entryBytes)
{
    const int committed = ratio == 0 ? 0 : frame_.contextLimit / ratio;
    require(pool.has_value() == (committed > 0), "compressed read views must follow original completion geometry");
    if (!pool) return;
    const int pending = std::min(committed, 1 + (frame_.rows - 1) / ratio);
    const bool indexer = stream == CompressedStream::Indexer;
    require(pool->committed.buffer == (indexer ? deepseek4::DSV4_IDX_POOL : deepseek4::DSV4_COMP_POOL) &&
            pool->pending.buffer == (indexer ? deepseek4::DSPARK_VERIFY_PENDING_IDX_POOL : deepseek4::DSPARK_VERIFY_PENDING_ATTN_POOL) &&
            pool->committed.tensor != pool->pending.tensor, "pool roots do not have disjoint original ownership");
    add(arena, pool->committed, static_cast<std::size_t>(committed) * entryBytes, Access::Read);
    add(arena, pool->pending, static_cast<std::size_t>(pending) * entryBytes, Access::Read);
}

void DeepSeekV4VerifierBankStage::declare(const BufferArena &arena, const Select &op)
{
    require(op.heads > 0 && frame_.rows <= std::numeric_limits<int>::max() / op.heads && op.topK > 0 &&
            op.format.valid() && !op.format.fp8() && op.format.headDim <= kMaxHeadDim && std::isfinite(op.weightScale) && op.weightScale > 0,
            "foreign CSA selector arithmetic geometry");
    const auto rows = static_cast<std::size_t>(frame_.rows);
    add(arena, op.query, rows * op.heads * op.format.headDim * sizeof(float), Access::Read);
    add(arena, op.weights, rows * op.heads * sizeof(float), Access::Read);
    declarePool(arena, op.pool, CompressedStream::Indexer, 4, op.format.entryBytes());
    require(op.selected.buffer == deepseek4::DSPARK_VERIFY_IDX_SELECTED && op.scores.buffer == deepseek4::DSPARK_VERIFY_IDX_SCORES,
            "selector cannot publish into another stage's workspace");
    add(arena, op.selected, rows * op.topK * sizeof(std::int32_t), Access::Write);
    const auto slots = quoteDeepSeekV4VerifierIndexerScoreFloats(frame_.rows, frame_.contextLimit);
    if (slots) add(arena, op.scores, slots * sizeof(float), Access::Write);
}

void DeepSeekV4VerifierBankStage::declare(const BufferArena &arena, const Attend &op)
{
    require(op.heads > 0 && frame_.rows <= std::numeric_limits<int>::max() / op.heads && op.format.valid() &&
        op.format.headDim <= kMaxHeadDim && op.format.ropeDim == op.rope.ropeDim &&
        std::isfinite(op.scale) && op.scale > 0 && (op.ratio == 0 || op.ratio == 4 || op.ratio == 128) &&
        (op.ratio == 4 ? op.topK > 0 && op.selected.has_value() : op.topK == 0 && !op.selected),
        "foreign verifier sparse attention geometry or selection policy");
    const auto rows = static_cast<std::size_t>(frame_.rows);
    const auto queryBytes = rows * op.heads * op.format.headDim * sizeof(float);
    const auto entry = static_cast<std::size_t>(op.format.entryBytes());
    add(arena, op.query, queryBytes, Access::Read);
    add(arena, op.currentKeys, rows * op.format.headDim * sizeof(float), Access::Read);
    require(op.committedRaw.buffer == deepseek4::DSV4_RAW_RING, "sparse reader needs the original committed raw ring");
    add(arena, op.committedRaw, frame_.window * entry, Access::Read);
    require(op.pendingRaw.has_value() == (rows > 1 || device().is_cuda()), "only grouped readers borrow earlier raw rows");
    if (op.pendingRaw)
    {
        require(op.pendingRaw->buffer == deepseek4::DSPARK_VERIFY_PENDING_RAW && op.committedRaw.tensor != op.pendingRaw->tensor,
                "tentative raw records do not have disjoint original ownership");
        add(arena, *op.pendingRaw, (device().is_cuda() ? rows : rows - 1) * entry, Access::Read);
    }
    declarePool(arena, op.pool, CompressedStream::Attention, op.ratio, op.format.entryBytes());
    if (op.selected)
    {
        require(op.selected->buffer == deepseek4::DSPARK_VERIFY_IDX_SELECTED, "sparse reader needs the original tentative shortlist");
        add(arena, *op.selected, rows * op.topK * sizeof(std::int32_t), Access::Read);
    }
    require(op.partial.has_value() == device().is_cuda(), "split summaries belong only to CUDA");
    if (op.partial)
    {
        require(op.partial->buffer == deepseek4::DSPARK_VERIFY_ATTN_PARTIALS, "foreign split scratch");
        add(arena, *op.partial, quoteCUDADeepSeekV4VerifierSparsePartialFloats(frame_.rows, op.heads, op.format.headDim) * sizeof(float), Access::Write);
    }
    add(arena, op.output, queryBytes, Access::Write);
    add(op.sinks, op.heads);
}

void DeepSeekV4VerifierBankStage::declare(const BufferArena &arena, const DecodeRows &op)
{
    require(device().is_cuda() && op.heads > 0 && frame_.rows <= std::numeric_limits<int>::max() / op.heads && op.format.valid() &&
        op.format.headDim <= kMaxHeadDim && op.format.ropeDim == op.rope.ropeDim && std::isfinite(op.scale) && op.scale > 0 &&
        (op.ratio == 0 || op.ratio == 4 || op.ratio == 128) && op.attention.has_value() == (op.ratio != 0) &&
        op.indexer.has_value() == (op.ratio == 4) && op.index.has_value() == (op.ratio == 4),
        "decode rows need CUDA and the banks of their layer kind");
    const auto rows = static_cast<std::size_t>(frame_.rows);
    const auto values = rows * op.heads * op.format.headDim * sizeof(float);
    add(arena, op.query, values, Access::Read);
    add(arena, op.currentKeys, rows * op.format.headDim * sizeof(float), Access::Read);
    require(!op.ring || op.ring->buffer == deepseek4::DSV4_RAW_RING, "decode rows write the committed raw ring");
    if (op.ring) add(arena, *op.ring, static_cast<std::size_t>(frame_.window) * op.format.entryBytes(), Access::InOut);
    const auto carry = [&](const DecodeRows::Carry &c, bool indexer) {
        const auto &g = c.geometry;
        require(g.ratio == op.ratio && g.headDim > 0 && g.headDim <= kMaxHeadDim && g.poolRows >= frame_.contextLimit / g.ratio &&
            std::isfinite(c.epsilon) && c.epsilon > 0.0f && g.stream == (indexer ? CompressedStream::Indexer : CompressedStream::Attention) &&
            c.projectedKV.buffer == (indexer ? deepseek4::DSPARK_VERIFY_PENDING_IDX_KV : deepseek4::DSPARK_VERIFY_PENDING_ATTN_KV) &&
            c.projectedScore.buffer == (indexer ? deepseek4::DSPARK_VERIFY_PENDING_IDX_SCORE : deepseek4::DSPARK_VERIFY_PENDING_ATTN_SCORE) &&
            c.committedKV.has_value() == op.ring.has_value() && c.committedScore.has_value() == op.ring.has_value() && c.committedPool.has_value() == op.ring.has_value() &&
            (!op.ring || (c.committedKV->buffer == (indexer ? deepseek4::DSV4_IDX_RING_KV : deepseek4::DSV4_COMP_RING_KV) &&
            c.committedScore->buffer == (indexer ? deepseek4::DSV4_IDX_RING_SCORE : deepseek4::DSV4_COMP_RING_SCORE) &&
            c.committedPool->buffer == (indexer ? deepseek4::DSV4_IDX_POOL : deepseek4::DSV4_COMP_POOL))), "decode rows name a foreign compressor bank");
        const auto width = static_cast<std::size_t>(g.projectionWidth());
        add(arena, c.projectedKV, rows * width * sizeof(float), Access::Read);
        add(arena, c.projectedScore, rows * width * sizeof(float), Access::InOut);
        if (op.ring)
        {
            add(arena, *c.committedKV, g.stateRows() * width * sizeof(float), Access::InOut);
            add(arena, *c.committedScore, g.stateRows() * width * sizeof(float), Access::InOut);
            add(arena, *c.committedPool, static_cast<std::size_t>(frame_.contextLimit / g.ratio) * g.entryBytes(), Access::InOut);
        }
        add(c.ape, g.ratio * width);
        add(c.gain, g.headDim);
    };
    if (op.attention) carry(*op.attention, false);
    if (op.indexer) carry(*op.indexer, true);
    if (const auto &i = op.index)
    {
        require(i->heads > 0 && i->topK > 0 && i->format.valid() && i->format.headDim <= kMaxHeadDim && std::isfinite(i->weightScale) &&
            i->weightScale > 0 && i->selected.buffer == deepseek4::DSPARK_VERIFY_IDX_SELECTED && i->scores.buffer == deepseek4::DSPARK_VERIFY_IDX_SCORES &&
            op.indexer->geometry.entryBytes() == i->format.entryBytes(), "decode rows name a foreign shortlist");
        add(arena, i->query, rows * i->heads * i->format.headDim * sizeof(float), Access::Read);
        add(arena, i->weights, rows * i->heads * sizeof(float), Access::Read);
        add(arena, i->selected, rows * i->topK * sizeof(std::int32_t), Access::Write);
        if (const auto slots = quoteDeepSeekV4VerifierIndexerScoreFloats(frame_.rows, frame_.contextLimit))
            add(arena, i->scores, slots * sizeof(float), Access::Write);
    }
    require(op.partial.buffer == deepseek4::DSPARK_VERIFY_ATTN_PARTIALS, "foreign split scratch");
    add(arena, op.partial, rows * deepSeekV4SparseAttentionPartialElements(op.heads, op.format.headDim) * sizeof(float), Access::Write);
    add(arena, op.output, values, Access::Write);
    add(op.sinks, op.heads);
}

template<class T, TensorType Type>
T *DeepSeekV4VerifierBankStage::address(ArenaBinding<Type> view) const
{
    if (device().is_cuda()) return reinterpret_cast<T *>(static_cast<std::byte *>(view.tensor->gpu_data_ptr()) + view.byteOffset);
    if constexpr (std::is_const_v<T>)
        return reinterpret_cast<T *>(static_cast<const std::byte *>(view.tensor->raw_data()) + view.byteOffset);
    else
        return reinterpret_cast<T *>(static_cast<std::byte *>(view.tensor->raw_mutable_data()) + view.byteOffset);
}

const float *DeepSeekV4VerifierBankStage::address(ImmutableWeightBinding weight) const
{ return static_cast<const float *>(device().is_cpu() ? weight.tensor->raw_data() : weight.tensor->gpu_data_ptr()); }

bool DeepSeekV4VerifierBankStage::execute(IDeviceContext *context)
{
    if (!ensureContext(context, "DeepSeek-V4 verifier bank stage")) return false;
    require(device().is_cpu(), "a CUDA verifier bank runs only inside its layer's joined grid");
    storage_->validate();
    std::visit([&](const auto &op) { run(op); }, operation_);
    return true;
}

void DeepSeekV4VerifierBankStage::sealStorage()
{
    const auto frontier = reinterpret_cast<std::uintptr_t>(frame_.originalFrontier.data);
    for (const auto &p : ports_)
    {
        const auto *base = device().is_cpu() ? p.root->raw_data() : p.root->gpu_data_ptr();
        const auto start = reinterpret_cast<std::uintptr_t>(base) + p.offset;
        if (!base || (frontier < start ? start - frontier < sizeof(std::int32_t) : frontier - start < p.bytes))
            throw std::invalid_argument(std::string("DeepSeek-V4 verifier bank has missing or aliased storage: ") + deepseek4::bufferIdName(p.id));
    }
    storage_->seal();
}

bool DeepSeekV4VerifierBankStage::prepareGraphLaunch(IDeviceContext *context, void *stream)
{
    require(device().is_cuda() && context && context->deviceId() == device() &&
        reinterpret_cast<std::uintptr_t>(stream) > 2u && (!recordingStream_ || recordingStream_ == stream),
        "bank preparation requires its exact CUDA stream");
    sealStorage();
    recordingStream_ = stream;
    return true;
}

GraphLaunchPreparationPolicy DeepSeekV4VerifierBankStage::graphLaunchPreparationPolicy() const
{ return device().is_cuda() ? GraphLaunchPreparationPolicy::CaptureOnly : IComputeStage::graphLaunchPreparationPolicy(); }

bool DeepSeekV4VerifierBankStage::supportsGraphCaptureAfterLaunchPreparation() const { return device().is_cuda(); }
bool DeepSeekV4VerifierBankStage::isGraphCapturable() const { return device().is_cuda() && recordingStream_; }

#ifdef HAVE_CUDA
std::unique_ptr<DeepSeekV4VerifierBankStage> DeepSeekV4VerifierBankStage::forPreSum() const
{
    require(device().is_cuda() && !recordingStream_ && !storage_->isSealed(), "only a cold CUDA declaration can join a grid");
    return std::unique_ptr<DeepSeekV4VerifierBankStage>(new DeepSeekV4VerifierBankStage(*this, ColdCopy{}));
}

DeepSeekV4VerifierBankStage::NativeOperation DeepSeekV4VerifierBankStage::nativeOperation() const
{
    require(recordingStream_ && storage_->isSealed(), "native operands need sealed storage");
    return std::visit([&](const auto &op) { return native(op); }, operation_);
}

void DeepSeekV4VerifierBankStage::requireOperands(const StageGPUExecution &execution, const StageBufferContract &region) const
{
    const auto external = [&](BufferId id) {
        const auto named = [&](const BufferBinding &b) { return b.id == id; };
        return std::ranges::any_of(region.inputs, named) || std::ranges::any_of(region.inouts, named);
    };
    for (const auto &p : ports_)
    {
        if (p.access != Access::Write && external(p.id)) execution.requirePreparedInput(p.root);
        if (p.access != Access::Read) execution.requirePreparedOutput(p.root);
    }
    for (const auto *w : weights_) execution.requirePreparedInput(const_cast<TensorBase *>(w));
}

void DeepSeekV4VerifierBankStage::publishOutputs(const StageGPUExecution &execution) const
{
    for (const auto &p : ports_) if (p.access != Access::Read) execution.publish(p.root);
}

DeepSeekV4VerifierBankStage::NativeOperation DeepSeekV4VerifierBankStage::native(const PackRaw &op) const
{
    return DeepSeekV4CUDAVerifierPackRaw{frame_.rows, op.format, address<const float>(op.current), address<std::uint8_t>(op.pending)};
}

DeepSeekV4VerifierBankStage::NativeOperation DeepSeekV4VerifierBankStage::native(const Compress &op) const
{
    return DeepSeekV4CUDAVerifierCompressor{frame_.rows, frame_.contextLimit, op.geometry, frame_.originalFrontier.data,
        address<const float>(op.pendingKV), address<float>(op.pendingGate), address(op.ape),
        address<const float>(op.committedKV), address<const float>(op.committedScore), address(op.gain),
        op.epsilon, op.rope, op.pendingPool ? address<std::uint8_t>(*op.pendingPool) : nullptr};
}

DeepSeekV4VerifierBankStage::NativeOperation DeepSeekV4VerifierBankStage::native(const Select &op) const
{
    return DeepSeekV4CUDAVerifierIndexer{frame_.rows, frame_.contextLimit, op.heads, op.format, op.topK, op.weightScale,
        frame_.originalFrontier.data, address<const float>(op.query), address<const float>(op.weights),
        op.pool ? address<const std::uint8_t>(op.pool->committed) : nullptr,
        op.pool ? address<const std::uint8_t>(op.pool->pending) : nullptr,
        frame_.contextLimit >= 4 ? address<float>(op.scores) : nullptr, address<std::int32_t>(op.selected)};
}

DeepSeekV4VerifierBankStage::NativeOperation DeepSeekV4VerifierBankStage::native(const DecodeRows &op) const
{
    DeepSeekV4CUDAVerifierDecodeRows out{.rows = frame_.rows, .contextLimit = frame_.contextLimit, .window = frame_.window, .heads = op.heads,
        .ratio = op.ratio, .format = op.format, .scale = op.scale, .rope = op.rope, .query = address<const float>(op.query),
        .currentKeys = address<const float>(op.currentKeys), .sinks = address(op.sinks), .ring = op.ring ? address<std::uint8_t>(*op.ring) : nullptr,
        .output = address<float>(op.output), .partial = address<float>(op.partial), .attentionCarry = op.attention.has_value(),
        .indexerCarry = op.indexer.has_value(), .index = op.index.has_value(), .attention = {}, .indexer = {}, .shortlist = {}};
    const auto carry = [&](const DecodeRows::Carry &c) {
        return DeepSeekV4CUDADecodeRowsCarry{c.geometry, c.epsilon, c.rope, address<float>(c.projectedKV), address<float>(c.projectedScore),
            address(c.ape), address(c.gain), c.committedKV ? address<float>(*c.committedKV) : nullptr, c.committedScore ? address<float>(*c.committedScore) : nullptr,
            c.committedPool ? address<std::uint8_t>(*c.committedPool) : nullptr};
    };
    if (op.attention) out.attention = carry(*op.attention);
    if (op.indexer) out.indexer = carry(*op.indexer);
    if (const auto &i = op.index)
        out.shortlist = {i->heads, i->topK, frame_.contextLimit, i->format, i->weightScale, address<const float>(i->query),
            address<const float>(i->weights), frame_.contextLimit >= 4 ? address<float>(i->scores) : nullptr, address<std::int32_t>(i->selected)};
    return out;
}

DeepSeekV4VerifierBankStage::NativeOperation DeepSeekV4VerifierBankStage::native(const Attend &op) const
{
    return DeepSeekV4CUDAVerifierSparseAttention{frame_.rows, frame_.contextLimit, frame_.window, op.heads, op.format,
        op.scale, op.rope, op.ratio, op.topK, frame_.originalFrontier.data, address<const float>(op.query),
        address<const float>(op.currentKeys), address(op.sinks), address<const std::uint8_t>(op.committedRaw),
        address<const std::uint8_t>(*op.pendingRaw),
        op.pool ? address<const std::uint8_t>(op.pool->committed) : nullptr,
        op.pool ? address<const std::uint8_t>(op.pool->pending) : nullptr,
        op.selected ? address<const std::int32_t>(*op.selected) : nullptr, address<float>(op.output),
        address<float>(*op.partial)};
}
#endif

DeepSeekV4VerifierFrame DeepSeekV4VerifierBankStage::cpuFrame() const
{
    const auto frame = DeepSeekV4VerifierFrame::fromFrontier(*frame_.originalFrontier.data,
        frame_.rows, frame_.contextLimit, frame_.window);
    require(frame.valid(), "CPU frontier does not admit this exact child");
    return frame;
}

DeepSeekV4VerifierPackedKeys DeepSeekV4VerifierBankStage::cpuPool(const std::optional<PackedPool> &pool,
    DeepSeekV4VerifierRange completed, int entryBytes) const
{
    if (!pool) return {};
    const auto bytes = static_cast<std::size_t>(entryBytes);
    return {{address<const std::uint8_t>(pool->committed), completed.begin * bytes},
            {address<const std::uint8_t>(pool->pending), completed.size() * bytes}};
}

void DeepSeekV4VerifierBankStage::run(const DecodeRows &) const { require(false, "decode rows exist on CUDA only"); }

void DeepSeekV4VerifierBankStage::run(const PackRaw &op) const
{
    const auto rows = static_cast<std::size_t>(frame_.rows);
    runCPUDeepSeekV4VerifierPackRaw(cpuFrame(), op.format, {address<const float>(op.current), rows * op.format.headDim},
        {address<std::uint8_t>(op.pending), rows * op.format.entryBytes()});
}

void DeepSeekV4VerifierBankStage::run(const Compress &op) const
{
    const auto frame = cpuFrame();
    const auto &g = op.geometry;
    const auto width = static_cast<std::size_t>(g.projectionWidth());
    const auto live = frame_.rows * width, carry = g.stateRows() * width;
    auto *pool = op.pendingPool ? address<std::uint8_t>(*op.pendingPool) : nullptr;
    const auto completed = frame.pendingPoolRows(g.ratio, frame_.rows);
    runCPUDeepSeekV4VerifierCompressor({frame, g, op.rope, op.epsilon,
        {address<const float>(op.pendingKV), live}, {address<float>(op.pendingGate), live},
        {address(op.ape), g.ratio * width}, {address(op.gain), static_cast<std::size_t>(g.headDim)},
        {address<const float>(op.committedKV), carry}, {address<const float>(op.committedScore), carry},
        {pool, static_cast<std::size_t>(completed.size()) * g.entryBytes()}});
}

void DeepSeekV4VerifierBankStage::run(const Select &op) const
{
    const auto frame = cpuFrame();
    const auto completed = frame.pendingPoolRows(4, frame_.rows);
    const auto rows = static_cast<std::size_t>(frame_.rows), heads = rows * op.heads;
    runCPUDeepSeekV4VerifierIndexer({frame, op.heads, op.format, op.topK, op.weightScale,
        {address<const float>(op.query), heads * op.format.headDim}, {address<const float>(op.weights), heads},
        cpuPool(op.pool, completed, op.format.entryBytes()), {address<float>(op.scores), quoteDeepSeekV4VerifierIndexerScoreFloats(frame_.rows, frame_.contextLimit)},
        {address<std::int32_t>(op.selected), rows * op.topK}});
}

void DeepSeekV4VerifierBankStage::run(const Attend &op) const
{
    const auto frame = cpuFrame();
    const auto completed = frame.pendingPoolRows(op.ratio, frame_.rows);
    const auto rows = static_cast<std::size_t>(frame_.rows), dim = static_cast<std::size_t>(op.format.headDim);
    const auto entry = static_cast<std::size_t>(op.format.entryBytes()), values = rows * op.heads * dim;
    const auto *selected = op.selected ? address<const std::int32_t>(*op.selected) : nullptr;
    const auto *pending = op.pendingRaw ? address<const std::uint8_t>(*op.pendingRaw) : nullptr;
    runCPUDeepSeekV4VerifierSparseAttention({frame, op.heads, op.format, op.scale, op.rope, op.ratio, op.topK,
        {address<const float>(op.query), values}, {address<const float>(op.currentKeys), rows * dim},
        {address(op.sinks), static_cast<std::size_t>(op.heads)},
        {{address<const std::uint8_t>(op.committedRaw), frame_.window * entry}, {pending, (rows - 1) * entry}},
        cpuPool(op.pool, completed, op.format.entryBytes()), {selected, rows * op.topK}, {address<float>(op.output), values}});
}

std::uint64_t DeepSeekV4VerifierBankStage::graphCaptureVariantSignature() const
{
    storage_->validateIfSealed();
    std::uint64_t h = 0x4453504b424b0001ULL;
    const auto mix = [&](std::uint64_t x) { h = (h ^ x) * 1099511628211ULL; };
    const auto scalar = [&](float x) { mix(std::bit_cast<std::uint32_t>(x)); };
    mix(static_cast<std::uint64_t>(device().type)); mix(device().ordinal);
    mix(frame_.rows); mix(frame_.contextLimit); mix(frame_.window);
    mix(reinterpret_cast<std::uintptr_t>(frame_.originalFrontier.data));
    mix(operation_.index());
    const auto rope = [&](const RopePolicy &r) {
        mix(r.ropeDim); mix(r.yarn); scalar(r.base); scalar(r.factor); scalar(r.rampLow); scalar(r.rampHigh);
    };
    std::visit([&](const auto &op) {
        using T = std::decay_t<decltype(op)>;
        if constexpr (std::is_same_v<T, PackRaw>) { mix(op.format.headDim); mix(op.format.ropeDim); }
        else if constexpr (std::is_same_v<T, Compress>)
        {
            const auto &g = op.geometry;
            mix(g.ratio); mix(g.headDim); mix(g.poolRows); mix(static_cast<std::uint64_t>(g.stream)); mix(g.ropeDim);
            scalar(op.epsilon); rope(op.rope);
        }
        else if constexpr (std::is_same_v<T, Select>)
        {
            mix(op.heads); mix(op.topK); mix(op.format.headDim); scalar(op.weightScale);
        }
        else if constexpr (std::is_same_v<T, Attend>)
        {
            mix(op.heads); mix(op.ratio); mix(op.topK); mix(op.format.headDim); mix(op.format.ropeDim);
            scalar(op.scale); rope(op.rope);
        }
        else if constexpr (std::is_same_v<T, DecodeRows>)
        {
            mix(op.heads); mix(op.ratio); mix(op.format.headDim); mix(op.format.ropeDim); scalar(op.scale); rope(op.rope); mix(op.ring.has_value());
            for (const auto *c : {op.attention ? &*op.attention : nullptr, op.indexer ? &*op.indexer : nullptr})
                if (c)
                {
                    mix(c->geometry.headDim); mix(c->geometry.poolRows); mix(static_cast<std::uint64_t>(c->geometry.indexerStorage));
                    scalar(c->epsilon); rope(c->rope);
                }
            if (op.index) { mix(op.index->heads); mix(op.index->topK); mix(static_cast<std::uint64_t>(op.index->format.entryBytes())); scalar(op.index->weightScale); }
        }
    }, operation_);
    for (const auto &p : ports_)
    {
        mix(reinterpret_cast<std::uintptr_t>(p.root)); mix(static_cast<std::uint64_t>(p.id));
        mix(p.offset); mix(p.bytes); mix(static_cast<std::uint64_t>(p.access));
    }
    for (const auto *weight : weights_) mix(reinterpret_cast<std::uintptr_t>(weight));
    if (storage_->isSealed()) mix(storage_->preparedIdentity());
    return h ? h : 1;
}

StageBufferContract DeepSeekV4VerifierBankStage::bufferContract() const
{
    StageBufferContract contract;
    for (const auto &first : ports_)
    {
        const auto bound = [&](const auto &bindings) {
            return std::ranges::any_of(bindings, [&](const auto &b) { return b.id == first.id; });
        };
        if (bound(contract.inputs) || bound(contract.outputs) || bound(contract.inouts)) continue;
        bool read = false, write = false;
        for (const auto &p : ports_)
            if (p.id == first.id)
            {
                read |= p.access != Access::Write;
                write |= p.access != Access::Read;
            }
        const char *dtype = tensorTypeName(first.root->native_type());
        if (read && write) contract.addPreallocatedInOut(first.id, dtype);
        else if (read) contract.addInput(first.id, dtype);
        else contract.addPreallocatedOutput(first.id, dtype);
    }
    for (const auto *weight : weights_) contract.addWeight(const_cast<TensorBase *>(weight));
    return contract;
}

ComputeStageType DeepSeekV4VerifierBankStage::type() const
{
    if (std::holds_alternative<PackRaw>(operation_)) return ComputeStageType::MODEL_STATE_UPDATE;
    if (std::holds_alternative<Compress>(operation_)) return ComputeStageType::MODEL_STATE_UPDATE;
    if (std::holds_alternative<Select>(operation_)) return ComputeStageType::MODEL_ATTENTION;
    return ComputeStageType::MODEL_ATTENTION;
}

const char *DeepSeekV4VerifierBankStage::stageTypeName() const
{
    if (std::holds_alternative<PackRaw>(operation_)) return "DEEPSEEK_V4_RAW_STORE";
    if (std::holds_alternative<Compress>(operation_)) return "DEEPSEEK_V4_COMPRESSOR_POOL";
    if (std::holds_alternative<Select>(operation_)) return "DEEPSEEK_V4_INDEXER_TOPK";
    return "DEEPSEEK_V4_SPARSE_ATTENTION";
}

std::string DeepSeekV4VerifierBankStage::name() const
{
    if (std::holds_alternative<PackRaw>(operation_)) return "deepseek4_verifier_pack_raw";
    if (std::holds_alternative<Compress>(operation_)) return "deepseek4_verifier_compress";
    if (std::holds_alternative<Select>(operation_)) return "deepseek4_verifier_select";
    if (std::holds_alternative<DecodeRows>(operation_)) return "deepseek4_verifier_decode_rows";
    return "deepseek4_verifier_sparse";
}

bool DeepSeekV4VerifierBankStage::supportsBackend(ComputeBackendType backend) const
{
    return device().is_cpu() ? backend == ComputeBackendType::CPU : backend == ComputeBackendType::GPU_CUDA;
}

StageDumpInfo DeepSeekV4VerifierBankStage::buildDumpInfoImpl() const
{
    StageDumpInfo dump;
    dump.addScalarInt("verifier_live_rows", frame_.rows);
    return dump;
}
} // namespace llaminar2::deepseek4

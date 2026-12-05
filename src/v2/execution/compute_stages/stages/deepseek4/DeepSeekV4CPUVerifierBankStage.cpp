/**
 * @file DeepSeekV4CPUVerifierBankStage.cpp
 * @brief Authenticate tentative CPU graph writers against the original arena and controller.
 */
#include "DeepSeekV4CPUVerifierBankStage.h"

#include "memory/BufferArena.h"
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
    if (!valid) throw std::invalid_argument(std::string("DeepSeek-V4 CPU verifier bank stage: ") + why);
}
} // namespace

DeepSeekV4CPUVerifierBankStage::DeepSeekV4CPUVerifierBankStage(DeviceId participant, const BufferArena &arena,
    Frame frame, Operation operation)
    : IComputeStage(participant), frame_(frame), operation_(std::move(operation))
{
    require(participant.is_valid() && participant.is_cpu() && arena.isAllocated() &&
        frame_.rows > 0 && frame_.rows <= frame_.contextLimit && frame_.window > 1, "invalid CPU retained child geometry");
    const auto frontier = frame_.originalFrontier;
    require(frontier.owner == participant && frontier.data && frontier.capacity == 1 &&
        reinterpret_cast<std::uintptr_t>(frontier.data) % alignof(std::int32_t) == 0,
        "frontier must be the one native scalar borrowed from the transaction owner");
    std::visit([&](const auto &op) { declare(arena, op); }, operation_);
    std::vector<TensorBase *> roots;
    roots.reserve(ports_.size() + weights_.size());
    const auto f = reinterpret_cast<std::uintptr_t>(frontier.data);
    for (const auto &p : ports_)
    {
        const auto start = reinterpret_cast<std::uintptr_t>(p.root->raw_data()) + p.offset;
        require(start && (f < start ? start - f >= sizeof(std::int32_t) : f - start >= p.bytes),
            "verifier activation intervals alias the frontier authority");
        roots.push_back(p.root);
    }
    for (const auto *w : weights_) roots.push_back(const_cast<TensorBase *>(w));
    storage_.emplace(participant, roots);
    storage_->seal();
}

template<TensorType Type>
void DeepSeekV4CPUVerifierBankStage::add(const BufferArena &arena, Qwen4ExpArenaBinding<Type> view, std::size_t bytes, Access access)
{
    static_assert(Type == TensorType::FP32 || Type == TensorType::INT32);
    require(view.buffer < BufferId::_COUNT && view.tensor && view.tensor->raw_data() && view.tensor->home_device() == device() &&
            arena.getTensor(view.buffer) == view.tensor && view.tensor->native_type() == Type &&
            bytes && bytes % sizeof(std::uint32_t) == 0 && view.byteOffset % alignof(std::uint32_t) == 0 &&
            view.byteOffset <= view.tensor->size_bytes() && bytes <= view.tensor->size_bytes() - view.byteOffset,
            "typed arena interval exceeds its original root");
    for (const auto &other : ports_)
    {
        require((other.id == view.buffer) == (other.root == view.tensor), "ambiguous arena root identity");
        if (other.root == view.tensor && other.offset < view.byteOffset + bytes && view.byteOffset < other.offset + other.bytes)
            require(access == Access::Read && other.access == Access::Read, "writable bank intervals overlap");
    }
    ports_.push_back({view.tensor, view.buffer, view.byteOffset, bytes, access});
}

void DeepSeekV4CPUVerifierBankStage::add(Qwen4ExpImmutableWeightBinding weight, std::size_t elements)
{
    require(weight.tensor && weight.tensor->home_device() == device() && weight.tensor->native_type() == TensorType::FP32 && elements > 0 &&
            weight.tensor->numel() == elements &&
            std::ranges::none_of(ports_, [&](const Port &p) { return p.root == weight.tensor; }),
            "immutable FP32 operator operand has foreign geometry or aliases an arena root");
    weights_.push_back(weight.tensor);
}

void DeepSeekV4CPUVerifierBankStage::declare(const BufferArena &arena, const PackRaw &op)
{
    require(op.format.valid() && op.format.headDim <= kMaxHeadDim && op.pending.buffer == BufferId::DSPARK_VERIFY_PENDING_RAW,
            "invalid raw record format or non-tentative destination");
    const auto rows = static_cast<std::size_t>(frame_.rows);
    add(arena, op.current, rows * op.format.headDim * sizeof(float), Access::Read);
    add(arena, op.pending, rows * op.format.entryBytes(), Access::Write);
}

void DeepSeekV4CPUVerifierBankStage::declare(const BufferArena &arena, const Compress &op)
{
    const auto &g = op.geometry;
    require((g.ratio == 4 || g.ratio == 128) && g.headDim > 0 && g.headDim <= kMaxHeadDim &&
            g.poolRows >= frame_.contextLimit / g.ratio && std::isfinite(op.epsilon) && op.epsilon > 0.0f &&
            (g.stream == CompressedStream::Attention
                ? PackedKVEntryFormat{g.headDim, g.ropeDim}.valid() && g.ropeDim == op.rope.ropeDim
                : g.stream == CompressedStream::Indexer && g.ratio == 4 && PackedIndexerKeyFormat{g.headDim}.valid()),
            "invalid original compressor geometry or operator parameters");
    const auto width = static_cast<std::size_t>(g.projectionWidth());
    const auto projection = frame_.rows * width * sizeof(float);
    const auto state = g.stateRows() * width * sizeof(float);
    using B = BufferId;
    const bool indexer = g.stream == CompressedStream::Indexer;
    require(op.pendingKV.buffer == (indexer ? B::DSPARK_VERIFY_PENDING_IDX_KV : B::DSPARK_VERIFY_PENDING_ATTN_KV) &&
            op.pendingGate.buffer == (indexer ? B::DSPARK_VERIFY_PENDING_IDX_SCORE : B::DSPARK_VERIFY_PENDING_ATTN_SCORE) &&
            op.committedKV.buffer == (indexer ? B::DSV4_IDX_RING_KV : B::DSV4_COMP_RING_KV) &&
            op.committedScore.buffer == (indexer ? B::DSV4_IDX_RING_SCORE : B::DSV4_COMP_RING_SCORE),
            "compressor cannot change the original carry bank");
    add(arena, op.pendingKV, projection, Access::Read);
    add(arena, op.pendingGate, projection, Access::InOut);
    add(arena, op.committedKV, state, Access::Read);
    add(arena, op.committedScore, state, Access::Read);
    const int completed = std::min(frame_.contextLimit / g.ratio, 1 + (frame_.rows - 1) / g.ratio);
    require(op.pendingPool.has_value() == (completed != 0) && (!op.pendingPool ||
            op.pendingPool->buffer == (indexer ? B::DSPARK_VERIFY_PENDING_IDX_POOL : B::DSPARK_VERIFY_PENDING_ATTN_POOL)),
            "compressor destination must be the admitted tentative pool");
    if (op.pendingPool) add(arena, *op.pendingPool, static_cast<std::size_t>(completed) * g.entryBytes(), Access::Write);
    add(op.ape, g.ratio * width);
    add(op.gain, g.headDim);
}

void DeepSeekV4CPUVerifierBankStage::declarePool(const BufferArena &arena, const std::optional<PackedPool> &pool,
    CompressedStream stream, int ratio, int entryBytes)
{
    const int committed = ratio == 0 ? 0 : frame_.contextLimit / ratio;
    require(pool.has_value() == (committed > 0), "compressed read views must follow original completion geometry");
    if (!pool) return;
    const int pending = std::min(committed, 1 + (frame_.rows - 1) / ratio);
    using B = BufferId;
    const bool indexer = stream == CompressedStream::Indexer;
    require(pool->committed.buffer == (indexer ? B::DSV4_IDX_POOL : B::DSV4_COMP_POOL) &&
            pool->pending.buffer == (indexer ? B::DSPARK_VERIFY_PENDING_IDX_POOL : B::DSPARK_VERIFY_PENDING_ATTN_POOL) &&
            pool->committed.tensor != pool->pending.tensor, "pool roots do not have disjoint original ownership");
    add(arena, pool->committed, static_cast<std::size_t>(committed) * entryBytes, Access::Read);
    add(arena, pool->pending, static_cast<std::size_t>(pending) * entryBytes, Access::Read);
}

void DeepSeekV4CPUVerifierBankStage::declare(const BufferArena &arena, const Select &op)
{
    require(op.heads > 0 && frame_.rows <= std::numeric_limits<int>::max() / op.heads && op.topK > 0 &&
            op.format.valid() && op.format.headDim <= kMaxHeadDim && std::isfinite(op.weightScale) && op.weightScale > 0,
            "foreign CSA selector arithmetic geometry");
    const auto rows = static_cast<std::size_t>(frame_.rows);
    add(arena, op.query, rows * op.heads * op.format.headDim * sizeof(float), Access::Read);
    add(arena, op.weights, rows * op.heads * sizeof(float), Access::Read);
    declarePool(arena, op.pool, CompressedStream::Indexer, 4, op.format.entryBytes());
    require(op.selected.buffer == BufferId::DSPARK_VERIFY_IDX_SELECTED && op.scores.buffer == BufferId::DSPARK_VERIFY_IDX_SCORES,
            "selector cannot publish into another stage's workspace");
    add(arena, op.selected, rows * op.topK * sizeof(std::int32_t), Access::Write);
    add(arena, op.scores, rows * op.topK * sizeof(float), Access::Write);
}

void DeepSeekV4CPUVerifierBankStage::declare(const BufferArena &arena, const Attend &op)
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
    require(op.committedRaw.buffer == BufferId::DSV4_RAW_RING, "sparse reader needs the original committed raw ring");
    add(arena, op.committedRaw, frame_.window * entry, Access::Read);
    require(op.pendingRaw.has_value() == (rows > 1), "only grouped readers borrow earlier raw rows");
    if (op.pendingRaw)
    {
        require(op.pendingRaw->buffer == BufferId::DSPARK_VERIFY_PENDING_RAW && op.committedRaw.tensor != op.pendingRaw->tensor,
                "tentative raw records do not have disjoint original ownership");
        add(arena, *op.pendingRaw, (rows - 1) * entry, Access::Read);
    }
    declarePool(arena, op.pool, CompressedStream::Attention, op.ratio, op.format.entryBytes());
    if (op.selected)
    {
        require(op.selected->buffer == BufferId::DSPARK_VERIFY_IDX_SELECTED, "sparse reader needs the original tentative shortlist");
        add(arena, *op.selected, rows * op.topK * sizeof(std::int32_t), Access::Read);
    }
    add(arena, op.output, queryBytes, Access::Write);
    add(op.sinks, op.heads);
}

template<class T, TensorType Type>
T *DeepSeekV4CPUVerifierBankStage::address(Qwen4ExpArenaBinding<Type> view)
{
    if constexpr (std::is_const_v<T>)
        return reinterpret_cast<T *>(static_cast<const std::byte *>(view.tensor->raw_data()) + view.byteOffset);
    else
        return reinterpret_cast<T *>(static_cast<std::byte *>(view.tensor->raw_mutable_data()) + view.byteOffset);
}

const float *DeepSeekV4CPUVerifierBankStage::address(Qwen4ExpImmutableWeightBinding weight)
{ return static_cast<const float *>(weight.tensor->raw_data()); }

bool DeepSeekV4CPUVerifierBankStage::execute(IDeviceContext *context)
{
    if (!ensureContext(context, "DeepSeek-V4 CPU verifier bank stage")) return false;
    storage_->validate();
    std::visit([&](const auto &op) { run(op); }, operation_);
    return true;
}

DeepSeekV4VerifierFrame DeepSeekV4CPUVerifierBankStage::cpuFrame() const
{
    const auto frame = DeepSeekV4VerifierFrame::fromFrontier(*frame_.originalFrontier.data,
        frame_.rows, frame_.contextLimit, frame_.window);
    require(frame.valid(), "CPU frontier does not admit this exact child");
    return frame;
}

DeepSeekV4VerifierPackedKeys DeepSeekV4CPUVerifierBankStage::cpuPool(const std::optional<PackedPool> &pool,
    DeepSeekV4VerifierRange completed, int entryBytes)
{
    if (!pool) return {};
    const auto bytes = static_cast<std::size_t>(entryBytes);
    return {{address<const std::uint8_t>(pool->committed), completed.begin * bytes},
            {address<const std::uint8_t>(pool->pending), completed.size() * bytes}};
}

void DeepSeekV4CPUVerifierBankStage::run(const PackRaw &op) const
{
    const auto rows = static_cast<std::size_t>(frame_.rows);
    runCPUDeepSeekV4VerifierPackRaw(cpuFrame(), op.format, {address<const float>(op.current), rows * op.format.headDim},
        {address<std::uint8_t>(op.pending), rows * op.format.entryBytes()});
}

void DeepSeekV4CPUVerifierBankStage::run(const Compress &op) const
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

void DeepSeekV4CPUVerifierBankStage::run(const Select &op) const
{
    const auto frame = cpuFrame();
    const auto completed = frame.pendingPoolRows(4, frame_.rows);
    const auto heads = static_cast<std::size_t>(frame_.rows) * op.heads, slots = static_cast<std::size_t>(frame_.rows) * op.topK;
    runCPUDeepSeekV4VerifierIndexer({frame, op.heads, op.format, op.topK, op.weightScale,
        {address<const float>(op.query), heads * op.format.headDim}, {address<const float>(op.weights), heads},
        cpuPool(op.pool, completed, op.format.entryBytes()), {address<float>(op.scores), slots},
        {address<std::int32_t>(op.selected), slots}});
}

void DeepSeekV4CPUVerifierBankStage::run(const Attend &op) const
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

std::uint64_t DeepSeekV4CPUVerifierBankStage::graphCaptureVariantSignature() const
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
    }, operation_);
    for (const auto &p : ports_)
    {
        mix(reinterpret_cast<std::uintptr_t>(p.root)); mix(static_cast<std::uint64_t>(p.id));
        mix(p.offset); mix(p.bytes); mix(static_cast<std::uint64_t>(p.access));
    }
    for (const auto *weight : weights_) mix(reinterpret_cast<std::uintptr_t>(weight));
    mix(storage_->preparedIdentity());
    return h ? h : 1;
}

StageBufferContract DeepSeekV4CPUVerifierBankStage::bufferContract() const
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

ComputeStageType DeepSeekV4CPUVerifierBankStage::type() const
{
    if (std::holds_alternative<PackRaw>(operation_)) return ComputeStageType::DEEPSEEK_V4_RAW_STORE;
    if (std::holds_alternative<Compress>(operation_)) return ComputeStageType::DEEPSEEK_V4_COMPRESSOR_POOL;
    if (std::holds_alternative<Select>(operation_)) return ComputeStageType::DEEPSEEK_V4_INDEXER_TOPK;
    return ComputeStageType::DEEPSEEK_V4_SPARSE_ATTENTION;
}

std::string DeepSeekV4CPUVerifierBankStage::name() const
{
    if (std::holds_alternative<PackRaw>(operation_)) return "deepseek4_verifier_pack_raw";
    if (std::holds_alternative<Compress>(operation_)) return "deepseek4_verifier_compress";
    if (std::holds_alternative<Select>(operation_)) return "deepseek4_verifier_select";
    return "deepseek4_verifier_sparse";
}

bool DeepSeekV4CPUVerifierBankStage::supportsBackend(ComputeBackendType backend) const
{
    return backend == ComputeBackendType::CPU;
}

StageDumpInfo DeepSeekV4CPUVerifierBankStage::buildDumpInfoImpl() const
{
    StageDumpInfo dump;
    dump.addScalarInt("verifier_live_rows", frame_.rows);
    return dump;
}
} // namespace llaminar2::deepseek4

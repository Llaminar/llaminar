/**
 * @file DeepSeekV41GridStage.cpp
 * @brief Declare the operands of a grid, seal their addresses and submit it.
 */
#include "DeepSeekV41GridStage.h"

#include "../deepseek4/DeepSeekV4InlineSum.h"
#include "../../../../loaders/ModelLoader.h"
#include "../../../../memory/BufferArena.h"
#include "../../../../tensors/TensorKernels.h"
#include "../../../../tensors/Tensors.h"
#include "../../../../transfer/TransferEngine.h"
#include "../../../local_execution/graph/GraphCaptureGuard.h"
#include "../../../moe/MoERuntimeTable.h"
#include "../../../../utils/DebugEnv.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace llaminar2
{
namespace
{
using deepseek41::CandidateUse;
using deepseek41::GridMatrix;
using deepseek41::MatrixFormat;
using deepseek41::PreGridKind;
constexpr int kStreams = DeepSeekV41Config::kHCMult;
constexpr auto kFP32 = TensorType::FP32, kINT32 = TensorType::INT32;

void require(bool condition, const std::string &message)
{
    if (!condition) throw std::invalid_argument("DeepSeek-V4.1 grid stage: " + message);
}
std::size_t count(int a, int b = 1) { return static_cast<std::size_t>(a) * static_cast<std::size_t>(b); }
template <class... Functions> struct Overload : Functions... { using Functions::operator()...; };
template <class... Functions> Overload(Functions...) -> Overload<Functions...>;

deepseek41::GridShape shapeOf(const DeepSeekV41Config &m)
{
    return {.hidden = m.hidden, .heads = m.heads, .headDim = m.headDim, .ropeDim = m.ropeDim, .queryRank = m.qLoraRank, .outputGroups = m.outputGroups,
            .outputRank = m.outputLoraRank, .window = m.window, .indexHeads = m.indexerHeads, .indexDim = m.indexerHeadDim, .topK = m.indexerTopK,
            .candidateBlocks = m.candidateBlocks, .candidateBlockSize = m.candidateBlockSize, .experts = m.experts, .routes = m.expertsUsed,
            .expertWidth = m.expertIntermediate, .engramInputs = m.engram.rowsPerLayer() * m.engram.rowElements};
}
const DeepSeekV41GridStage::Params &checked(const DeepSeekV41GridStage::Params &p)
{
    require(p.model && p.arena && p.contextTokens > 0, "model, arena and context are required");
    return p;
}
int capacityOf(const DeepSeekV41GridStage::Params &p) { return p.chunk ? p.chunk->binding().capacity : 1; }
} // namespace

deepseek41::IChunkSizing &DeepSeekV41ChunkGraph::sizing(DeviceId device, std::int32_t *words)
{
    if (!sizing_)
    {
        const auto &b = binding_;
        sizing_ = deepseek41::prepareChunkSizing(device, {.position = b.positions, .rows = b.rows, .requestPosition = b.requestPosition, .requestRows = b.requestRows,
                                                          .rowsAfter = words + DeepSeekV41ChunkWords::kRowsAfter, .blocks = words + DeepSeekV41ChunkWords::kBlocks, .capacity = b.capacity, .nextCapacity = b.nextCapacity});
        for (int launch = 0; launch < launches_; ++launch) (void)sizing_->reserve();
    }
    return *sizing_;
}

bool DeepSeekV41DeviceStage::supportsBackend(ComputeBackendType backend) const
{
    return backend == (device().is_cuda() ? ComputeBackendType::GPU_CUDA : ComputeBackendType::GPU_ROCM);
}

void *DeepSeekV41DeviceStage::deviceAddress(const TensorBase &tensor)
{
    void *const address = const_cast<TensorBase &>(tensor).gpu_data_ptr();
    require(address != nullptr, "an operand has no device storage");
    return address;
}

void DeepSeekV41DeviceStage::bindGain(const float *&slot, const TensorBase *weight, std::size_t elements, const std::string &name)
{
    require(weight && weight->native_type() == TensorType::FP32 && weight->numel() == elements, name + " needs an FP32 weight of its exact extent");
    declareWeight(*weight);
    seal_.push_back([&slot, weight] { slot = static_cast<const float *>(deviceAddress(*weight)); });
}

void DeepSeekV41DeviceStage::bindMatrix(GridMatrix &slot, const DeepSeekV41PreparedMatrix &matrix, int outputs, int inputs, const std::string &name,
                                        MatrixSource source)
{
    require(matrix.weight != nullptr, name + " is missing");
    slot.format = deepseek41::admitDenseFormat(name, matrix.weight->native_type(), source == MatrixSource::Tensor);
    if (source == MatrixSource::Tensor)
    {
        require(matrix.weight->rows() == count(outputs) && matrix.weight->cols() == count(inputs), name + " has another shape");
        declareWeight(*matrix.weight);
        seal_.push_back([&slot, weight = matrix.weight] { slot.values = deviceAddress(*weight); });
        return;
    }
    const auto *const engine = &declareMatrix(matrix, 1, outputs, inputs, keep(name));
    seal_.push_back([&slot, engine, outputs, inputs, name] {
        if (slot.format == MatrixFormat::Q8Planes)
        {
            DeviceNativeQuantisedMatrixDesc d;
            require(engine->inspectPreparedNativeQuantisedMatrixDesc(d) && d.valid() && d.n == outputs && d.k == inputs && !d.mins && !d.emins && !d.metadata_layout,
                    name + " has no plain Q8_0 planes");
            slot.values = d.payload;
            slot.scales = d.scales;
            return;
        }
        ContiguousFloatingPointWeightDescriptor d;
        require(engine->exportContiguousFloatingPointWeights(d) && d.valid() && d.n == outputs && d.k == inputs &&
                    d.type == (slot.format == MatrixFormat::FP32 ? TensorType::FP32 : TensorType::BF16),
                name + " has no contiguous floating rows");
        slot.values = d.data;
    });
}

void DeepSeekV41DeviceStage::bindMixerMatrix(const float *&slot, const DeepSeekV41PreparedMatrix &matrix, int inputs, const std::string &name)
{
    require(matrix.weight && matrix.weight->native_type() == TensorType::FP32, name + " is not FP32; the mixer reads FP32 only");
    const auto *const engine = &declareMatrix(matrix, 1, deepseek41::kMixOutputs, inputs, keep(name));
    seal_.push_back([&slot, engine, inputs, name] {
        ContiguousFloatingPointWeightDescriptor d;
        require(engine->exportContiguousFloatingPointWeights(d) && d.valid() && d.type == TensorType::FP32 && d.n == deepseek41::kMixOutputs && d.k == inputs,
                name + " has no contiguous FP32 rows");
        slot = static_cast<const float *>(d.data);
    });
}

int DeepSeekV41DeviceStage::join(DeepSeekV41ChunkGraph &chunk)
{
    const auto &b = chunk.binding();
    for (const auto *address : {b.tokens, b.positions, b.rows, b.requestTokens, b.requestPosition, b.requestRows})
        identify(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(address)));
    for (const int value : {b.capacity, b.nextCapacity, static_cast<int>(b.everyRow)}) identify(static_cast<std::uint64_t>(value));
    sized_ = true;
    return chunk.reserve();
}

void DeepSeekV41DeviceStage::borrow(const void *address, const char *name)
{
    require(address != nullptr, std::string(name) + " has no device address");
    identify(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(address)));
    borrowed_.emplace_back(name, address);
}

bool DeepSeekV41DeviceStage::prepareGraphLaunch(IDeviceContext *context, void *stream)
{
    requireContext(context);
    require(reinterpret_cast<std::uintptr_t>(stream) > 2 && !isGraphCaptureActive(), "a launch is prepared outside capture on an explicit stream");
    if (sealed_) return true;
    leases_.clear();
    for (const auto &operand : operands())
        if (std::ranges::find(leases_, operand.tensor, [](const auto &lease) { return lease.first; }) == leases_.end())
            leases_.emplace_back(operand.tensor, TransferEngine::instance().retainCapturedDeviceStorage(*operand.tensor, device(), operand.tensor->size_bytes()));
    for (const auto &seal : seal_) seal();
    prepareLaunch();
    sealed_ = true;
    return true;
}

bool DeepSeekV41DeviceStage::execute(IDeviceContext *context)
{
    requireContext(context);
    require(sealed_ && isGraphCaptureActive(), "a grid runs inside a captured graph only");
    const auto execution = gpuExecution();
    for (const auto &[tensor, lease] : leases_) TransferEngine::instance().requireCapturedDeviceStorage(*lease, *tensor, device(), tensor->size_bytes());
    const auto uses = [&](const TensorBase *tensor, auto... accesses) {
        return std::ranges::any_of(operands(), [&](const auto &o) { return o.tensor == tensor && ((o.access == accesses) || ...); });
    };
    for (const auto &[tensor, lease] : leases_)
    {
        auto *const root = const_cast<TensorBase *>(tensor);
        if (uses(tensor, Access::Read, Access::ReadWrite)) execution.requirePreparedInput(root);
        if (uses(tensor, Access::Write, Access::ReadWrite, Access::Private)) execution.requirePreparedOutput(root);
    }
    record(execution.nativeStream());
    observe(execution.nativeStream());
    for (const auto &[tensor, lease] : leases_)
        if (uses(tensor, Access::Write, Access::ReadWrite, Access::Private)) execution.publish(const_cast<TensorBase *>(tensor));
    return true;
}

void DeepSeekV41DeviceStage::invalidateKernelDynamicState()
{
    dropLaunch();
    leases_.clear();
    sealed_ = false;
}

DeepSeekV41GridStage::DeepSeekV41GridStage(Params params)
    : DeepSeekV41DeviceStage(params.device, *checked(params).arena, params.store), params_(std::move(params)),
      layout_(DeepSeekV41MemoryGeometry::fromConfig(*params_.model), params_.contextTokens), share_(params_.share.value_or(DeepSeekV41DenseShare::whole(layout_.geometry()))),
      scratch_(DeepSeekV41GridScratch::resolve(layout_, capacityOf(params_), share_)),
      ffn_(DeepSeekV41FFNOutput::resolve(layout_.geometry(), capacityOf(params_), static_cast<int>(share_.participants))), rows_(count(capacityOf(params_))), geometry_(deepseek41::admitGridGeometry(shapeOf(*params_.model)))
{
    const auto &m = *params_.model;
    require((share_.participants > 1) == (params_.cards != nullptr), "a part of the dense layers needs the communicator of its cards");
    for (const auto value : {share_.heads, share_.output_groups, share_.shared_width, share_.participants, static_cast<std::uint32_t>(params_.card)}) identify(static_cast<std::uint64_t>(value));
    borrow(params_.positions, "positions");
    identify(static_cast<std::uint64_t>(params_.operation.index()));
    if (params_.chunk)
    {
        role_ = join(*params_.chunk);
        // The control launch belongs to the first sized launch of the graph; every launch leaves its size there.
        bind(chunk_words_, BufferId::DSV41_CHUNK_WORDS, kINT32, 1, DeepSeekV41ChunkWords::kWords, Access::ReadWrite, "chunk_words");
    }
    for (const int value : {m.sinkhornIters, params_.contextTokens}) identify(static_cast<std::uint64_t>(value));
    for (const float value : {m.normEps, m.hcEps, m.routeScale}) identify(value);
    std::visit(Overload{
        [&](const PreAttention &a) { bindPreAttention(a); },
        [&](const PostAttention &a) { bindPostAttention(a); },
        [&](const ReadHead &a) {
            pre_.kind = PreGridKind::Head;
            pre_.normEps = m.normEps;
            bindExtents(pre_.extents, 1, 1);
            bindTimes(pre_.times, 2 * m.layers);
            bindPrologue(m.layers - 1);
            bind(pre_.trunk, BufferId::HIDDEN_STATE, kFP32, rows_, count(kStreams, m.hidden), Access::ReadWrite, "streams");
            bind(pre_.mixer.pre, BufferId::DSV41_PRE, kFP32, rows_, kStreams, Access::Read, "read_weights");
            bind(pre_.normalized, BufferId::NORMALIZED, kFP32, rows_, count(m.hidden), Access::Write, "head_input");
            bindGain(pre_.normGain, a.norm, count(m.hidden), "output_norm.weight");
        }}, params_.operation);
}

DeepSeekV41GridStage::~DeepSeekV41GridStage() = default;

void DeepSeekV41GridStage::bindExtents(deepseek41::LiveExtents &extents, int inputs, int queries)
{
    extents.position = params_.positions;
    extents.capacity = static_cast<int>(rows_);
    if (!params_.chunk) return;
    const auto &b = params_.chunk->binding();
    extents.chunk = true;
    extents.rows = b.rows;
    if (b.everyRow) return;
    extents.inputLimit = inputs;
    extents.queryLimit = queries;
}

void DeepSeekV41GridStage::bindTimes(deepseek41::GridTimes &times, int ordinal)
{
    if (params_.chunk || !debugEnv().runtime_debug.deepseek41_grid_records) return;
    const int grids = 2 * params_.model->layers + 1;
    const auto record = [](int grid) { return DeepSeekV41ChunkWords::times(static_cast<std::size_t>(grid)); };
    bind(times.record, BufferId::DSV41_CHUNK_WORDS, kINT32, 1, 2 * count(deepseek41::GridTimes::kWords), Access::ReadWrite, "times", record(ordinal));
    bind(times.before, BufferId::DSV41_CHUNK_WORDS, kINT32, 1, 2 * count(deepseek41::GridTimes::kWords), Access::Read, "times_of_the_grid_before", record((ordinal + grids - 1) % grids));
}

void DeepSeekV41GridStage::bindPeer(deepseek41::PeerSum &sum, bool receives)
{
    if (!params_.cards) return;
    borrow(params_.cards, "communicator of the cards");
    bind(sum.bank, BufferId::DSV41_FFN_OUTPUT, kFP32, 1, ffn_.elements, receives ? Access::ReadWrite : Access::Write, "results_of_the_other_card");
    bind(sum.partial, BufferId::DSV41_FFN_OUTPUT, kFP32, rows_, count(params_.model->hidden), receives ? Access::Read : Access::Write, "part_of_the_other_card", ffn_.peerPart);
}

void DeepSeekV41GridStage::bindPrologue(int previousLayer)
{
    const auto &m = *params_.model;
    auto &p = pre_.prologue;
    bindPeer(pre_.peer, previousLayer >= 0);
    if (previousLayer < 0)
    {
        bind(p.embedding, BufferId::NORMALIZED, kFP32, rows_, count(m.hidden), Access::Read, "embedding");
        return;
    }
    bind(p.slots, BufferId::DSV41_FFN_OUTPUT, kFP32, rows_, count(m.expertsUsed, m.hidden), Access::Read, "route_outputs", ffn_.slots);
    bind(p.shared, BufferId::DSV41_FFN_OUTPUT, kFP32, rows_, count(m.hidden), Access::Read, "shared_output", ffn_.shared);
    bind(p.post, BufferId::DSV41_POST, kFP32, rows_, kStreams, Access::Read, "ffn_write_weights");
    bind(p.comb, BufferId::DSV41_COMB, kFP32, rows_, kStreams * kStreams, Access::Read, "ffn_stream_mixing");
}

void DeepSeekV41GridStage::bindMixer(deepseek41::GridMixer &slot, const DeepSeekV41MixerWeights<DeepSeekV41PreparedMatrix> &weights, const std::string &name,
                                      Access carried)
{
    const auto &m = *params_.model;
    bindMixerMatrix(slot.weight, weights.fn, kStreams * m.hidden, name + "_fn.weight");
    bindGain(slot.scale, weights.scale.weight, 3, name + "_scale.weight");
    bindGain(slot.base, weights.base.weight, deepseek41::kMixOutputs, name + "_base.weight");
    bind(slot.products, BufferId::DSV41_SCRATCH, kFP32, rows_, deepseek41::kMixStride, Access::Write, "mixes", scratch_.mixes);
    bind(slot.pre, BufferId::DSV41_PRE, kFP32, rows_, kStreams, carried, "read_weights");
    bind(slot.post, BufferId::DSV41_POST, kFP32, rows_, kStreams, carried, "write_weights");
    bind(slot.comb, BufferId::DSV41_COMB, kFP32, rows_, kStreams * kStreams, carried, "stream_mixing");
}

void DeepSeekV41GridStage::bindPreAttention(const PreAttention &operation)
{
    const auto &m = *params_.model;
    const auto &w = operation.weights;
    const int layer = operation.layer;
    const auto &policy = m.layer(layer);
    const auto named = [&](const char *role) { return tensorName(layer, role); };
    const auto scratch = [&]<class T>(T *&slot, std::size_t columns, const char *name, std::size_t offset, Access access = Access::Write) {
        bind(slot, BufferId::DSV41_SCRATCH, kFP32, rows_, columns, access, name, offset);
    };
    const int heads = static_cast<int>(share_.heads), groups = static_cast<int>(share_.output_groups), width = heads * m.headDim, low = groups * m.outputLoraRank;
    identify(static_cast<std::uint64_t>(layer));
    auto &a = pre_;
    a.heads = heads;
    a.outputGroups = groups;
    switch (policy.kind)
    {
    case DeepSeekV41AttentionKind::Window: a.kind = PreGridKind::Window; break;
    case DeepSeekV41AttentionKind::Source: a.kind = PreGridKind::Source; break;
    case DeepSeekV41AttentionKind::Select: a.kind = PreGridKind::Select; break;
    case DeepSeekV41AttentionKind::Reuse: a.kind = PreGridKind::Reuse; break;
    }
    const auto limit = [&](int l) { return l <= m.lastKVSource() ? 0 : m.suffixInputs(l, m.contextLength); };
    bindExtents(a.extents, limit(layer), limit(layer + 1));
    bindTimes(a.times, 2 * layer);
    a.normEps = m.normEps;
    a.hcEps = m.hcEps;
    a.sinkhornIters = m.sinkhornIters;
    require(policy.rope.ropeDim / 2 <= static_cast<int>(std::size(a.frequencies)), "the rotary width exceeds the grid's frequency table");
    for (int pair = 0; pair < policy.rope.ropeDim / 2; ++pair) identify(a.frequencies[pair] = deepseek41::ropeFrequency(policy.rope, pair));

    bindPrologue(layer - 1);
    // The first layer makes the streams and their weights from the embedding alone.
    const auto carried = layer == 0 ? Access::Write : Access::ReadWrite;
    bind(a.trunk, BufferId::HIDDEN_STATE, kFP32, rows_, count(kStreams, m.hidden), carried, "streams");
    bind(a.normalized, BufferId::NORMALIZED, kFP32, rows_, count(m.hidden), Access::ReadWrite, "stream_read");
    bindGain(a.normGain, operation.norm, count(m.hidden), named("attn_norm.weight"));
    bindMixer(a.mixer, w.hc_attn, named("hc_attn"), carried);

    if (policy.engramIndex >= 0)
    {
        const auto rowWords = count(m.engram.rowsPerLayer(), static_cast<int>(m.engram.rowBytes)) / 4;
        a.engramTable = deepseek41::admitTableFormat("per_layer_token_embd.weight", ggufToTensorType(static_cast<GGUFTensorType>(m.engram.tableType)));
        // The table rows of one token lie together, layer by layer.
        const auto tokenWords = m.engram.layers.size() * rowWords, layerWords = static_cast<std::size_t>(policy.engramIndex) * rowWords;
        a.engramNativeStride = 4 * tokenWords;
        bind(a.engramNative, BufferId::DSV41_ENGRAM_NATIVE, kINT32, 1, rows_ * tokenWords - layerWords, Access::Read, "engram_native", layerWords);
        scratch(a.engramRows, count(m.engram.rowsPerLayer(), m.engram.rowElements), "engram_rows", scratch_.engramRows, Access::Private);
        scratch(a.engramProjected, count(kStreams + 1, m.hidden), "engram_projected", scratch_.engramProjected, Access::Private);
        bindMatrix(a.engram, w.engram_kv, (kStreams + 1) * m.hidden, m.engram.rowsPerLayer() * m.engram.rowElements, named("engram_kv.weight"));
        bindGain(a.engramWeight, w.engram_gate.weight, count(kStreams, m.hidden), named("engram_gate.weight"));
    }

    bindMatrix(a.windowKV, w.kv, m.headDim, m.hidden, named("attn_kv.weight"));
    scratch(a.kv, count(m.headDim), "window_kv", scratch_.windowKV);
    bindGain(a.kvGain, w.kv_norm.weight, count(m.headDim), named("attn_kv_a_norm.weight"));
    bind(a.ring, BufferId::DSV41_RING, kINT32, 1, layout_.ringWords(), Access::ReadWrite, "window_ring", layout_.ringOffset(layer));
    if (policy.kind != DeepSeekV41AttentionKind::Window) bindCompressedKV(operation);

    bindMatrix(a.queryDown, w.q_a, m.qLoraRank, m.hidden, named("attn_q_a.weight"));
    scratch(a.queryLow, count(m.qLoraRank), "query_rank", scratch_.queryRank);
    bindGain(a.queryGain, w.q_a_norm.weight, count(m.qLoraRank), named("attn_q_a_norm.weight"));
    bindMatrix(a.queryUp, w.q_b, width, m.qLoraRank, named("attn_q_b.weight"));
    scratch(a.query, count(width), "query", scratch_.query);
    bindGain(a.sinks, w.sinks.weight, count(heads), named("attn_sinks.weight"));
    a.attentionRows = scratch_.attentionRows;
    bind(a.attentionWeights, BufferId::DSV41_SCRATCH, kFP32, count(scratch_.attentionRows), deepseek41::attentionWeightElements(heads, m.window, m.indexerTopK), Access::Private,
         "attention_weights", scratch_.attentionWeights);
    scratch(a.attended, count(width), "attended", scratch_.attended);
    bindMatrix(a.outputDown, w.output_a, low, width / groups, named("attn_output_a.weight"), MatrixSource::Tensor);
    scratch(a.outputLow, count(low), "output_low", scratch_.outputLow);
    bindMatrix(a.outputUp, w.output_b, m.hidden, low, named("attn_output_b.weight"));
    bind(a.output, BufferId::ATTN_PROJ, kFP32, rows_, count(m.hidden), Access::Write, "attention_output");
}

void DeepSeekV41GridStage::bindCompressedKV(const PreAttention &operation)
{
    const auto &m = *params_.model;
    const auto &w = operation.weights;
    const auto &policy = m.layer(operation.layer);
    const auto named = [&](const char *role) { return tensorName(operation.layer, role); };
    const auto scratch = [&]<class T>(T *&slot, std::size_t columns, const char *name, std::size_t offset, Access access = Access::Write) {
        bind(slot, BufferId::DSV41_SCRATCH, kFP32, rows_, columns, access, name, offset);
    };
    const int ordinal = layout_.sourceOrdinal(policy.kvSource);
    require(ordinal >= 0, "a layer reads compressed KV without a source");
    const auto source = static_cast<std::size_t>(ordinal);
    const bool owns = policy.kind == DeepSeekV41AttentionKind::Source, selects = owns || policy.kind == DeepSeekV41AttentionKind::Select;
    const auto access = owns ? Access::ReadWrite : Access::Read;
    auto &a = pre_;
    a.ratio = policy.ratio;
    a.poolRows = layout_.poolRows(source);
    bind(a.kvPool, BufferId::DSV41_KV_POOL, kINT32, 1, layout_.kvPoolOffset(source + 1) - layout_.kvPoolOffset(source), access, "compressed_kv", layout_.kvPoolOffset(source));
    bind(a.shortlist, BufferId::DSV41_SHORTLIST, kINT32, rows_, count(m.indexerTopK), selects ? Access::Write : Access::Read, "shortlist");
    if (selects)
    {
        bind(a.indexPool, BufferId::DSV41_INDEX_POOL, kINT32, 1, layout_.indexPoolOffset(source + 1) - layout_.indexPoolOffset(source), access, "index_keys",
             layout_.indexPoolOffset(source));
        bindMatrix(a.indexQuery, w.index_q_b, m.indexerHeads * m.indexerHeadDim, m.qLoraRank, named("indexer.attn_q_b.weight"));
        scratch(a.indexQueryRow, count(m.indexerHeads, m.indexerHeadDim), "index_query", scratch_.indexQuery);
        bindMatrix(a.indexWeights, w.index_proj, m.indexerHeads, m.hidden, named("indexer.proj.weight"));
        scratch(a.indexWeightRow, count(m.indexerHeads), "index_weights", scratch_.indexWeights);
        const auto pass = [&](float *&slot, std::size_t columns, const char *name, std::size_t offset) {
            bind(slot, BufferId::DSV41_SCRATCH, kFP32, count(scratch_.scoreRows), columns, Access::Private, name, offset);
        };
        a.scoreRows = scratch_.scoreRows;
        a.scoreStride = static_cast<int>(scratch_.scoreStride);
        a.blockStride = static_cast<int>(scratch_.blockStride);
        pass(a.scores, scratch_.scoreStride, "scores", scratch_.scores);
        bind(a.selection, BufferId::DSV41_SCRATCH, kFP32, 1, deepseek41::SelectionScratch::kWords, Access::Private, "selection", scratch_.selection);
        a.candidateUse = policy.publishesCandidates ? CandidateUse::Publish : policy.usesCandidates ? CandidateUse::Restrict : CandidateUse::None;
        identify(static_cast<std::uint64_t>(a.candidateUse));
        if (a.candidateUse == CandidateUse::Publish)
            pass(a.blockScores, scratch_.blockStride, "block_scores", scratch_.blockScores);
        if (a.candidateUse != CandidateUse::None)
            bind(a.candidates, BufferId::DSV41_CANDIDATES, kINT32, rows_, count(m.candidateBlocks), policy.publishesCandidates ? Access::Write : Access::Read, "candidates");
    }
    if (!owns) return;
    bindMatrix(a.compressorKV, w.compressor_kv, m.headDim, m.hidden, named("attn_compressor_kv.weight"));
    scratch(a.compressorKVRow, count(m.headDim), "compressor_kv", scratch_.compressorKV);
    if (policy.ratio > 1)
    {
        bindMatrix(a.compressorScore, w.compressor_gate, m.headDim, m.hidden, named("attn_compressor_gate.weight"));
        scratch(a.compressorScoreRow, count(m.headDim), "compressor_score", scratch_.compressorScore);
        bind(a.carryKV, BufferId::DSV41_CARRY_KV, kFP32, count(policy.ratio), count(m.headDim), Access::ReadWrite, "carry_kv", layout_.carryOffset(source));
        bind(a.carryScore, BufferId::DSV41_CARRY_SCORE, kFP32, count(policy.ratio), count(m.headDim), Access::ReadWrite, "carry_score", layout_.carryOffset(source));
    }
    scratch(a.latent, count(m.headDim), "latent", scratch_.latent, Access::Private);
    bindGain(a.latentGain, w.compressor_norm.weight, count(m.headDim), named("attn_compressor_norm.weight"));
    bindMatrix(a.indexKey, w.index_k, m.indexerHeadDim, m.headDim, named("indexer.attn_k.weight"));
    scratch(a.indexKeyRow, count(m.indexerHeadDim), "index_key", scratch_.indexKey, Access::Private);
    bindGain(a.indexKeyGain, w.index_k_norm.weight, count(m.indexerHeadDim), named("indexer.k_norm.weight"));
}

void DeepSeekV41GridStage::bindPostAttention(const PostAttention &operation)
{
    const auto &m = *params_.model;
    const int layer = operation.layer;
    const auto &policy = m.layer(layer);
    const auto named = [&](const char *role) { return tensorName(layer, role); };
    auto &a = post_;
    identify(static_cast<std::uint64_t>(layer));
    bindPeer(a.peer, true);
    const int sharedWidth = a.sharedWidth = static_cast<int>(share_.shared_width);
    const int limit = layer < m.lastKVSource() ? 0 : m.suffixInputs(layer + 1, m.contextLength);
    bindExtents(a.extents, limit, limit);
    bindTimes(a.times, 2 * layer + 1);
    a.normEps = m.normEps;
    a.hcEps = m.hcEps;
    a.sinkhornIters = m.sinkhornIters;
    bind(a.trunk, BufferId::HIDDEN_STATE, kFP32, rows_, count(kStreams, m.hidden), Access::ReadWrite, "streams");
    bind(a.attention, BufferId::ATTN_PROJ, kFP32, rows_, count(m.hidden), Access::Read, "block");
    bind(a.attentionPost, BufferId::DSV41_POST, kFP32, rows_, kStreams, Access::Read, "attention_write_weights");
    bind(a.attentionComb, BufferId::DSV41_COMB, kFP32, rows_, kStreams * kStreams, Access::Read, "attention_stream_mixing");
    bind(a.normalized, BufferId::NORMALIZED, kFP32, rows_, count(m.hidden), Access::Write, "stream_read");
    bindGain(a.normGain, operation.norm, count(m.hidden), named("ffn_norm.weight"));
    bindMixer(a.mixer, operation.mixer, named("hc_ffn"), Access::ReadWrite);

    bindMatrix(a.router, operation.router, m.experts, m.hidden, named("ffn_gate_inp.weight"), MatrixSource::Tensor);
    bindGain(a.routerBias, operation.routerBias, count(m.experts), named("exp_probs_b.bias"));
    a.routeScale = m.routeScale;
    bind(a.routerLogits, BufferId::DSV41_SCRATCH, kFP32, rows_, count(m.experts), Access::Write, "router_logits", scratch_.routerLogits);
    bind(a.routeIds, BufferId::DSV41_FFN_OUTPUT, kFP32, rows_, count(m.expertsUsed), Access::Write, "route_ids", ffn_.routeIds);
    bind(a.routeWeights, BufferId::DSV41_FFN_OUTPUT, kFP32, rows_, count(m.expertsUsed), Access::Write, "route_weights", ffn_.routeWeights);
    borrow(operation.runtime, "expert placement");
    a.runtime = operation.runtime;
    identify(static_cast<std::uint64_t>(a.countsRoutes = operation.countedRoutes != nullptr));
    if (params_.chunk)
    {
        bind(a.expertRows, BufferId::DSV41_SCRATCH, kFP32, count(m.experts), count(deepseek41::expertRowWords(static_cast<int>(rows_))), Access::Private, "expert_rows", scratch_.expertRows);
        bind(a.expertFirst, BufferId::DSV41_SCRATCH, kFP32, 2, count(m.experts + 1), Access::Private, "expert_first", scratch_.expertFirst);
        bind(a.routeOrder, BufferId::DSV41_SCRATCH, kFP32, rows_, count(m.expertsUsed), Access::Private, "route_order", scratch_.routeOrder);
    }
    else
    {
        bind(a.experts, BufferId::DSV41_SCRATCH, kFP32, 1, 2 * count(m.expertsUsed), Access::Private, "selected_experts", scratch_.experts);
        bind(a.localRoutes, BufferId::DSV41_SCRATCH, kFP32, 1, 1 + count(m.expertsUsed), Access::Private, "routes_of_this_card", scratch_.localRoutes);
    }
    if (operation.hosted) bindHostedExperts(*operation.hosted);
    a.laneCount = static_cast<int>(operation.lanes.size());
    if (a.laneCount) bind(a.laneOffsets, BufferId::DSV41_SCRATCH, kFP32, 1, deepSeekV41LaneOffsetWords(rows_), Access::Private, "lane_offsets", scratch_.laneOffsets);
    for (const auto &lane : operation.lanes)
    {
        identify(MoEOverlayActivationGridLanes::captureIdentity(lane.lane));
        identify(static_cast<std::uint64_t>(lane.stage));
    }
    bind(a.inputCodes, BufferId::DSV41_SCRATCH, kFP32, rows_, count(m.hidden) / 4, Access::Private, "expert_input_codes", scratch_.inputCodes);
    bind(a.inputScales, BufferId::DSV41_SCRATCH, kFP32, rows_, count(m.hidden) / 32, Access::Private, "expert_input_scales", scratch_.inputScales);
    bind(a.activationCodes, BufferId::DSV41_SCRATCH, kFP32, rows_, count(m.expertsUsed, m.expertIntermediate) / 4, Access::Private, "expert_activation_codes",
         scratch_.activationCodes);
    bind(a.activationScales, BufferId::DSV41_SCRATCH, kFP32, rows_, count(m.expertsUsed, m.expertIntermediate) / 32, Access::Private, "expert_activation_scales",
         scratch_.activationScales);
    bind(a.slots, BufferId::DSV41_FFN_OUTPUT, kFP32, rows_, count(m.expertsUsed, m.hidden), Access::Write, "route_outputs", ffn_.slots);
    a.routedLimit = policy.routedSwiGLU.operandLimit();
    a.sharedLimit = policy.sharedSwiGLU.operandLimit();
    identify(a.routedLimit);
    identify(a.sharedLimit);
    bindMatrix(a.sharedGate, operation.sharedGate, sharedWidth, m.hidden, named("ffn_gate_shexp.weight"));
    bindMatrix(a.sharedUp, operation.sharedUp, sharedWidth, m.hidden, named("ffn_up_shexp.weight"));
    bindMatrix(a.sharedDown, operation.sharedDown, m.hidden, sharedWidth, named("ffn_down_shexp.weight"));
    bind(a.sharedGateRow, BufferId::DSV41_SCRATCH, kFP32, rows_, count(sharedWidth), Access::Private, "shared_activation", scratch_.sharedGate);
    bind(a.sharedUpRow, BufferId::DSV41_SCRATCH, kFP32, rows_, count(sharedWidth), Access::Private, "shared_up", scratch_.sharedUp);
    bind(a.shared, BufferId::DSV41_FFN_OUTPUT, kFP32, rows_, count(m.hidden), Access::Write, "shared_output", ffn_.shared);
}

void DeepSeekV41GridStage::bindHostedExperts(const HostedTickets &tickets)
{
    bind(post_.hostedEntries, BufferId::DSV41_SCRATCH, kFP32, 1, 1, Access::Private, "returned_outputs", scratch_.hostedEntries);
    auto dispatch = tickets.dispatch;
    auto returned = tickets.returned;
    require(dispatch.retained_hosted_dispatch && dispatch.ticket_storage && returned.canonical_route_ticket_storage && dispatch.device_id == device() && returned.device_id == device(),
            "experts on the CPU need both tickets of this card");
    // The grid reads and writes its own operands. The endpoints only look whether theirs are large enough and resident.
    auto *const root = dynamic_cast<TensorBase *>(params_.arena->getTensor(BufferId::DSV41_FFN_OUTPUT));
    dispatch.hidden = dynamic_cast<TensorBase *>(params_.arena->getTensor(BufferId::NORMALIZED));
    dispatch.routing_indices = dispatch.routing_weights = returned.output = root;
    for (const void *owner : {static_cast<const void *>(dispatch.ticket_storage.get()), static_cast<const void *>(returned.canonical_route_ticket_storage.get())})
        identify(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(owner)));
    outbound_ = std::make_unique<MoEOverlayTicketPublishStage>(std::move(dispatch));
    inbound_ = std::make_unique<MoEOverlayTicketConsumeStage>(std::move(returned));
}

bool DeepSeekV41GridStage::prepareGraphLaunch(IDeviceContext *context, void *stream)
{
    // Whoever reads the counts between two requests orders the read behind this stream.
    if (const auto *const post = std::get_if<PostAttention>(&params_.operation); post && post->countedRoutes) post->countedRoutes->prepareDecodeHistogramProducerStream(stream);
    return (!outbound_ || outbound_->prepareGraphLaunch(context, stream)) && DeepSeekV41DeviceStage::prepareGraphLaunch(context, stream);
}

void DeepSeekV41GridStage::prepareLaunch()
{
    const bool post = std::holds_alternative<PostAttention>(params_.operation);
    auto &extents = post ? post_.extents : pre_.extents;
    if (params_.chunk)
    {
        extents.rowsAfter = params_.chunk->binding().requestRows ? chunk_words_ + DeepSeekV41ChunkWords::kRowsAfter : nullptr;
        extents.blocks = chunk_words_ + DeepSeekV41ChunkWords::kBlocks + role_;
    }
    if (params_.cards)
    {
        auto &sum = post ? post_.peer : pre_.peer;
        sum.peer = deepseek4::InlineSum::between(*params_.cards, params_.card).bind(device());
        require(params_.cards->announcePeerBank(params_.card, static_cast<std::uint16_t *>(sum.bank)), "the cards have no direct access to each other's memory (peer push)");
    }
    if (outbound_)
    {
        post_.hosted = {outbound_->boundNativeHostedDispatch(), inbound_->boundCanonicalRouteTicket()};
        borrowed_.emplace_back("outputs of the CPU of this rank", post_.hosted.returned.control);
    }
    if (const auto *const operation = std::get_if<PostAttention>(&params_.operation))
    {
        require(operation->lanes.size() <= static_cast<std::size_t>(deepseek41::kMaxExpertLanes), "experts lie on the CPUs of more ranks than the grid has lanes for");
        for (std::size_t l = 0; l < operation->lanes.size(); ++l)
        {
            post_.lanes[l] = MoEOverlayActivationGridLanes::bind(operation->lanes[l].lane, operation->lanes[l].placement, static_cast<std::int32_t>(rows_), operation->lanes[l].stage, operation->layer);
            borrowed_.emplace_back("progress of a lane", post_.lanes[l].dispatch.grant);
        }
    }
    program_ = post ? deepseek41::preparePostGrid(device(), geometry_, post_) : deepseek41::preparePreGrid(device(), geometry_, pre_);
    if (params_.chunk) params_.chunk->sizing(device(), chunk_words_).seal(role_, deepseek41::SizedRows::Layer, extents.inputLimit, program_->work());
}
void DeepSeekV41GridStage::record(void *stream)
{
    if (params_.chunk) program_->record(stream, params_.chunk->sizing(device(), chunk_words_), role_);
    else program_->record(stream);
}

deepseek41::GridResources DeepSeekV41GridStage::resources() const
{
    require(program_ != nullptr, "the grid is not prepared");
    return program_->resources();
}

ComputeStageType DeepSeekV41GridStage::type() const
{
    return std::visit(Overload{
        [](const PreAttention &) { return ComputeStageType::DEEPSEEK_V41_PRE_ATTENTION; },
        [](const PostAttention &) { return ComputeStageType::DEEPSEEK_V41_POST_ATTENTION; },
        [](const ReadHead &) { return ComputeStageType::DEEPSEEK_V41_HEAD_READ; }}, params_.operation);
}

std::string DeepSeekV41GridStage::name() const
{
    return std::visit(Overload{
        [](const PreAttention &a) { return "deepseek41_pre_grid_L" + std::to_string(a.layer); },
        [](const PostAttention &a) { return "deepseek41_post_grid_L" + std::to_string(a.layer); },
        [](const ReadHead &) { return std::string("deepseek41_head_grid"); }}, params_.operation);
}

std::size_t DeepSeekV41GridStage::estimatedFlops() const
{
    const auto &m = *params_.model;
    const auto hidden = count(m.hidden), width = count(m.heads, m.headDim), low = count(m.outputGroups, m.outputLoraRank), inner = count(m.expertIntermediate);
    return std::visit(Overload{
        [&](const PreAttention &a) {
            const auto keys = count(m.window + (m.layer(a.layer).ratio ? m.indexerTopK : 0));
            return 2 * (hidden * count(m.qLoraRank + m.headDim) + count(m.qLoraRank) * width + 2 * keys * width + width * count(m.outputLoraRank) + low * hidden +
                        deepseek41::kMixOutputs * kStreams * hidden);
        },
        [&](const PostAttention &) {
            return 2 * (hidden * count(m.experts) + 3 * hidden * inner * count(m.expertsUsed + 1) + deepseek41::kMixOutputs * kStreams * hidden);
        },
        [&](const ReadHead &) { return 4 * kStreams * hidden; }}, params_.operation);
}
} // namespace llaminar2

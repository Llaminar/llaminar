/**
 * @file DeepSeekV41PreAttentionStage.cpp
 * @brief Bind one layer's operands to its invocation and launch it.
 */
#include "DeepSeekV41PreAttentionStage.h"

#include "../../../../kernels/KernelFactory.h"
#include "../../../../models/deepseek41/DeepSeekV41EngramLookup.h"
#include "../../../../tensors/Tensors.h"

#include <stdexcept>
#include <utility>

namespace llaminar2
{
namespace
{
std::size_t count(int a, int b = 1) { return static_cast<std::size_t>(a) * static_cast<std::size_t>(b); }

const DeepSeekV41LayerPolicy &policyOf(const DeepSeekV41PreAttentionStage::Params &p)
{
    if (!p.model || !p.arena || !p.rows.valid() || p.contextTokens <= 0)
        throw std::invalid_argument("DeepSeek-V4.1 attention half needs its model, arena, context and rows");
    return p.model->layer(p.layer);
}

deepseek4::WeightFormat groupedFormat(const TensorBase &weight)
{
    switch (weight.native_type())
    {
    case TensorType::FP32: return deepseek4::WeightFormat::FP32;
    case TensorType::BF16: return deepseek4::WeightFormat::BF16;
    case TensorType::Q8_0: return deepseek4::WeightFormat::Q8_0;
    default: throw std::invalid_argument("DeepSeek-V4.1 attn_output_a needs FP32, BF16 or Q8_0"); // The model directory already refused it.
    }
}
} // namespace

DeepSeekV41PreAttentionStage::DeepSeekV41PreAttentionStage(Params params)
    : DeepSeekV41Stage(params.device, *params.arena, params.store), params_(std::move(params)), policy_(policyOf(params_)),
      shared_(llaminar::v2::kernels::KernelFactory::createDeepSeekV4(params_.device))
{
    const auto &m = *params_.model;
    const DeepSeekV41StateLayout layout(DeepSeekV41MemoryGeometry::fromConfig(m), params_.contextTokens);
    const auto scratch = DeepSeekV41PreAttentionScratch::resolve(layout, params_.rows.chunk);
    call_.rows = params_.rows;
    call_.positions = hostInput(params_.positions, count(params_.rows.chunk), "positions");
    call_.hidden = m.hidden;
    call_.heads = m.heads;
    call_.headDim = m.headDim;
    call_.queryRank = m.qLoraRank;
    call_.outputGroups = m.outputGroups;
    call_.outputRank = m.outputLoraRank;
    call_.window = m.window;
    call_.sinkhornIters = m.sinkhornIters;
    call_.normEps = m.normEps;
    call_.hcEps = m.hcEps;
    call_.rope = policy_.rope;
    call_.ratio = policy_.ratio;
    for (const int value : {params_.layer, params_.rows.chunk, params_.rows.inputs, params_.rows.queries, m.window, m.sinkhornIters, policy_.ratio,
                            policy_.rope.ropeDim, params_.contextTokens, static_cast<int>(policy_.kind)})
        identify(static_cast<std::uint64_t>(value));
    for (const float value : {m.normEps, m.hcEps, policy_.rope.base, policy_.rope.factor}) identify(value);

    bindStreams(scratch);
    if (policy_.engramIndex >= 0) bindEngram(scratch);
    const auto &w = params_.weights;
    const int inputs = params_.rows.inputs;
    call_.windowKV = project(w.kv, inputs, BufferId::NORMALIZED, 0, m.hidden, BufferId::DSV41_SCRATCH, scratch.windowKV, m.headDim, "attn_kv");
    call_.kv = f32(BufferId::DSV41_SCRATCH, count(inputs), count(m.headDim), Access::Write, "window_kv", scratch.windowKV);
    call_.kvGain = gain(w.kv_norm.weight, count(m.headDim), "attn_kv_a_norm");
    call_.ring = records(BufferId::DSV41_RING, layout.ringWords(), Access::ReadWrite, "window_ring", layout.ringOffset(params_.layer));
    if (policy_.kind != DeepSeekV41AttentionKind::Window) bindCompressedKV(scratch, layout);
    if (params_.rows.queries > 0) bindQueryAndOutput(scratch);
}

DeepSeekV41PreAttentionStage::~DeepSeekV41PreAttentionStage() = default;

void DeepSeekV41PreAttentionStage::bindStreams(const DeepSeekV41PreAttentionScratch &scratch)
{
    const auto &m = *params_.model;
    const auto &rows = params_.rows;
    const auto width = count(DeepSeekV41Config::kHCMult, m.hidden);
    call_.trunk = f32(BufferId::HIDDEN_STATE, count(rows.chunk), width, policy_.engramIndex >= 0 ? Access::ReadWrite : Access::Read, "streams");
    call_.pre = f32(BufferId::DSV41_PRE, count(rows.chunk), DeepSeekV41Config::kHCMult, rows.queries ? Access::ReadWrite : Access::Read, "read_weights");
    call_.normalized = f32(BufferId::NORMALIZED, count(rows.inputs), count(m.hidden), Access::ReadWrite, "stream_read");
    call_.normGain = gain(params_.norm, count(m.hidden), "attn_norm");
    if (rows.queries == 0) return;
    constexpr int kMix = (2 + DeepSeekV41Config::kHCMult) * DeepSeekV41Config::kHCMult;
    const auto &mixer = params_.weights.hc_attn;
    call_.mix = project(mixer.fn, rows.queries, BufferId::HIDDEN_STATE, count(rows.firstQuery()) * width, static_cast<int>(width),
                        BufferId::DSV41_SCRATCH, scratch.mixes, kMix, "hc_attn_fn");
    call_.mixes = f32(BufferId::DSV41_SCRATCH, count(rows.queries), kMix, Access::Write, "mixes", scratch.mixes);
    call_.mixScale = gain(mixer.scale.weight, 3, "hc_attn_scale");
    call_.mixBase = gain(mixer.base.weight, kMix, "hc_attn_base");
    call_.post = f32(BufferId::DSV41_POST, count(rows.queries), DeepSeekV41Config::kHCMult, Access::Write, "write_weights");
    call_.comb = f32(BufferId::DSV41_COMB, count(rows.queries), DeepSeekV41Config::kHCMult * DeepSeekV41Config::kHCMult, Access::Write, "stream_mixing");
}

void DeepSeekV41PreAttentionStage::bindEngram(const DeepSeekV41PreAttentionScratch &scratch)
{
    const auto &m = *params_.model;
    const auto &rows = params_.rows;
    const auto &source = params_.engram;
    if (!source.lookup) throw std::invalid_argument("DeepSeek-V4.1 Engram layer has no admitted row table");
    // The host keeps only the tokens before the chunk, so a layer that sees part of a chunk could not hash its first rows.
    if (rows.inputs != rows.chunk) throw std::invalid_argument("DeepSeek-V4.1 Engram layers behind the last KV source are not supported");
    const int width = m.engram.rowsPerLayer() * m.engram.rowElements;
    const auto lookups = count(rows.chunk, m.engram.rowsPerLayer());
    (void)hostInput(source.tokens, count(rows.chunk), "tokens");
    const auto region = [&](std::size_t offset, std::size_t bytes, const char *name) {
        return f32(BufferId::DSV41_SCRATCH, 1, (bytes + 3) / 4, Access::Private, name, offset);
    };
    engram_ids_ = {reinterpret_cast<std::int64_t *>(region(scratch.engramIds, lookups * sizeof(std::int64_t), "engram_ids")), lookups};
    const auto native = lookups * source.lookup->rowBytes();
    engram_native_ = {reinterpret_cast<std::byte *>(region(scratch.engramNative, native, "engram_native")), native};
    engram_rows_ = {region(scratch.engramRows, count(rows.chunk, width) * sizeof(float), "engram_rows"), count(rows.chunk, width)};
    token_history_ = {i32(BufferId::DSV41_TOKEN_HISTORY, 1, source.lookup->historySlots(), Access::ReadWrite, "token_history"), source.lookup->historySlots()};
    identify(static_cast<std::uint64_t>(source.storesHistory));
    call_.engram = project(params_.weights.engram_kv, rows.chunk, BufferId::DSV41_SCRATCH, scratch.engramRows, width, BufferId::DSV41_SCRATCH,
                           scratch.engramProjected, (DeepSeekV41Config::kHCMult + 1) * m.hidden, "engram_kv");
    call_.engramProjected = f32(BufferId::DSV41_SCRATCH, count(rows.chunk), count(DeepSeekV41Config::kHCMult + 1, m.hidden), Access::Private,
                                "engram_projected", scratch.engramProjected);
    call_.engramWeight = gain(params_.weights.engram_gate.weight, count(DeepSeekV41Config::kHCMult, m.hidden), "engram_gate");
}

void DeepSeekV41PreAttentionStage::bindCompressedKV(const DeepSeekV41PreAttentionScratch &scratch, const DeepSeekV41StateLayout &layout)
{
    const auto &m = *params_.model;
    const auto &w = params_.weights;
    const int ordinal = layout.sourceOrdinal(policy_.kvSource), inputs = params_.rows.inputs;
    if (ordinal < 0) throw std::invalid_argument("DeepSeek-V4.1 layer reads compressed KV without a source");
    const auto source = static_cast<std::size_t>(ordinal);
    const bool owns = policy_.kind == DeepSeekV41AttentionKind::Source, selects = owns || policy_.kind == DeepSeekV41AttentionKind::Select;
    const auto access = owns ? Access::ReadWrite : Access::Read;
    call_.poolRows = layout.poolRows(source);
    call_.kvPool = records(BufferId::DSV41_KV_POOL, layout.kvPoolOffset(source + 1) - layout.kvPoolOffset(source), access, "compressed_kv",
                           layout.kvPoolOffset(source));
    if (selects)
        call_.indexPool = records(BufferId::DSV41_INDEX_POOL, layout.indexPoolOffset(source + 1) - layout.indexPoolOffset(source), access, "index_keys",
                                  layout.indexPoolOffset(source));
    call_.indexDim = m.indexerHeadDim;
    if (params_.rows.queries > 0)
    {
        call_.topK = m.indexerTopK;
        call_.shortlist = i32(BufferId::DSV41_SHORTLIST, count(params_.rows.chunk), count(m.indexerTopK), selects ? Access::Write : Access::Read, "shortlist");
        if (selects) bindShortlist(scratch);
    }
    if (!owns) return; // Without queries a source still compresses and indexes its rows for later chunks.
    call_.compressorKV = project(w.compressor_kv, inputs, BufferId::NORMALIZED, 0, m.hidden, BufferId::DSV41_SCRATCH, scratch.compressorKV, m.headDim,
                                 "attn_compressor_kv");
    call_.compressorKVRows = f32(BufferId::DSV41_SCRATCH, count(inputs), count(m.headDim), Access::Write, "compressor_kv", scratch.compressorKV);
    if (policy_.ratio > 1)
    {
        call_.compressorScore = project(w.compressor_gate, inputs, BufferId::NORMALIZED, 0, m.hidden, BufferId::DSV41_SCRATCH, scratch.compressorScore,
                                        m.headDim, "attn_compressor_gate");
        call_.compressorScoreRows = f32(BufferId::DSV41_SCRATCH, count(inputs), count(m.headDim), Access::Write, "compressor_score", scratch.compressorScore);
        call_.carryKV = f32(BufferId::DSV41_CARRY_KV, count(policy_.ratio), count(m.headDim), Access::ReadWrite, "carry_kv", layout.carryOffset(source));
        call_.carryScore = f32(BufferId::DSV41_CARRY_SCORE, count(policy_.ratio), count(m.headDim), Access::ReadWrite, "carry_score", layout.carryOffset(source));
    }
    // A chunk of n rows completes at most n groups at ratio 1 and (n + 1) / 2 at ratio 2.
    const int groups = (inputs + policy_.ratio - 1) / policy_.ratio;
    call_.latent = f32(BufferId::DSV41_SCRATCH, count(groups), count(m.headDim), Access::Private, "latent", scratch.latent);
    call_.latentGain = gain(w.compressor_norm.weight, count(m.headDim), "attn_compressor_norm");
    call_.indexKey = project(w.index_k, groups, BufferId::DSV41_SCRATCH, scratch.latent, m.headDim, BufferId::DSV41_SCRATCH, scratch.indexKey,
                             m.indexerHeadDim, "indexer.attn_k");
    call_.indexKeyRows = f32(BufferId::DSV41_SCRATCH, count(groups), count(m.indexerHeadDim), Access::Private, "index_key", scratch.indexKey);
    call_.indexKeyGain = gain(w.index_k_norm.weight, count(m.indexerHeadDim), "indexer.k_norm");
}

void DeepSeekV41PreAttentionStage::bindShortlist(const DeepSeekV41PreAttentionScratch &scratch)
{
    const auto &m = *params_.model;
    const auto &rows = params_.rows;
    call_.indexHeads = m.indexerHeads;
    call_.indexQuery = project(params_.weights.index_q_b, rows.queries, BufferId::DSV41_SCRATCH, scratch.queryRank, m.qLoraRank, BufferId::DSV41_SCRATCH,
                               scratch.indexQuery, m.indexerHeads * m.indexerHeadDim, "indexer.attn_q_b");
    call_.indexQueryRows = f32(BufferId::DSV41_SCRATCH, count(rows.queries), count(m.indexerHeads, m.indexerHeadDim), Access::Write, "index_query",
                               scratch.indexQuery);
    call_.indexWeights = project(params_.weights.index_proj, rows.queries, BufferId::NORMALIZED, count(rows.inputs - rows.queries, m.hidden), m.hidden,
                                 BufferId::DSV41_SCRATCH, scratch.indexWeights, m.indexerHeads, "indexer.proj");
    call_.indexWeightRows = f32(BufferId::DSV41_SCRATCH, count(rows.queries), count(m.indexerHeads), Access::Write, "index_weights", scratch.indexWeights);
    call_.scoreRows = scratch.scoreRows;
    call_.scores = f32(BufferId::DSV41_SCRATCH, count(scratch.scoreRows), scratch.scoreStride, Access::Private, "scores", scratch.scores);
    call_.candidateUse = policy_.publishesCandidates ? deepseek41::CandidateUse::Publish
                         : policy_.usesCandidates    ? deepseek41::CandidateUse::Restrict
                                                     : deepseek41::CandidateUse::None;
    identify(static_cast<std::uint64_t>(call_.candidateUse));
    if (call_.candidateUse == deepseek41::CandidateUse::None) return;
    call_.candidateBlocks = m.candidateBlocks;
    call_.candidateBlockSize = m.candidateBlockSize;
    call_.candidates = i32(BufferId::DSV41_CANDIDATES, count(rows.chunk), count(m.candidateBlocks), policy_.publishesCandidates ? Access::Write : Access::Read,
                           "candidates");
}

void DeepSeekV41PreAttentionStage::bindQueryAndOutput(const DeepSeekV41PreAttentionScratch &scratch)
{
    const auto &m = *params_.model;
    const auto &w = params_.weights;
    const int queries = params_.rows.queries, width = m.heads * m.headDim, low = m.outputGroups * m.outputLoraRank;
    call_.queryDown = project(w.q_a, queries, BufferId::NORMALIZED, count(params_.rows.inputs - queries, m.hidden), m.hidden, BufferId::DSV41_SCRATCH,
                              scratch.queryRank, m.qLoraRank, "attn_q_a");
    call_.queryLow = f32(BufferId::DSV41_SCRATCH, count(queries), count(m.qLoraRank), Access::Write, "query_rank", scratch.queryRank);
    call_.queryGain = gain(w.q_a_norm.weight, count(m.qLoraRank), "attn_q_a_norm");
    call_.queryUp = project(w.q_b, queries, BufferId::DSV41_SCRATCH, scratch.queryRank, m.qLoraRank, BufferId::DSV41_SCRATCH, scratch.query, width, "attn_q_b");
    call_.query = f32(BufferId::DSV41_SCRATCH, count(queries), count(width), Access::Write, "query", scratch.query);
    call_.sinks = gain(w.sinks.weight, count(m.heads), "attn_sinks");
    call_.attended = f32(BufferId::DSV41_SCRATCH, count(queries), count(width), Access::Write, "attended", scratch.attended);
    call_.outputDown = native(w.output_a.weight, "attn_output_a");
    call_.outputDownFormat = groupedFormat(*w.output_a.weight);
    call_.outputLow = f32(BufferId::DSV41_SCRATCH, count(queries), count(low), Access::Write, "output_low", scratch.outputLow);
    call_.outputUp = project(w.output_b, queries, BufferId::DSV41_SCRATCH, scratch.outputLow, low, BufferId::ATTN_PROJ, 0, m.hidden, "attn_output_b");
}

bool DeepSeekV41PreAttentionStage::execute(IDeviceContext *context)
{
    requireContext(context);
    if (policy_.engramIndex >= 0)
    {
        const std::span tokens(params_.engram.tokens, count(params_.rows.chunk));
        const auto &lookup = *params_.engram.lookup;
        lookup.rowIds(policy_.engramIndex, tokens, call_.positions[0], token_history_, engram_ids_);
        lookup.gather(engram_ids_, engram_native_, engram_rows_);
        if (params_.engram.storesHistory) lookup.storeHistory(tokens, call_.positions[0], token_history_);
    }
    deepseek41::cpuPreAttention(call_, *shared_, getWorkspace());
    return true;
}

std::size_t DeepSeekV41PreAttentionStage::estimatedFlops() const
{
    const auto &m = *params_.model;
    const auto inputs = count(params_.rows.inputs), queries = count(params_.rows.queries), width = count(m.heads, m.headDim);
    const auto projections = inputs * m.hidden * m.headDim * (policy_.kind == DeepSeekV41AttentionKind::Source ? 3u : 1u) +
        queries * (count(m.hidden, m.qLoraRank) + m.qLoraRank * width + width * m.outputLoraRank + count(m.outputGroups * m.outputLoraRank, m.hidden));
    return 2 * (projections + queries * width * count(m.window + (policy_.ratio ? m.indexerTopK : 0)));
}
} // namespace llaminar2

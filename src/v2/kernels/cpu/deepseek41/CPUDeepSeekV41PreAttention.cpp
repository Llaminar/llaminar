/**
 * @file CPUDeepSeekV41PreAttention.cpp
 * @brief CPU composition of the attention half from the primitives of DeepSeekV41Kernels.h and prepared projections.
 */
#include "kernels/deepseek41/DeepSeekV41PreAttention.h"

#include "tensors/TensorKernels.h"
#include "tensors/Tensors.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace llaminar2::deepseek41
{
namespace
{
void require(bool condition, const char *message)
{
    if (!condition) throw std::invalid_argument(std::string("DeepSeek-V4.1 attention half: ") + message);
}
std::size_t at(int row, int width) { return static_cast<std::size_t>(row) * static_cast<std::size_t>(width); }

/** @brief Compress the completed groups and publish their KV record and index key. */
void publishCompressed(const PreAttentionInvocation &a, RowSpan inputs, DeviceWorkspaceManager *workspace)
{
    cpuProject(a.compressorKV, inputs.rows, workspace);
    if (a.ratio > 1) cpuProject(a.compressorScore, inputs.rows, workspace);
    cpuCompress({.span = inputs, .ratio = a.ratio, .dim = a.headDim, .eps = a.normEps, .kv = a.compressorKVRows, .score = a.compressorScoreRows,
                 .carryKV = a.carryKV, .carryScore = a.carryScore, .gain = a.latentGain, .latent = a.latent});
    cpuProject(a.indexKey, inputs.endGroup(a.ratio) - inputs.firstGroup(a.ratio), workspace);
    PublishArgs record{.span = inputs, .ratio = a.ratio, .dim = a.indexDim, .poolRows = a.poolRows, .record = PublishArgs::Record::IndexKey,
                       .gain = a.indexKeyGain, .eps = a.normEps, .rope = a.rope, .values = a.indexKeyRows, .pool = a.indexPool};
    cpuPublish(record);
    record.dim = a.headDim;
    record.record = PublishArgs::Record::CompressedKV;
    record.gain = nullptr; // The latent is normalized already.
    record.values = a.latent;
    record.pool = a.kvPool;
    cpuPublish(record);
}
} // namespace

void cpuProject(const Projection &p, int rows, DeviceWorkspaceManager *workspace)
{
    require(p.engine && p.input && p.output && p.inputs > 0 && p.outputs > 0 && rows >= 0, "a projection is not bound");
    if (rows == 0) return;
    const std::vector<ITensorGemm::TensorProjectionDesc> one{{p.engine, p.output, p.outputs}};
    const auto independent = p.engine->beginVerifierDecodeEquivalentScope(std::nullopt);
    if (!p.engine->multiply_fused_verifier_rows_decode_equivalent(p.input, one, rows, p.inputs, nullptr, workspace))
        throw std::runtime_error("DeepSeek-V4.1 attention half: a prepared projection engine rejected its rows");
}

void cpuPreAttention(const PreAttentionInvocation &a, deepseek4::IDeepSeekV4Kernels &shared, DeviceWorkspaceManager *workspace)
{
    require(a.rows.valid() && a.positions && a.trunk && a.pre && a.normalized && a.ring && a.kv, "operands are incomplete");
    for (int r = 1; r < a.rows.chunk; ++r) require(a.positions[r] == a.positions[0] + r, "a chunk needs consecutive positions");
    const RowSpan inputs{a.positions[0] + a.rows.firstInput(), a.rows.inputs}, queries{a.positions[0] + a.rows.firstQuery(), a.rows.queries};
    const int skipped = a.rows.inputs - a.rows.queries;
    float *const trunk = a.trunk + at(a.rows.firstInput(), 4 * a.hidden), *const x = a.normalized;

    if (a.engram)
    {
        cpuProject(a.engram, inputs.rows, workspace);
        cpuEngramWrite({.rows = inputs.rows, .hidden = a.hidden, .eps = a.normEps, .projected = a.engramProjected, .weight = a.engramWeight, .trunk = trunk});
    }
    cpuHCRead({.rows = inputs.rows, .hidden = a.hidden, .eps = a.normEps, .trunk = trunk, .pre = a.pre + at(a.rows.firstInput(), 4),
               .gain = a.normGain, .output = x});
    if (a.ownsKV()) publishCompressed(a, inputs, workspace);
    cpuProject(a.windowKV, inputs.rows, workspace);
    cpuHeads({.span = inputs, .heads = 1, .dim = a.headDim, .normalize = true, .eps = a.normEps, .gain = a.kvGain, .rope = a.rope,
              .rounding = HeadRounding::WindowKV, .data = a.kv});

    if (queries.rows > 0)
    {
        cpuProject(a.queryDown, queries.rows, workspace);
        cpuHeads({.span = queries, .heads = 1, .dim = a.queryRank, .normalize = true, .eps = a.normEps, .gain = a.queryGain, .rope = {.ropeDim = 0},
                  .data = a.queryLow});
        cpuProject(a.queryUp, queries.rows, workspace);
        cpuHeads({.span = queries, .heads = a.heads, .dim = a.headDim, .rope = a.rope, .data = a.query});
        std::int32_t *const shortlist = a.shortlist + at(a.rows.firstQuery(), a.topK);
        if (a.selects())
        {
            cpuProject(a.indexQuery, queries.rows, workspace);
            cpuHeads({.span = queries, .heads = a.indexHeads, .dim = a.indexDim, .rope = a.rope, .rounding = HeadRounding::IndexKey, .data = a.indexQueryRows});
            cpuProject(a.indexWeights, queries.rows, workspace);
            cpuShortlist({.span = queries, .heads = a.indexHeads, .dim = a.indexDim, .ratio = a.ratio, .topK = a.topK, .poolRows = a.poolRows,
                          .query = a.indexQueryRows, .weights = a.indexWeightRows,
                          .weightScale = 1.0f / std::sqrt(static_cast<float>(a.indexDim * a.indexHeads)), .pool = a.indexPool, .use = a.candidateUse,
                          .candidateBlocks = a.candidateBlocks, .blockSize = a.candidateBlockSize,
                          .candidates = a.candidates ? a.candidates + at(a.rows.firstQuery(), a.candidateBlocks) : nullptr, .scoreRows = a.scoreRows, .scores = a.scores,
                          .selected = shortlist});
        }
        cpuAttention({.queries = queries, .keys = inputs, .heads = a.heads, .dim = a.headDim, .window = a.window, .topK = a.ratio ? a.topK : 0,
                      .scale = 1.0f / std::sqrt(static_cast<float>(a.headDim)), .rope = a.rope, .query = a.query, .chunkKV = a.kv, .ring = a.ring,
                      .pool = a.kvPool, .selected = shortlist, .sinks = a.sinks, .output = a.attended});
        shared.groupedProjection({.extent = {queries.rows}, .groups = a.outputGroups, .rank = a.outputRank, .groupWidth = a.heads * a.headDim / a.outputGroups,
                                  .format = a.outputDownFormat, .weight = a.outputDown, .input = a.attended, .output = a.outputLow}, nullptr);
        cpuProject(a.outputUp, queries.rows, workspace);
        // The read above was the last use of the previous weights; the mixer replaces them for the FFN read.
        cpuProject(a.mix, queries.rows, workspace);
        cpuHCMix({.rows = queries.rows, .hidden = a.hidden, .sinkhornIters = a.sinkhornIters, .normEps = a.normEps, .hcEps = a.hcEps,
                  .trunk = trunk + at(skipped, 4 * a.hidden), .mixes = a.mixes, .scale = a.mixScale, .base = a.mixBase,
                  .nextPre = a.pre + at(a.rows.firstQuery(), 4), .post = a.post, .comb = a.comb});
    }
    cpuWindowStore({.span = inputs, .dim = a.headDim, .window = a.window, .kv = a.kv, .ring = a.ring});
}
} // namespace llaminar2::deepseek41

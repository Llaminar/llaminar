/**
 * @file Test__DeepSeekV41GridAdmission.cpp
 * @brief What the GPU grids of a DeepSeek-V4.1 layer accept, without a GPU: geometry, formats, operands and live rows.
 */
#include "DeepSeekV41MetadataFixture.h"
#include "kernels/deepseek41/DeepSeekV41Grids.h"
#include "models/deepseek41/DeepSeekV41Config.h"

#include <gtest/gtest.h>

#include <functional>

using namespace llaminar2;
using namespace llaminar2::deepseek41;

namespace
{
/** @brief Message of the refusal, or an empty text when the call is accepted. */
std::string refusal(const std::function<void()> &call)
{
    try { call(); }
    catch (const std::invalid_argument &error) { return error.what(); }
    return {};
}
#define EXPECT_REFUSED(text, ...) EXPECT_NE(refusal([&] { __VA_ARGS__; }).find(text), std::string::npos) << refusal([&] { __VA_ARGS__; })

alignas(64) std::uint8_t storage[4096];
template <class T> T *somewhere() { return reinterpret_cast<T *>(storage); }
GridMatrix matrix(MatrixFormat format = MatrixFormat::BF16) { return {somewhere<void>(), format == MatrixFormat::Q8Planes ? somewhere<void>() : nullptr, format}; }

GridMixer mixer()
{
    auto *f = somewhere<float>();
    return {f, f, f, f, f, f, f};
}
/** @brief A complete reusing layer. */
PreGridArguments reuse()
{
    auto *f = somewhere<float>();
    PreGridArguments a;
    a.extents = {.position = somewhere<std::int32_t>(), .capacity = 1};
    a.kind = PreGridKind::Reuse;
    a.prologue = {.slots = f, .shared = f, .post = f, .comb = f};
    a.trunk = a.normalized = a.kv = a.queryLow = a.query = a.attentionWeights = a.attended = a.outputLow = a.output = f;
    a.normGain = a.kvGain = a.queryGain = a.sinks = f;
    a.mixer = mixer();
    a.sinkhornIters = 20;
    a.windowKV = a.queryDown = a.queryUp = a.outputDown = a.outputUp = matrix();
    a.ring = a.kvPool = somewhere<std::uint8_t>();
    a.ratio = 2;
    a.poolRows = 8;
    a.shortlist = somewhere<std::int32_t>();
    return a;
}
PreGridArguments select()
{
    auto a = reuse();
    a.kind = PreGridKind::Select;
    a.indexQuery = a.indexWeights = matrix();
    a.indexPool = somewhere<std::uint8_t>();
    a.indexQueryRow = a.indexWeightRow = a.scores = somewhere<float>();
    a.selection = somewhere<std::uint32_t>();
    a.candidateUse = CandidateUse::Restrict;
    a.candidates = somewhere<std::int32_t>();
    return a;
}
PreGridArguments source()
{
    auto a = select();
    a.kind = PreGridKind::Source;
    a.candidateUse = CandidateUse::None;
    a.compressorKV = a.compressorScore = a.indexKey = matrix();
    a.compressorKVRow = a.compressorScoreRow = a.carryKV = a.carryScore = a.latent = a.indexKeyRow = somewhere<float>();
    a.latentGain = a.indexKeyGain = somewhere<float>();
    return a;
}
PostGridArguments post()
{
    auto *f = somewhere<float>();
    PostGridArguments a;
    a.extents = {.position = somewhere<std::int32_t>(), .capacity = 1};
    a.trunk = a.normalized = a.routerLogits = a.routeIds = a.routeWeights = a.inputScales = a.activationScales = a.slots = a.sharedGateRow = a.sharedUpRow = a.shared = f;
    a.attention = a.attentionPost = a.attentionComb = a.normGain = a.routerBias = f;
    a.mixer = mixer();
    a.sinkhornIters = 20;
    a.router = a.sharedGate = a.sharedUp = a.sharedDown = matrix();
    a.runtime = somewhere<DeviceMoELayerRuntime>();
    a.experts = somewhere<const void *>();
    a.localRoutes = somewhere<std::int32_t>();
    a.inputCodes = a.activationCodes = somewhere<std::int8_t>();
    return a;
}
} // namespace

TEST(DeepSeekV41GridAdmission, OnlyCompiledGeometriesAreAdmitted)
{
    EXPECT_EQ(admitGridGeometry(GridShape::of<ReleaseGeometry>()), GridGeometry::Release);
    EXPECT_EQ(admitGridGeometry(GridShape::of<TinyGeometry>()), GridGeometry::Tiny);
    auto shape = GridShape::of<ReleaseGeometry>();
    shape.window = 256;
    EXPECT_REFUSED("no grid is compiled for window 256; the released model has 128", (void)admitGridGeometry(shape));
    shape = GridShape::of<ReleaseGeometry>();
    shape.engramInputs = 3072;
    EXPECT_REFUSED("n-gram row width 3072", (void)admitGridGeometry(shape));
}

TEST(DeepSeekV41GridAdmission, FormatsAreNamedWithTheirTensor)
{
    EXPECT_EQ(admitDenseFormat("t", TensorType::FP32), MatrixFormat::FP32);
    EXPECT_EQ(admitDenseFormat("t", TensorType::BF16), MatrixFormat::BF16);
    EXPECT_EQ(admitDenseFormat("t", TensorType::Q8_0), MatrixFormat::Q8Planes);
    EXPECT_EQ(admitDenseFormat("t", TensorType::Q8_0, true), MatrixFormat::Q8Blocks);
    for (const auto type : {TensorType::FP16, TensorType::Q4_0, TensorType::Q6_K, TensorType::MXFP4})
        EXPECT_REFUSED(std::string("blk.3.attn_q_b.weight is ") + tensorTypeName(type) + "; dense matrices need FP32, BF16 or Q8_0",
                       (void)admitDenseFormat("blk.3.attn_q_b.weight", type));
    EXPECT_EQ(admitTableFormat("t", TensorType::Q8_0), MatrixFormat::Q8Blocks);
    EXPECT_REFUSED("per_layer_token_embd.weight is Q4_0; the n-gram table needs FP32, BF16 or Q8_0", (void)admitTableFormat("per_layer_token_embd.weight", TensorType::Q4_0));
    admitExpertFormat("blk.0.ffn_gate_exps.weight", TensorType::MXFP4);
    for (const auto type : {TensorType::FP32, TensorType::BF16, TensorType::Q8_0, TensorType::Q4_K})
        EXPECT_REFUSED(std::string("blk.0.ffn_gate_exps.weight is ") + tensorTypeName(type) + "; routed experts need MXFP4", admitExpertFormat("blk.0.ffn_gate_exps.weight", type));
}

TEST(DeepSeekV41GridAdmission, PreGridNamesWhatItsKindMissesOrCannotUse)
{
    for (const auto &complete : {reuse(), select(), source()}) EXPECT_EQ(refusal([&] { admitPreGrid(complete); }), "");
    const auto refused = [](PreGridArguments a, const std::function<void(PreGridArguments &)> &change, const char *text) {
        change(a);
        EXPECT_REFUSED(text, admitPreGrid(a));
    };
    refused(reuse(), [](auto &a) { a.extents.capacity = 4; }, "a decode step has exactly one row");
    refused(reuse(), [](auto &a) { a.extents.position = nullptr; }, "positions is not bound");
    refused(reuse(), [](auto &a) { a.extents.inputLimit = 5; a.extents.queryLimit = 6; }, "queries of a layer must be among its inputs");
    refused(reuse(), [](auto &a) { a.trunk += 1; }, "streams is not aligned to 16 bytes");
    refused(reuse(), [](auto &a) { a.prologue.shared = nullptr; }, "shared expert output is not bound");
    refused(reuse(), [](auto &a) { a.prologue.embedding = somewhere<float>(); }, "the first layer has no previous FFN");
    refused(reuse(), [](auto &a) { a.queryUp = {}; }, "attn_q_b is not bound");
    refused(reuse(), [](auto &a) { a.queryUp = matrix(MatrixFormat::Q8Blocks); }, "attn_q_b needs prepared Q8_0 planes");
    refused(reuse(), [](auto &a) { a.outputDown = matrix(MatrixFormat::Q8Planes); }, "attn_output_a needs FP32, BF16 or the published Q8_0 blocks");
    refused(reuse(), [](auto &a) { a.shortlist = nullptr; }, "shortlist is not bound");
    refused(reuse(), [](auto &a) { a.ratio = 4; }, "ratio 1 or 2");
    refused(reuse(), [](auto &a) { a.compressorKV = matrix(); }, "a compressor has no use in a reusing layer");
    refused(reuse(), [](auto &a) { a.indexQuery = matrix(); }, "an index query has no use in a reusing layer");
    refused(reuse(), [](auto &a) { a.sinkhornIters = 0; }, "mixer policy is invalid");
    refused(reuse(), [](auto &a) { a.kind = PreGridKind::Window; }, "compressed KV has no use in a window layer");
    refused(select(), [](auto &a) { a.candidates = nullptr; }, "candidates is not bound");
    refused(select(), [](auto &a) { a.candidateUse = CandidateUse::Publish; }, "only a KV source publishes candidate blocks");
    refused(select(), [](auto &a) { a.selection = nullptr; }, "selection counts is not bound");
    refused(source(), [](auto &a) { a.carryKV = nullptr; }, "KV carry is not bound");
    refused(source(), [](auto &a) { a.ratio = 1; }, "attn_compressor_gate has no use in a ratio 1 layer");
    refused(source(), [](auto &a) { a.engram = matrix(); }, "n-gram rows is not bound");
    refused(source(), [](auto &a) {
        a.engram = matrix();
        a.engramRows = a.engramProjected = somewhere<float>();
        a.engramNative = somewhere<std::byte>();
        a.engramNativeStride = 64;
        a.engramTable = MatrixFormat::Q8Blocks;
        a.engramWeight = somewhere<float>();
        a.extents.inputLimit = a.extents.queryLimit = 3;
    }, "n-gram layers behind the last KV source are not supported");
}

TEST(DeepSeekV41GridAdmission, PostGridNamesWhatItMisses)
{
    EXPECT_EQ(refusal([] { admitPostGrid(post()); }), "");
    const auto refused = [](const std::function<void(PostGridArguments &)> &change, const char *text) {
        auto a = post();
        change(a);
        EXPECT_REFUSED(text, admitPostGrid(a));
    };
    refused([](auto &a) { a.runtime = nullptr; }, "expert placement is not bound");
    refused([](auto &a) { a.router = {}; }, "ffn_gate_inp is not bound");
    refused([](auto &a) { a.sharedDown = matrix(MatrixFormat::Q8Blocks); }, "ffn_down_shexp needs prepared Q8_0 planes");
    refused([](auto &a) { a.routeScale = 0; }, "route scale and operand limits are invalid");
    refused([](auto &a) { a.extents.inputLimit = 4; a.extents.queryLimit = 3; }, "reads and writes the same rows");
    refused([](auto &a) { a.attention = nullptr; }, "attention output is not bound");
    refused([](auto &a) { a.localRoutes = nullptr; }, "routes of this card is not bound");
    refused([](auto &a) { a.hosted.dispatch.consumer_count = 1; }, "the tickets of the experts on the CPU are incomplete");
}

/** @brief A chunk needs scratch for whole passes and the sets of an expert's rows instead of the counters and descriptors of a decode step. */
TEST(DeepSeekV41GridAdmission, ChunksNameWhatTheyMiss)
{
    const auto chunk = [](auto a) {
        a.extents.capacity = 2048;
        a.extents.chunk = true;
        a.extents.rows = a.extents.rowsAfter = somewhere<std::int32_t>();
        return a;
    };
    auto pre = chunk(select());
    pre.selection = nullptr;
    pre.scoreRows = 64;
    pre.scoreStride = pre.poolRows;
    pre.blockStride = 4;
    EXPECT_EQ(refusal([&] { admitPreGrid(pre); }), "");
    auto broken = pre;
    broken.scoreStride = pre.poolRows - 1;
    EXPECT_REFUSED("a chunk needs score scratch for whole rows", admitPreGrid(broken));
    broken = pre;
    broken.attentionRows = 0;
    EXPECT_REFUSED("attention needs scratch for at least one row", admitPreGrid(broken));
    auto ffn = chunk(post());
    EXPECT_REFUSED("expert row sets is not bound", admitPostGrid(ffn));
    ffn.experts = nullptr;
    ffn.expertRows = somewhere<std::uint32_t>();
    ffn.expertFirst = ffn.routeOrder = somewhere<std::int32_t>();
    EXPECT_EQ(refusal([&] { admitPostGrid(ffn); }), "");
}

/** @brief A launch grows with its rows up to what the card keeps resident, and has no block without rows. */
TEST(DeepSeekV41GridAdmission, LaunchesFollowTheLiveRows)
{
    constexpr LaunchWork work{.denseTiles = 10, .denseRows = 4, .rowTiles = 3, .resident = 264};
    EXPECT_EQ(work.blocks(0), 0);
    EXPECT_EQ(work.blocks(1), 10);
    EXPECT_EQ(work.blocks(4), 12);
    EXPECT_EQ(work.blocks(5), 20);
    EXPECT_EQ(work.blocks(80), 240);
    EXPECT_EQ(work.blocks(2048), 264);
    static_assert(LaunchWork{.denseTiles = 1 << 20, .rowTiles = 1 << 20, .resident = 7}.blocks(1 << 20) == 7);
    ChunkExtentWords words{.position = somewhere<std::int32_t>(), .rows = somewhere<std::int32_t>(), .capacity = 8, .nextCapacity = 8};
    EXPECT_REFUSED("no backend sizes the launches of a chunk", (void)prepareChunkSizing(DeviceId::rocm(0), words));
    words.requestRows = somewhere<std::int32_t>();
    EXPECT_REFUSED("needs its first position and its length", (void)prepareChunkSizing(DeviceId::rocm(0), words));
    words.requestPosition = somewhere<std::int32_t>();
    EXPECT_REFUSED("the rows behind the chunk have no place", (void)prepareChunkSizing(DeviceId::rocm(0), words));
}

TEST(DeepSeekV41GridAdmission, BackendsWithoutGridsAreRefused)
{
    EXPECT_REFUSED("no grid exists for", (void)preparePreGrid(DeviceId::cpu(), GridGeometry::Tiny, reuse()));
    EXPECT_REFUSED("no grid exists for", (void)preparePostGrid(DeviceId::rocm(0), GridGeometry::Tiny, post()));
}

/** @brief The device derives the rows of a layer from its limit; they must be the rows of the CPU graph for every chunk. */
TEST(DeepSeekV41GridAdmission, DeviceRowsAreTheRowsOfTheGraph)
{
    const DeepSeekV41Config model(test::deepSeekV41MetadataFixture());
    for (int layer = 0; layer <= model.layers; ++layer)
    {
        const int limit = layer <= model.lastKVSource() ? 0 : model.suffixInputs(layer, std::numeric_limits<int>::max());
        for (int rows = 1; rows <= 40; ++rows)
            for (int after = 0; after <= 80; ++after) ASSERT_EQ(trailingRows(limit, rows, after), model.chunkInputs(layer, rows, after)) << layer << " " << rows << " " << after;
    }
}

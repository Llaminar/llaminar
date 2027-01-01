/**
 * @file Test__CUDADeepSeekV41Grids.cpp
 * @brief The CUDA grids of one DeepSeek-V4.1 layer, for the release and the tiny geometry, against the CPU primitives and FP64.
 *
 * Bytes must be equal where a stored format or the expert contract demands it: records, index scores and selections, mixer products,
 * stream writes and routed experts. The other stages must be within FP32 rounding of FP64. A repeated launch over restored state must
 * reproduce every byte of every buffer.
 */
#include "DeepSeekV41GridFixture.h"

#include "execution/compute_stages/stages/MoEExpertComputeStage.h"
#include "kernels/KernelFactory.h"
#include "kernels/deepseek41/DeepSeekV41EngramExchange.h"
#include "mocks/MockComputeStage.h"
#include "models/deepseek41/DeepSeekV41Config.h"
#include "utils/CPUExpertStageTestAdmission.h"
#include "utils/CPUProjectionTestWorkspace.h"

#include <iostream>

namespace llaminar2::deepseek41::cuda_grid
{
void replayRecords(int dim, int record, float *values, std::uint8_t *records, int bytes, int vectors, void *stream);
void replayCosines(const float *angles, float *cosine, float *sine, int count, void *stream);
} // namespace llaminar2::deepseek41::cuda_grid

using namespace llaminar2;
using namespace llaminar2::test;
using namespace llaminar2::test::deepseek41;

namespace
{
#include "deepseek41_release_hash.inc"
constexpr float kNormEps = 1e-6f, kHCEps = 1e-6f;
constexpr int kSinkhorn = 20;

void expectClose(const char *stage, double error, double limit)
{
    std::cout << "    " << stage << ": " << error << "\n";
    EXPECT_LT(error, limit) << stage;
}
template <class T> void expectSame(const char *stage, const std::vector<T> &actual, const std::vector<T> &expected)
{
    ASSERT_EQ(actual.size(), expected.size()) << stage;
    std::size_t differ = 0, first = 0;
    for (std::size_t i = 0; i < actual.size(); ++i)
        if (std::memcmp(&actual[i], &expected[i], sizeof(T)) != 0 && differ++ == 0) first = i;
    EXPECT_EQ(differ, 0u) << stage << ": first at " << first << ", " << +actual[first] << " instead of " << +expected[first];
}
/** @brief Every grid fits its registers and shared memory, two blocks per processor, without private memory. */
void expectResources(const char *grid, const IGridProgram &program)
{
    const auto r = program.resources();
    std::cout << "    resources " << grid << ": " << r.blocks << " blocks of " << r.threads << ", " << r.registers << " registers, " << r.sharedBytes << " shared bytes, " << r.privateBytes
              << " private bytes, " << r.blocksPerProcessor << " blocks per processor\n";
    EXPECT_EQ(r.privateBytes, 0u);
    EXPECT_GE(r.blocksPerProcessor, 2u);
}
/** @brief Repeat a launch from the same state: equal bytes everywhere and nothing outside a buffer. */
void expectReplay(GridFixture &f, const IGridProgram &program, const std::map<std::string, std::vector<std::uint8_t>> &before)
{
    const auto after = f.snapshot();
    for (int repeat = 0; repeat < 3; ++repeat)
    {
        f.restore(before);
        f.run(program);
        for (const auto &[name, bytes] : f.snapshot()) ASSERT_EQ(bytes, after.at(name)) << name << ", repeat " << repeat;
    }
    f.expectGuards();
}
std::vector<float> writtenStreams(const std::vector<float> &trunk, const std::vector<float> &block, const std::vector<float> &post, const std::vector<float> &comb)
{
    std::vector<float> out(trunk.size());
    llaminar::v2::kernels::KernelFactory::createDeepSeekV4(DeviceId::cpu())->hcWrite(
        {.extent = {1}, .hidden = static_cast<int>(block.size()), .block = block.data(), .post = post.data(), .comb = comb.data(), .trunk = trunk.data(), .output = out.data()}, nullptr);
    return out;
}
template <class T> std::vector<double> asDouble(const std::vector<T> &v) { return {v.begin(), v.end()}; }

struct Mixer
{
    std::vector<float> weight, scale, base;
    template <class G> static Mixer make(GridFixture &f, GridMixer &grid, const std::string &name)
    {
        Mixer m{f.normal(24u * 4 * G::hidden, 1.0f / std::sqrt(4.0f * G::hidden)), f.gain(3), f.normal(24)};
        grid.weight = f.upload(name + "_fn", m.weight);
        grid.scale = f.upload(name + "_scale", m.scale);
        grid.base = f.upload(name + "_base", m.base);
        grid.products = f.buffer<float>(name + "_products", kMixStride);
        return m;
    }
    void check(const GridFixture &f, const std::vector<float> &trunk, const std::string &name, const std::string &pre, const std::string &post, const std::string &comb) const
    {
        std::vector<float> products(24), a(4), b(4), c(16);
        cpuHCMix({.rows = 1, .hidden = static_cast<int>(trunk.size() / 4), .sinkhornIters = kSinkhorn, .normEps = kNormEps, .hcEps = kHCEps, .trunk = trunk.data(), .weight = weight.data(),
                  .mixes = products.data(), .scale = scale.data(), .base = base.data(), .nextPre = a.data(), .post = b.data(), .comb = c.data()});
        auto actual = f.read(name + "_products");
        actual.resize(24);
        expectSame("mixer products (CPU bytes)", actual, products);
        const MixerValues exact(trunk, weight, scale, base, kNormEps, kHCEps, kSinkhorn);
        expectClose("read weights", relativeError(f.read(pre).data(), exact.pre), 1e-6);
        expectClose("write weights", relativeError(f.read(post).data(), exact.post), 1e-6);
        expectClose("stream mixing", relativeError(f.read(comb).data(), exact.comb), 1e-6);
    }
};

struct PreCase
{
    const char *name;
    PreGridKind kind;
    int ratio, position;
    bool engram, first;
    CandidateUse use;
};

template <class G> void replayPreGrid(const PreCase &c, TensorType dense, int poolRows)
{
    SCOPED_TRACE(std::string(c.name) + ", position " + std::to_string(c.position) + ", " + tensorTypeName(dense));
    std::cout << "  " << c.name << " " << tensorTypeName(dense) << " position " << c.position << "\n";
    GridFixture f(100 + static_cast<unsigned>(c.position));
    PreGridArguments a;
    a.kind = c.kind;
    a.normEps = kNormEps;
    a.hcEps = kHCEps;
    a.sinkhornIters = kSinkhorn;
    a.extents = {.position = f.upload("position", std::vector<std::int32_t>{c.position}), .capacity = 1};
    const auto rope = c.ratio == 0 ? RopePolicy::make(G::ropeDim, 1e4f, 0, 1, 32, 1) : RopePolicy::make(G::ropeDim, 1.6e5f, 65536, 16, 32, 1);
    for (int i = 0; i < G::ropeDim / 2; ++i) a.frequencies[i] = ropeFrequency(rope, i);

    // Streams and what the previous FFN left.
    const auto trunk = f.normal(4u * G::hidden, 3), slots = f.normal(static_cast<std::size_t>(G::routes) * G::hidden), shared = f.normal(G::hidden),
               embedding = f.normal(G::hidden), pre = f.gain(4), post = f.gain(4), comb = f.gain(16), normGain = f.gain(G::hidden);
    a.trunk = f.upload("trunk", trunk);
    a.mixer.pre = f.upload("pre", pre);
    a.prologue.post = f.upload("post", post);
    a.prologue.comb = f.upload("comb", comb);
    a.mixer.post = static_cast<float *>(f.buffers.at("post")->data());
    a.mixer.comb = static_cast<float *>(f.buffers.at("comb")->data());
    if (c.first) a.prologue.embedding = f.upload("embedding", embedding);
    else
    {
        a.prologue.slots = f.upload("slots", slots);
        a.prologue.shared = f.upload("shared", shared);
    }
    a.normalized = f.buffer<float>("normalized", G::hidden);
    a.normGain = f.upload("norm_gain", normGain);
    const auto mixer = Mixer::make<G>(f, a.mixer, "mixer");

    // N-gram rows.
    auto engramRows = f.normal(G::engramInputs);
    const auto engramWeight = f.gain(4u * G::hidden);
    TestMatrix engram;
    if (c.engram)
    {
        engram = f.matrix("engram_kv", 5 * G::hidden, G::engramInputs, dense);
        a.engram = engram.grid;
        // The released table is Q8_0; the tiny model's rows are narrower than a block and stay FP32.
        if (G::engramInputs % 256 == 0)
        {
            std::vector<std::uint8_t> raw(static_cast<std::size_t>(G::engramInputs) / 32 * sizeof(Q8_0Block));
            auto *block = reinterpret_cast<Q8_0Block *>(raw.data());
            for (int i = 0; i < G::engramInputs; ++i)
            {
                if (i % 32 == 0) block[i / 32].d = static_cast<std::uint16_t>(0x2C00 + f.random() % 1024);
                block[i / 32].qs[i % 32] = static_cast<std::int8_t>(static_cast<int>(f.random() % 255) - 127);
                engramRows[i] = deepseek4::math::halfToFloat(block[i / 32].d) * static_cast<float>(block[i / 32].qs[i % 32]);
            }
            a.engramNative = reinterpret_cast<const std::byte *>(f.upload("engram_native", raw));
            a.engramTable = MatrixFormat::Q8Blocks;
        }
        else
        {
            a.engramNative = reinterpret_cast<const std::byte *>(f.upload("engram_native", engramRows));
            a.engramTable = MatrixFormat::FP32;
        }
        a.engramNativeStride = f.buffers.at("engram_native")->bytes();
        a.engramRows = f.buffer<float>("engram_rows", G::engramInputs);
        a.engramProjected = f.buffer<float>("engram_projected", 5u * G::hidden);
        a.engramWeight = f.upload("engram_gate", engramWeight);
    }

    // Raw window, query and output.
    constexpr WindowKVFormat window{G::headDim};
    constexpr CompressedKVFormat compressed{G::headDim};
    constexpr IndexKeyFormat indexFormat{G::indexDim};
    constexpr int kWidth = G::heads * G::headDim, kLow = G::outputGroups * G::outputRank;
    std::vector<std::uint8_t> ring(static_cast<std::size_t>(G::window) * window.bytes(), 0xA5);
    for (int p = std::max(0, c.position - G::window); p < c.position; ++p)
    {
        const auto row = f.normal(G::headDim);
        window.pack(row.data(), ring.data() + static_cast<std::size_t>(p % G::window) * window.bytes());
    }
    a.ring = f.upload("ring", ring);
    const auto windowKV = f.matrix("attn_kv", G::headDim, G::hidden, dense), queryDown = f.matrix("attn_q_a", G::queryRank, G::hidden, dense),
               queryUp = f.matrix("attn_q_b", kWidth, G::queryRank, dense), outputDown = f.matrix("attn_output_a", kLow, kWidth / G::outputGroups, dense, true),
               outputUp = f.matrix("attn_output_b", G::hidden, kLow, dense);
    const auto kvGain = f.gain(G::headDim), queryGain = f.gain(G::queryRank), sinks = f.normal(G::heads);
    a.windowKV = windowKV.grid;
    a.queryDown = queryDown.grid;
    a.queryUp = queryUp.grid;
    a.outputDown = outputDown.grid;
    a.outputUp = outputUp.grid;
    a.kvGain = f.upload("kv_gain", kvGain);
    a.queryGain = f.upload("query_gain", queryGain);
    a.heads = G::heads;
    a.outputGroups = G::outputGroups;
    a.sinks = f.upload("sinks", sinks);
    a.kv = f.buffer<float>("kv", G::headDim);
    a.queryLow = f.buffer<float>("query_low", G::queryRank);
    a.query = f.buffer<float>("query", kWidth);
    a.attentionWeights = f.buffer<float>("attention_weights", attentionWeightElements(G::heads, G::window, G::topK));
    a.attended = f.buffer<float>("attended", kWidth);
    a.outputLow = f.buffer<float>("output_low", kLow);
    a.output = f.buffer<float>("output", G::hidden);

    // Compressed entries before this row.
    const bool owns = c.kind == PreGridKind::Source, selects = owns || c.kind == PreGridKind::Select;
    const bool closes = c.ratio && (c.position + 1) % c.ratio == 0;
    const int visible = c.ratio ? (c.position + 1) / c.ratio : 0, stored = owns && closes ? visible - 1 : visible;
    std::vector<std::uint8_t> kvPool, indexPool;
    std::vector<std::int32_t> shortlist(G::topK, -1), candidates(G::candidateBlocks, -1);
    std::vector<float> carryKV, carryScore, latentGain, keyGain;
    TestMatrix compressorKV, compressorScore, indexKey, indexQuery, indexWeights;
    if (c.ratio)
    {
        ASSERT_LE(visible, poolRows);
        a.ratio = c.ratio;
        a.poolRows = poolRows;
        kvPool.assign(static_cast<std::size_t>(poolRows) * compressed.bytes(), 0xA5);
        indexPool.assign(static_cast<std::size_t>(poolRows) * indexFormat.bytes(), 0xA5);
        for (int e = 0; e < stored; ++e)
        {
            compressed.pack(f.normal(G::headDim).data(), kvPool.data() + static_cast<std::size_t>(e) * compressed.bytes());
            // Equal keys give exact ties; the lower entry must win.
            auto key = f.normal(G::indexDim);
            if (e % 7 == 3) indexFormat.pack(std::vector<float>(G::indexDim, 0.5f).data(), indexPool.data() + static_cast<std::size_t>(e) * indexFormat.bytes());
            else indexFormat.pack(key.data(), indexPool.data() + static_cast<std::size_t>(e) * indexFormat.bytes());
        }
        a.kvPool = f.upload("kv_pool", kvPool);
        if (!selects)
            for (int i = 0; i < std::min(G::topK, visible); ++i) shortlist[i] = visible <= G::topK ? i : i * (visible / G::topK);
        a.shortlist = f.upload("shortlist", shortlist);
    }
    if (owns)
    {
        compressorKV = f.matrix("attn_compressor_kv", G::headDim, G::hidden, dense);
        indexKey = f.matrix("indexer.attn_k", G::indexDim, G::headDim, dense);
        a.compressorKV = compressorKV.grid;
        a.indexKey = indexKey.grid;
        a.compressorKVRow = f.buffer<float>("compressor_kv", G::headDim);
        a.latent = f.buffer<float>("latent", G::headDim);
        a.indexKeyRow = f.buffer<float>("index_key", G::indexDim);
        latentGain = f.gain(G::headDim);
        keyGain = f.gain(G::indexDim);
        a.latentGain = f.upload("latent_gain", latentGain);
        a.indexKeyGain = f.upload("index_key_gain", keyGain);
        if (c.ratio > 1)
        {
            compressorScore = f.matrix("attn_compressor_gate", G::headDim, G::hidden, dense);
            a.compressorScore = compressorScore.grid;
            a.compressorScoreRow = f.buffer<float>("compressor_score", G::headDim);
            carryKV = f.normal(static_cast<std::size_t>(c.ratio) * G::headDim);
            carryScore = f.normal(static_cast<std::size_t>(c.ratio) * G::headDim);
            a.carryKV = f.upload("carry_kv", carryKV);
            a.carryScore = f.upload("carry_score", carryScore);
        }
    }
    if (selects)
    {
        indexQuery = f.matrix("indexer.attn_q_b", G::indexHeads * G::indexDim, G::queryRank, dense);
        indexWeights = f.matrix("indexer.proj", G::indexHeads, G::hidden, dense);
        a.indexQuery = indexQuery.grid;
        a.indexWeights = indexWeights.grid;
        a.indexPool = f.upload("index_pool", indexPool);
        a.indexQueryRow = f.buffer<float>("index_query", static_cast<std::size_t>(G::indexHeads) * G::indexDim);
        a.indexWeightRow = f.buffer<float>("index_weights", G::indexHeads);
        a.scores = f.buffer<float>("scores", poolRows);
        a.blockScores = f.buffer<float>("block_scores", (poolRows + G::candidateBlockSize - 1) / G::candidateBlockSize);
        a.selection = f.buffer<std::uint32_t>("selection", SelectionScratch::kWords);
        a.candidateUse = c.use;
        if (c.use == CandidateUse::Restrict)
        {
            // Every second block and the newest one.
            const int blocks = (visible + G::candidateBlockSize - 1) / G::candidateBlockSize;
            int used = 0;
            for (int b = blocks % 2 ? 0 : 1; b < blocks && used < G::candidateBlocks; b += blocks > G::candidateBlocks ? 2 : 1) candidates[used++] = b;
            candidates[used - 1] = blocks - 1;
        }
        if (c.use != CandidateUse::None) a.candidates = f.upload("candidates", candidates);
    }

    const auto program = preparePreGrid(DeviceId::cuda(0), admitGridGeometry(GridShape::of<G>()), a);
    expectResources(c.name, *program);
    const auto before = f.snapshot();
    f.run(*program);

    // Previous FFN, n-gram write and read.
    std::vector<float> written(trunk.size()), readWeights = pre;
    if (c.first)
    {
        for (int j = 0; j < 4; ++j) std::copy(embedding.begin(), embedding.end(), written.begin() + j * G::hidden);
        readWeights = {1, 0, 0, 0};
    }
    else
    {
        std::vector<float> block(G::hidden);
        for (int d = 0; d < G::hidden; ++d)
        {
            volatile float sum = 0;
            for (int r = 0; r < G::routes; ++r) sum = sum + slots[r * G::hidden + d];
            block[d] = sum + shared[d];
        }
        written = writtenStreams(trunk, block, post, comb);
    }
    const auto streams = f.read("trunk");
    if (!c.engram) expectSame("streams (CPU bytes)", streams, written);
    else
    {
        expectSame("decoded n-gram rows", f.read("engram_rows"), engramRows);
        const auto projected = f.read("engram_projected");
        expectClose("n-gram projection", relativeError(projected.data(), engram.times(engramRows.data())), 5e-7);
        std::vector<double> exact(trunk.size());
        for (int s = 0; s < 4; ++s)
        {
            double dot = 0, own = 0, other = 0;
            const float *h = written.data() + s * G::hidden, *key = projected.data() + s * G::hidden, *value = projected.data() + 4 * G::hidden, *w = engramWeight.data() + s * G::hidden;
            for (int d = 0; d < G::hidden; ++d) { dot += static_cast<double>(h[d]) * w[d] * key[d]; own += static_cast<double>(h[d]) * h[d]; other += static_cast<double>(key[d]) * key[d]; }
            const double match = dot / std::sqrt((own / G::hidden + kNormEps) * (other / G::hidden + kNormEps)) / std::sqrt(static_cast<double>(G::hidden));
            const double gate = 1 / (1 + std::exp(-std::copysign(std::sqrt(std::max(std::abs(match), 1e-6)), match)));
            for (int d = 0; d < G::hidden; ++d) exact[s * G::hidden + d] = h[d] + gate * value[d];
        }
        expectClose("streams after the n-gram write", relativeError(streams.data(), exact), 2e-7);
    }
    std::vector<double> mixed(G::hidden);
    for (int d = 0; d < G::hidden; ++d)
        for (int j = 0; j < 4; ++j) mixed[d] += static_cast<double>(readWeights[j]) * streams[j * G::hidden + d];
    const auto x = f.read("normalized");
    expectClose("stream read", relativeError(x.data(), normalized(mixed, normGain, kNormEps)), 2e-7);
    mixer.check(f, streams, "mixer", "pre", "post", "comb");

    // Window record and query.
    auto exactKV = normalized(windowKV.times(x.data()), kvGain, kNormEps);
    rotated(exactKV.data(), G::headDim, G::ropeDim, a.frequencies, c.position, false);
    const auto kv = f.read("kv");
    std::vector<float> nearest(exactKV.begin(), exactKV.end());
    std::vector<std::uint8_t> record(window.bytes(), 0xA5); // Padding keeps the poison of the ring.
    window.pack(nearest.data(), record.data());
    int moved = 0;
    for (int i = 0; i < G::headDim; ++i) moved += window.value(record.data(), i) != kv[i];
    EXPECT_LE(moved, 1) << "window values away from the rounded FP64 value";
    const auto newRing = f.read<std::uint8_t>("ring");
    window.pack(kv.data(), record.data());
    const auto *slot = newRing.data() + static_cast<std::size_t>(c.position % G::window) * window.bytes();
    expectSame("window record (CPU bytes)", std::vector<std::uint8_t>(slot, slot + window.bytes()), record);
    for (int i = 0; i < G::headDim; ++i) ASSERT_EQ(window.value(slot, i), kv[i]) << i;
    for (std::size_t i = 0; i < ring.size(); ++i)
        if (i / window.bytes() != static_cast<std::size_t>(c.position % G::window)) ASSERT_EQ(newRing[i], ring[i]) << "another window slot changed";
    const auto low = f.read("query_low"), query = f.read("query");
    expectClose("query rank row", relativeError(low.data(), normalized(queryDown.times(x.data()), queryGain, kNormEps)), 1e-6);
    auto exactQuery = queryUp.times(low.data());
    for (int h = 0; h < G::heads; ++h) rotated(exactQuery.data() + h * G::headDim, G::headDim, G::ropeDim, a.frequencies, c.position, false);
    expectClose("query", relativeError(query.data(), exactQuery), 1e-6);

    // Compressor.
    if (owns)
    {
        const auto rowKV = f.read("compressor_kv");
        expectClose("compressor KV", relativeError(rowKV.data(), compressorKV.times(x.data())), 1e-6);
        std::vector<float> rowScore;
        if (c.ratio > 1)
        {
            rowScore = f.read("compressor_score");
            expectClose("compressor score", relativeError(rowScore.data(), compressorScore.times(x.data())), 1e-6);
        }
        if (closes)
        {
            std::vector<double> pooled(G::headDim);
            for (int d = 0; d < G::headDim; ++d)
                if (c.ratio == 1) pooled[d] = rowKV[d];
                else
                {
                    const double w0 = std::exp(static_cast<double>(carryScore[d]) - rowScore[d]);
                    pooled[d] = (w0 * carryKV[d] + rowKV[d]) / (w0 + 1);
                }
            const auto latent = f.read("latent");
            expectClose("latent", relativeError(latent.data(), normalized(pooled, latentGain, kNormEps)), 3e-7);
            // The CPU publishes the records from the same latent and the same key projection.
            const RowSpan span{c.position, 1};
            auto expectedKV = kvPool, expectedIndex = indexPool;
            PublishArgs publish{.span = span, .ratio = c.ratio, .dim = G::headDim, .poolRows = poolRows, .rope = rope, .values = latent.data(), .pool = expectedKV.data()};
            cpuPublish(publish);
            expectSame("compressed records (CPU bytes)", f.read<std::uint8_t>("kv_pool"), expectedKV);
            const auto keyRow = f.read("index_key");
            expectClose("index key projection", relativeError(keyRow.data(), indexKey.times(latent.data())), 1e-6);
            publish.dim = G::indexDim;
            publish.record = PublishArgs::Record::IndexKey;
            publish.gain = keyGain.data();
            publish.eps = kNormEps;
            publish.values = keyRow.data();
            publish.pool = expectedIndex.data();
            cpuPublish(publish);
            expectSame("index records (CPU bytes)", f.read<std::uint8_t>("index_pool"), expectedIndex);
        }
        else
        {
            const auto slot = static_cast<std::size_t>(c.position % c.ratio) * G::headDim;
            const auto kept = f.read("carry_kv"), keptScore = f.read("carry_score");
            EXPECT_TRUE(std::equal(rowKV.begin(), rowKV.end(), kept.begin() + slot) && std::equal(rowScore.begin(), rowScore.end(), keptScore.begin() + slot)) << "open group";
            expectSame("compressed records", f.read<std::uint8_t>("kv_pool"), kvPool);
            expectSame("index records", f.read<std::uint8_t>("index_pool"), indexPool);
        }
    }
    // Shortlist: the CPU selection from the same queries, weights and records.
    if (selects)
    {
        const auto rows = f.read("index_query"), weights = f.read("index_weights");
        auto exact = indexQuery.times(low.data());
        std::vector<float> rounded(exact.size());
        for (int h = 0; h < G::indexHeads; ++h)
        {
            rotated(exact.data() + h * G::indexDim, G::indexDim, G::ropeDim, a.frequencies, c.position, false);
            std::vector<float> head(exact.begin() + h * G::indexDim, exact.begin() + (h + 1) * G::indexDim);
            std::vector<std::uint8_t> packed(indexFormat.bytes());
            indexFormat.pack(head.data(), packed.data());
            for (int i = 0; i < G::indexDim; ++i) rounded[h * G::indexDim + i] = indexFormat.value(packed.data(), i);
        }
        int differ = 0;
        for (std::size_t i = 0; i < rounded.size(); ++i) differ += rounded[i] != rows[i];
        EXPECT_LE(differ, 1) << "index query values away from the rounded FP64 value";
        expectClose("index weights", relativeError(weights.data(), indexWeights.times(x.data())), 1e-6);
        const auto pool = f.read<std::uint8_t>("index_pool");
        std::vector<std::int32_t> selected(G::topK), blocks = candidates;
        ShortlistArgs s{.span = {c.position, 1}, .heads = G::indexHeads, .dim = G::indexDim, .ratio = c.ratio, .topK = G::topK, .poolRows = poolRows, .query = rows.data(), .weights = weights.data(),
                        .weightScale = 1.0f / std::sqrt(static_cast<float>(G::indexDim * G::indexHeads)), .pool = pool.data(), .use = c.use, .candidateBlocks = G::candidateBlocks,
                        .blockSize = G::candidateBlockSize, .candidates = blocks.data(), .scoreRows = 1, .selected = selected.data()};
        std::vector<float> scores(s.scoreStride());
        s.scores = scores.data();
        cpuShortlist(s);
        shortlist = f.read<std::int32_t>("shortlist");
        expectSame("shortlist (CPU)", shortlist, selected);
        if (c.use == CandidateUse::None) // Otherwise the CPU reuses its score scratch.
        {
            auto actual = f.read("scores");
            actual.resize(visible);
            scores.resize(visible);
            expectSame("index scores (CPU bytes)", actual, scores);
        }
        if (c.use == CandidateUse::Publish) expectSame("candidate blocks (CPU)", f.read<std::int32_t>("candidates"), blocks);
    }

    // Attention: FP64 from the stored keys, then the official rounding.
    const auto pool = c.ratio ? f.read<std::uint8_t>("kv_pool") : std::vector<std::uint8_t>{};
    std::vector<double> keys;
    const auto addKey = [&](auto format, const std::uint8_t *at) { for (int i = 0; i < G::headDim; ++i) keys.push_back(format.value(at, i)); };
    for (int p = std::max(0, c.position - G::window + 1); p <= c.position; ++p) addKey(window, newRing.data() + static_cast<std::size_t>(p % G::window) * window.bytes());
    for (int i = 0; c.ratio && i < G::topK && shortlist[i] >= 0; ++i) addKey(compressed, pool.data() + static_cast<std::size_t>(shortlist[i]) * compressed.bytes());
    const int count = static_cast<int>(keys.size() / G::headDim);
    const auto attended = f.read("attended");
    int steps = 0;
#pragma omp parallel for reduction(+ : steps)
    for (int h = 0; h < G::heads; ++h)
    {
        std::vector<double> logits(count), out(G::headDim);
        double top = sinks[h], sum = 0;
        for (int k = 0; k < count; ++k)
        {
            for (int d = 0; d < G::headDim; ++d) logits[k] += query[h * G::headDim + d] * keys[static_cast<std::size_t>(k) * G::headDim + d];
            logits[k] /= std::sqrt(static_cast<double>(G::headDim));
            top = std::max(top, logits[k]);
        }
        for (int k = 0; k < count; ++k) sum += logits[k] = std::exp(logits[k] - top);
        sum += std::exp(sinks[h] - top);
        for (int k = 0; k < count; ++k)
            for (int d = 0; d < G::headDim; ++d) out[d] += logits[k] / sum * keys[static_cast<std::size_t>(k) * G::headDim + d];
        rotated(out.data(), G::headDim, G::ropeDim, a.frequencies, c.position, true);
        std::vector<float> value(out.begin(), out.end());
        std::vector<std::uint8_t> packed(window.bytes());
        window.pack(value.data(), packed.data());
        for (int d = 0; d < G::headDim; ++d) steps += window.value(packed.data(), d) != attended[h * G::headDim + d];
    }
    std::cout << "    attention: " << count << " keys, " << steps << " of " << kWidth << " values another rounding step\n";
    EXPECT_LE(steps, 1 + kWidth / 10000) << "attention output away from the rounded FP64 value";
    const auto rank = f.read("output_low");
    expectClose("output rank row", relativeError(rank.data(), outputDown.times(attended.data(), G::outputRank)), 1e-6);
    expectClose("attention partial", relativeError(f.read("output").data(), outputUp.times(rank.data())), 1e-6);
    expectReplay(f, *program, before);
}

template <class G> void replayPostGrid(TensorType dense, unsigned seed)
{
    SCOPED_TRACE(tensorTypeName(dense));
    std::cout << "  post " << tensorTypeName(dense) << "\n";
    GridFixture f(seed);
    PostGridArguments a;
    a.normEps = kNormEps;
    a.hcEps = kHCEps;
    a.sinkhornIters = kSinkhorn;
    a.routeScale = 2.5f;
    a.routedLimit = a.sharedLimit = 0.4f;
    a.sharedWidth = G::expertWidth;
    a.extents = {.position = f.upload("position", std::vector<std::int32_t>{17}), .capacity = 1};
    const auto trunk = f.normal(4u * G::hidden, 3), attention = f.normal(G::hidden), post = f.gain(4), comb = f.gain(16), pre = f.gain(4), gain = f.gain(G::hidden), bias = f.normal(G::experts, 0.05f);
    a.trunk = f.upload("trunk", trunk);
    a.attention = f.upload("attention", attention);
    a.attentionPost = f.upload("attention_post", post);
    a.attentionComb = f.upload("attention_comb", comb);
    a.mixer.pre = f.upload("pre", pre);
    a.mixer.post = f.buffer<float>("post", 4);
    a.mixer.comb = f.buffer<float>("comb", 16);
    a.normalized = f.buffer<float>("normalized", G::hidden);
    a.normGain = f.upload("norm_gain", gain);
    const auto mixer = Mixer::make<G>(f, a.mixer, "mixer");
    const auto router = f.matrix("ffn_gate_inp", G::experts, G::hidden, dense == TensorType::Q8_0 ? TensorType::FP32 : dense),
               gate = f.matrix("ffn_gate_shexp", G::expertWidth, G::hidden, dense), up = f.matrix("ffn_up_shexp", G::expertWidth, G::hidden, dense),
               down = f.matrix("ffn_down_shexp", G::hidden, G::expertWidth, dense);
    a.router = router.grid;
    a.sharedGate = gate.grid;
    a.sharedUp = up.grid;
    a.sharedDown = down.grid;
    a.routerBias = f.upload("bias", bias);
    a.routerLogits = f.buffer<float>("logits", G::experts);
    a.routeIds = f.buffer<float>("ids", G::routes);
    a.routeWeights = f.buffer<float>("weights", G::routes);
    a.experts = f.buffer<const void *>("selected", G::routes);
    a.localRoutes = f.buffer<std::int32_t>("local_routes", 1 + G::routes);
    a.inputCodes = f.buffer<std::int8_t>("input_codes", G::hidden);
    a.inputScales = f.buffer<float>("input_scales", G::hidden / 32);
    a.activationCodes = f.buffer<std::int8_t>("activation_codes", static_cast<std::size_t>(G::routes) * G::expertWidth);
    a.activationScales = f.buffer<float>("activation_scales", static_cast<std::size_t>(G::routes) * G::expertWidth / 32);
    a.slots = f.buffer<float>("slots", static_cast<std::size_t>(G::routes) * G::hidden);
    a.sharedGateRow = f.buffer<float>("shared_gate", G::expertWidth);
    a.sharedUpRow = f.buffer<float>("shared_up", G::expertWidth);
    a.shared = f.buffer<float>("shared", G::hidden);

    ExpertBank<G> bank(f);
    const auto &sources = bank.sources;
    constexpr int kTriples = ExpertBank<G>::kTriples;
    a.runtime = bank.runtime;

    const auto program = preparePostGrid(DeviceId::cuda(0), admitGridGeometry(GridShape::of<G>()), a);
    expectResources("post", *program);
    const auto before = f.snapshot();
    f.run(*program);

    const auto streams = f.read("trunk");
    expectSame("streams (CPU bytes)", streams, writtenStreams(trunk, attention, post, comb));
    std::vector<double> mixed(G::hidden);
    for (int d = 0; d < G::hidden; ++d)
        for (int j = 0; j < 4; ++j) mixed[d] += static_cast<double>(pre[j]) * streams[j * G::hidden + d];
    const auto x = f.read("normalized");
    expectClose("stream read", relativeError(x.data(), normalized(mixed, gain, kNormEps)), 2e-7);
    mixer.check(f, streams, "mixer", "pre", "post", "comb");

    const auto logits = f.read("logits"), ids = f.read("ids"), weights = f.read("weights");
    expectClose("router logits", relativeError(logits.data(), router.times(x.data())), 1e-6);
    std::vector<std::int32_t> expectedIds(G::routes);
    std::vector<float> expectedWeights(G::routes);
    llaminar::v2::kernels::KernelFactory::createDeepSeekV4(DeviceId::cpu())->route({.extent = {1}, .experts = G::experts, .topK = G::routes, .routeScale = a.routeScale, .logits = logits.data(),
        .bias = bias.data(), .ids = expectedIds.data(), .weights = expectedWeights.data()}, nullptr);
    for (int r = 0; r < G::routes; ++r) EXPECT_EQ(static_cast<int>(ids[r]), expectedIds[r]) << "route " << r;
    expectClose("route weights", relativeError(weights.data(), asDouble(expectedWeights)), 3e-7);

    // Shared expert.
    auto g = gate.times(x.data()), u = up.times(x.data());
    for (std::size_t i = 0; i < g.size(); ++i)
    {
        const double limited = std::clamp(u[i], -static_cast<double>(a.sharedLimit), static_cast<double>(a.sharedLimit)), open = std::min(g[i], static_cast<double>(a.sharedLimit));
        g[i] = open / (1 + std::exp(-open)) * limited;
    }
    const auto activation = f.read("shared_gate");
    expectClose("shared activation", relativeError(activation.data(), g), 1e-6);
    expectClose("shared expert", relativeError(f.read("shared").data(), down.times(activation.data())), 1e-6);

    // Routed experts: the production CPU stage with one route of weight one per row.
    constexpr auto routes = static_cast<std::size_t>(G::routes), hidden = static_cast<std::size_t>(G::hidden);
    const auto input = std::make_shared<FP32Tensor>(std::vector{routes, hidden}), output = std::make_shared<FP32Tensor>(std::vector{routes, hidden}),
               chosen = std::make_shared<FP32Tensor>(std::vector{routes, std::size_t{1}}), ones = std::make_shared<FP32Tensor>(std::vector{routes, std::size_t{1}});
    for (std::size_t r = 0; r < routes; ++r)
    {
        std::copy(x.begin(), x.end(), input->mutable_data() + r * hidden);
        chosen->mutable_data()[r] = static_cast<float>(static_cast<int>(ids[r]) % kTriples);
        ones->mutable_data()[r] = 1;
    }
    MoEExpertComputeStage::Params params;
    params.device_id = DeviceId::cpu();
    params.input = input.get();
    params.output = output.get();
    params.routing_indices = chosen.get();
    params.routing_weights = ones.get();
    params.cpu_router_q8_input_publication = CPURouterQ8InputPublicationPolicy::PublishTransportedRows;
    params.d_model = G::hidden;
    params.expert_intermediate = G::expertWidth;
    params.num_experts = kTriples;
    params.top_k = 1;
    params.seq_len = G::routes;
    params.swiglu_activation = ExpertSwiGLUActivationPolicy::fromOperandLimit(a.routedLimit);
    params.service_phase = MoEOverlayServicePhaseHint::Prefill;
    for (int i = 0; i < kTriples; ++i)
    {
        params.expert_gate_views.push_back(sources[3 * i]);
        params.expert_up_views.push_back(sources[3 * i + 1]);
        params.expert_down_views.push_back(sources[3 * i + 2]);
    }
    const auto store = admitCPUExpertStageForTest(params, PhysicalMemoryOwner::PrimaryModelWeights);
    ASSERT_TRUE(MoEExpertComputeStage::prepareExpertGemmEngines(params));
    ExpertGemmRegistry registry;
    publishCPUExpertStageRegistryForTest(params, registry);
    llaminar2::testing::MockDeviceContext context(DeviceId::cpu(), ComputeBackendType::CPU);
    MoEExpertComputeStage stage(params);
    const CPUStageTestWorkspace workspace(stage, G::routes);
    ASSERT_TRUE(stage.execute(&context));
    // The grid hands the outputs on with the weights of their routes, as the CPU service does.
    std::vector<float> weighted(output->data(), output->data() + routes * hidden);
    const auto ofRoute = f.read("weights");
    for (std::size_t i = 0; i < weighted.size(); ++i) weighted[i] *= ofRoute[i / static_cast<std::size_t>(G::hidden)];
    expectSame("routed experts (CPU bytes)", f.read("slots"), weighted);
    expectReplay(f, *program, before);
}

template <class G> std::vector<PreCase> cases(int full, int ratioTwo)
{
    return {{"first window layer", PreGridKind::Window, 0, 3 * G::window + 1, false, true, CandidateUse::None},
            {"window layer at the first token", PreGridKind::Window, 0, 0, false, false, CandidateUse::None},
            {"window layer with n-gram rows", PreGridKind::Window, 0, G::window - 2, true, false, CandidateUse::None},
            {"source closing a group", PreGridKind::Source, 2, 2 * ratioTwo + 1, false, false, CandidateUse::None},
            {"source with an open group", PreGridKind::Source, 2, 2 * ratioTwo, true, false, CandidateUse::None},
            {"source closing its first group", PreGridKind::Source, 2, 1, false, false, CandidateUse::None},
            {"source that publishes candidates", PreGridKind::Source, 1, full, false, false, CandidateUse::Publish},
            {"source whose entries all fit", PreGridKind::Source, 1, G::topK - 2, false, false, CandidateUse::Publish},
            {"selection inside candidates", PreGridKind::Select, 1, full, false, false, CandidateUse::Restrict},
            {"reuse of a shortlist", PreGridKind::Reuse, 2, 2 * ratioTwo + 1, false, false, CandidateUse::None}};
}
} // namespace

/** @brief Stored formats must be the CPU's bytes for the same FP32 input, also at rounding boundaries, zeros and the limits of the scale. */
TEST(CUDADeepSeekV41Grids, RecordsHaveTheCPUBytes)
{
    using namespace llaminar2::deepseek41::cuda_grid;
    GridFixture f(5);
    constexpr int kVectors = 20000;
    const auto check = [&]<class Format>(Format format, int kind) {
        std::vector<float> values(static_cast<std::size_t>(kVectors) * format.dim);
        std::uniform_int_distribution<int> exponent(-140, 60), pick(0, 9);
        std::normal_distribution<float> normal;
        for (int v = 0; v < kVectors; ++v)
        {
            float *row = values.data() + static_cast<std::size_t>(v) * format.dim;
            const int mode = v % 4;
            float scale = std::ldexp(1.0f, exponent(f.random));
            for (int i = 0; i < format.dim; ++i)
            {
                if (i % Format::kBlock == 0 && mode != 0) scale = std::ldexp(1.0f, mode == 3 ? -149 + pick(f.random) * 3 : exponent(f.random));
                // Mode 1 lands on midpoints of the code grids and one step beside them, relative to a block maximum of six.
                const float steps[] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f, 6.0f, 0.0f, 0.28125f};
                float x = mode == 1 ? steps[pick(f.random)] : normal(f.random);
                if (mode == 1 && i % 3) x = std::nextafter(x, i % 3 == 1 ? 9.0f : -9.0f);
                if (mode == 1 && i % Format::kBlock == 5) x = 6;
                if (mode == 2 && pick(f.random) < 7) x = 0;
                row[i] = (f.random() & 1 ? -x : x) * scale;
            }
        }
        std::vector<std::uint8_t> expected(static_cast<std::size_t>(kVectors) * format.bytes());
        for (int v = 0; v < kVectors; ++v) format.pack(values.data() + static_cast<std::size_t>(v) * format.dim, expected.data() + static_cast<std::size_t>(v) * format.bytes());
        auto *const device = f.upload("values", values);
        auto *const records = f.buffer<std::uint8_t>("records", expected.size());
        replayRecords(format.dim, kind, device, records, format.bytes(), kVectors, f.stream);
        cudaOk(cudaStreamSynchronize(f.stream));
        expectSame("records", f.read<std::uint8_t>("records"), expected);
        if (kind == 1) return;
        const auto seen = f.read("values");
        for (int v = 0; v < kVectors; ++v)
            for (int i = 0; i < format.dim; ++i)
                ASSERT_EQ(deepseek4::qat::bitsOf(seen[static_cast<std::size_t>(v) * format.dim + i]),
                          deepseek4::qat::bitsOf(format.value(expected.data() + static_cast<std::size_t>(v) * format.bytes(), i))) << "vector " << v << ", channel " << i;
    };
    check(WindowKVFormat{512}, 0);
    check(CompressedKVFormat{512}, 1);
    check(IndexKeyFormat{128}, 2);
}

/** @brief Rotation angles up to the last position of the model are within one FP32 step of the exact cosine and sine. */
TEST(CUDADeepSeekV41Grids, CosinesAreExactToTheLastBit)
{
    using namespace llaminar2::deepseek41::cuda_grid;
    GridFixture f(6);
    std::vector<float> angles;
    for (const auto &rope : {RopePolicy::make(64, 1e4f, 0, 1, 32, 1), RopePolicy::make(64, 1.6e5f, 65536, 16, 32, 1)})
        for (int pair = 0; pair < 32; ++pair)
            for (int i = 0; i < 4000; ++i) angles.push_back(static_cast<float>(i < 2000 ? i : f.random() % (1 << 20)) * ropeFrequency(rope, pair));
    const auto *device = f.upload("angles", angles);
    auto *cosine = f.buffer<float>("cosine", angles.size()), *sine = f.buffer<float>("sine", angles.size());
    replayCosines(device, cosine, sine, static_cast<int>(angles.size()), f.stream);
    cudaOk(cudaStreamSynchronize(f.stream));
    const auto c = f.read("cosine"), s = f.read("sine");
    for (std::size_t i = 0; i < angles.size(); ++i)
    {
        ASSERT_EQ(c[i], static_cast<float>(std::cos(static_cast<double>(angles[i])))) << angles[i];
        ASSERT_EQ(s[i], static_cast<float>(std::sin(static_cast<double>(angles[i])))) << angles[i];
    }
}

/** @brief Hash of the released model: its multipliers and 768 million buckets. */
DeepSeekV41EngramGeometry releaseHash()
{
    DeepSeekV41EngramGeometry g;
    g.layers = {1, 14};
    g.maximumOrder = 4;
    g.headsPerOrder = 8;
    g.multipliers.assign(std::begin(kReleaseMultipliers), std::end(kReleaseMultipliers));
    g.primes.assign(std::begin(kReleasePrimes), std::end(kReleasePrimes));
    std::int64_t next = 0;
    for (const auto prime : g.primes) { g.offsets.push_back(next); next += prime; }
    EXPECT_EQ(next, kReleaseRows);
    g.compressedPad = kReleasePad;
    // The largest token gets the largest compressed id, whose products use the most bits.
    for (int token = 0; token < kReleaseVocab; ++token) g.tokenMap.push_back((token + kReleaseCompressed * 2 - kReleaseVocab) % kReleaseCompressed);
    EXPECT_EQ(g.tokenMap.back(), kReleaseCompressed - 1);
    return g;
}

/**
 * @brief The card publishes the row ids that the CPU hash gives, with the released multipliers and 768 million buckets.
 * @details The tokens form sequences that start at position 0, so the padding, the history on the card and its reuse by a later
 * sequence take part. Every step also has to publish a complete request.
 */
TEST(CUDADeepSeekV41Grids, EngramRowIdsAreTheOnesOfTheCPUHash)
{
    GridFixture f(8);
    const auto g = releaseHash();
    const auto *map = f.upload("token_map", g.tokenMap);

    EngramExchangeArguments a{.hash = EngramHash::from(g, map)};
    const int rows = a.hash.rows();
    ASSERT_EQ(rows, 48);
    auto *token = f.buffer<std::int32_t>("token", 1), *position = f.buffer<std::int32_t>("position", 1);
    a.token = token;
    a.position = position;
    a.history = f.buffer<std::int32_t>("history", 3);
    a.channel = {.request = f.buffer<qwen4exp::ImmutableLookupRequest>("request", 1), .completion = f.buffer<qwen4exp::ImmutableLookupCompletion>("completion", 1),
                 .acknowledgement = f.buffer<qwen4exp::ImmutableLookupAcknowledgement>("acknowledgement", 1), .ids = f.buffer<std::int64_t>("ids", rows),
                 .nativeRows = f.buffer<std::byte>("mapped_rows", 272u * rows), .table = 77, .maximumIds = 48, .rowBytes = 272};
    a.generation = f.upload("generation", std::vector<std::uint64_t>{5});
    auto *state = f.upload("state", std::vector<qwen4exp::ImmutableLookupDeviceState>(1));
    a.state = state;
    a.nativeRows = f.buffer<std::byte>("rows", 272u * rows);
    a.healthy = f.buffer<int>("healthy", 1);
    a.error = f.buffer<int>("error", 1);
    const auto exchange = prepareEngramExchange(DeviceId::cuda(0), a);

    std::vector<std::int32_t> newest(4);
    std::vector<std::int64_t> expected(rows), actual(rows);
    std::uint64_t sequence = 0;
    for (int step = 0; step < 100000;)
    {
        const int length = step < 64 ? 1 + step % 5 : 1 + static_cast<int>(f.random() % 5000);
        std::vector<std::int32_t> tokens;
        for (int p = 0; p < length && step < 100000; ++p, ++step)
        {
            tokens.push_back(step % 11 == 0 ? kReleaseVocab - 1 : step % 11 == 1 ? 0 : step % 11 == 2 ? 2 : static_cast<std::int32_t>(f.random() % kReleaseVocab));
            for (int back = 0; back < 4; ++back) newest[back] = p < back ? g.compressedPad : g.tokenMap[tokens[p - back]];
            for (int layer = 0; layer < 2; ++layer) g.hash(layer, newest, std::span(expected).subspan(layer * 24, 24));
            cudaOk(cudaMemcpyAsync(token, &tokens.back(), 4, cudaMemcpyHostToDevice, f.stream));
            cudaOk(cudaMemcpyAsync(position, &p, 4, cudaMemcpyHostToDevice, f.stream));
            exchange->record(EngramStep::Request, f.stream);
            cudaOk(cudaMemcpyAsync(actual.data(), a.channel.ids, 8u * rows, cudaMemcpyDeviceToHost, f.stream));
            // The worker is not part of this test, so the next step finds an answered request.
            cudaOk(cudaMemcpyAsync(&state->consumedSequence, &state->issuedSequence, 8, cudaMemcpyDeviceToDevice, f.stream));
            cudaOk(cudaStreamSynchronize(f.stream));
            ++sequence;
            ASSERT_EQ(actual, expected) << "step " << step << ", position " << p;
        }
    }
    const auto request = f.read<qwen4exp::ImmutableLookupRequest>("request").front();
    EXPECT_EQ(request.publication, sequence);
    EXPECT_EQ(qwen4exp::ImmutableLookupProtocol::validateRequest(request, sequence, 5, 77, sequence - 1, 48, 272), qwen4exp::ImmutableLookupStatus::Success);
    f.expectGuards();
}

/**
 * @brief A prompt in chunks: the first chunk asks for its own rows, every chunk asks for those of the next one, and the ids are the CPU's.
 * @details The prompt starts behind earlier tokens, which only the history on the card knows. The test plays the worker: it answers
 * every request with bytes that depend on the id. An answer for other rows ends the generation instead of being used.
 */
TEST(CUDADeepSeekV41Grids, EngramChunksAskAheadForTheRowsOfTheCPUHash)
{
    using namespace llaminar2::qwen4exp;
    GridFixture f(9);
    const auto g = releaseHash();
    constexpr int kEarlier = 7, kPrompt = 4700, kChunk = 2048, kRows = 48, kRowBytes = 272;
    std::vector<std::int32_t> tokens(kEarlier + kPrompt);
    for (auto &token : tokens) token = static_cast<std::int32_t>(f.random() % kReleaseVocab);
    std::vector<std::int32_t> history(3), positions(kPrompt);
    for (int p = kEarlier - 3; p < kEarlier; ++p) history[p % 3] = g.tokenMap[tokens[p]];
    for (int i = 0; i < kPrompt; ++i) positions[i] = kEarlier + i;
    auto *request_tokens = f.upload("request_tokens", std::vector<std::int32_t>(tokens.begin() + kEarlier, tokens.end())), *request_positions = f.upload("request_positions", positions);
    auto *chunk_tokens = f.buffer<std::int32_t>("tokens", kChunk), *chunk_position = f.buffer<std::int32_t>("position", 1), *rows = f.buffer<std::int32_t>("rows", 1);
    EngramExchangeArguments a{.hash = EngramHash::from(g, f.upload("token_map", g.tokenMap)), .token = chunk_tokens, .position = chunk_position};
    a.window = {.capacity = kChunk, .rows = rows, .requestTokens = request_tokens, .requestPosition = request_positions, .requestRows = f.upload("request_rows", std::vector{kPrompt}),
                .nextCapacity = kChunk, .asked = f.buffer<std::int32_t>("asked", 2), .blocks = f.buffer<std::int32_t>("blocks", 1)};
    a.history = f.upload("history", history);
    a.channel = {.request = f.buffer<ImmutableLookupRequest>("request", 1), .completion = f.buffer<ImmutableLookupCompletion>("completion", 1),
                 .acknowledgement = f.buffer<ImmutableLookupAcknowledgement>("acknowledgement", 1), .ids = f.buffer<std::int64_t>("ids", kChunk * kRows),
                 .nativeRows = f.buffer<std::byte>("mapped_rows", static_cast<std::size_t>(kChunk) * kRows * kRowBytes), .table = 77, .maximumIds = kChunk * kRows, .rowBytes = kRowBytes};
    a.generation = f.upload("generation", std::vector<std::uint64_t>{5});
    a.state = f.upload("state", std::vector<ImmutableLookupDeviceState>(1));
    a.nativeRows = f.buffer<std::byte>("native", static_cast<std::size_t>(kChunk) * kRows * kRowBytes);
    a.healthy = f.upload("healthy", std::vector{1});
    a.error = f.upload("error", std::vector{0});
    const auto exchange = prepareEngramExchange(DeviceId::cuda(0), a);
    const auto run = [&](EngramStep step, int live) {
        exchange->record(step, f.stream, live);
        cudaOk(cudaStreamSynchronize(f.stream));
        EXPECT_EQ(f.read<std::int32_t>("blocks").front(), exchange->work(step).blocks(live));
    };
    const auto idsOf = [&](int first, int count) {
        std::vector<std::int64_t> ids(static_cast<std::size_t>(count) * kRows);
        for (int i = 0; i < count; ++i)
        {
            std::vector<std::int32_t> newest(4);
            for (int back = 0; back < 4; ++back) newest[back] = first + i < back ? g.compressedPad : g.tokenMap[tokens[first + i - back]];
            for (int layer = 0; layer < 2; ++layer) g.hash(layer, newest, std::span(ids).subspan(static_cast<std::size_t>(i * kRows + layer * 24), 24));
        }
        return ids;
    };
    std::uint64_t sequence = 0;
    std::vector<std::uint8_t> answered;
    const auto answer = [&](int first, int count) {
        const auto expected = idsOf(first, count);
        auto ids = f.read<std::int64_t>("ids");
        ids.resize(expected.size());
        ASSERT_EQ(ids, expected) << "tokens from " << first;
        const auto request = f.read<ImmutableLookupRequest>("request").front();
        ++sequence;
        ASSERT_EQ(ImmutableLookupProtocol::validateRequest(request, sequence, 5, 77, sequence - 1, kChunk * kRows, kRowBytes), ImmutableLookupStatus::Success);
        ASSERT_EQ(request.idCount, expected.size());
        answered.resize(expected.size() * kRowBytes);
        for (std::size_t i = 0; i < answered.size(); ++i) answered[i] = static_cast<std::uint8_t>(expected[i / kRowBytes] >> i % 5 * 7);
        f.buffers.at("mapped_rows")->upload(answered.data(), answered.size());
        ImmutableLookupCompletion c{.publication = sequence, .sequenceComplement = ~sequence, .generation = 5, .generationComplement = ~std::uint64_t{5}, .table = 77, .tableComplement = ~std::uint64_t{77},
                                    .idCount = expected.size(), .idCountComplement = ~std::uint64_t{expected.size()}, .nativeBytes = answered.size(), .nativeBytesComplement = ~std::uint64_t{answered.size()}};
        f.buffers.at("completion")->upload(&c, sizeof(c));
    };
    for (int first = 0; first < kPrompt; first += kChunk)
    {
        const int live = std::min(kChunk, kPrompt - first), next = std::min(kChunk, kPrompt - first - live), position = kEarlier + first;
        f.buffers.at("tokens")->upload(tokens.data() + position, static_cast<std::size_t>(live) * 4);
        f.buffers.at("position")->upload(&position, 4);
        f.buffers.at("rows")->upload(&live, 4);
        if (first == 0)
        {
            run(EngramStep::Request, live);
            answer(position, live);
        }
        run(EngramStep::Receive, live);
        auto received = f.read<std::uint8_t>("native");
        received.resize(answered.size());
        ASSERT_EQ(received, answered) << "chunk at " << first;
        EXPECT_EQ(f.read<ImmutableLookupAcknowledgement>("acknowledgement").front().consumedSequence, sequence);
        const auto kept = f.read<std::int32_t>("history");
        for (int p = position + live - 3; p < position + live; ++p) EXPECT_EQ(kept[p % 3], g.tokenMap[tokens[p]]) << p;
        if (!next) break;
        run(EngramStep::AskAhead, next);
        answer(position + live, next);
    }
    EXPECT_EQ(sequence, 3u);
    EXPECT_EQ(f.read<int>("healthy").front(), 1);
    // The rows of the last chunk answer no other one.
    const int position = kEarlier, live = 100;
    f.buffers.at("position")->upload(&position, 4);
    f.buffers.at("rows")->upload(&live, 4);
    run(EngramStep::Receive, live);
    EXPECT_EQ(f.read<int>("healthy").front(), 0);
    auto received = f.read<std::uint8_t>("native");
    EXPECT_TRUE(std::all_of(received.begin(), received.begin() + live * kRows * kRowBytes, [](auto b) { return b == 0; })) << "rows of an earlier chunk were kept";
    f.expectGuards();
}

TEST(CUDADeepSeekV41Grids, TinyPreGrids)
{
    for (const auto dense : {TensorType::FP32, TensorType::BF16, TensorType::Q8_0})
        for (const auto &c : cases<TinyGeometry>(47, 11)) replayPreGrid<TinyGeometry>(c, dense, 64);
}
TEST(CUDADeepSeekV41Grids, TinyPostGrid)
{
    for (const auto dense : {TensorType::FP32, TensorType::BF16, TensorType::Q8_0})
        for (unsigned seed = 1; seed < 4; ++seed) replayPostGrid<TinyGeometry>(dense, seed);
}
TEST(CUDADeepSeekV41Grids, ReleasePreGrids)
{
    for (const auto &c : cases<ReleaseGeometry>(40000, 3000)) replayPreGrid<ReleaseGeometry>(c, TensorType::BF16, 65536);
}
TEST(CUDADeepSeekV41Grids, ReleasePostGrid) { replayPostGrid<ReleaseGeometry>(TensorType::BF16, 9); }

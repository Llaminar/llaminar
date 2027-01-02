/**
 * @file Test__CUDADeepSeekV41Chunks.cpp
 * @brief A chunk grid gives every row the bytes that the decode grid gives it alone.
 *
 * The decode grids are checked against the CPU and FP64 in Test__CUDADeepSeekV41Grids.cpp. Here the same rows run once through them, one
 * by one, and once through a single chunk grid from the same state. Every operand that a later grid reads must be equal: streams, read
 * and write weights, window ring, compressed KV and index records, open groups, shortlists, candidate blocks, outputs and routed experts.
 */
#include "DeepSeekV41GridFixture.h"

#include "execution/local_execution/graph/IGraphBuilder.h"
#include "execution/moe/MoEOverlaySparseCollective.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "transfer/TransferEngine.h"

#include <array>
#include <cstdlib>
#include <iostream>
#include <optional>

using namespace llaminar2;
using namespace llaminar2::test;
using namespace llaminar2::test::deepseek41;

namespace
{
/** @brief One pre grid with its operands for a chunk. */
struct ChunkCase
{
    const char *name;
    PreGridKind kind;
    int ratio, first, rows;
    bool engram = false, embedding = false;
    CandidateUse use = CandidateUse::None;
    int queryLimit = 0, rowsAfter = 0;  ///< Bounded suffix: trailing positions with queries; the inputs reach one window further back.
    int scoreRows = 7, attentionRows = 5; ///< Rows per pass; the passes must not show in the result.
};

/** @brief Rows [from, to) of two snapshots of one buffer. */
void expectRows(const std::map<std::string, std::vector<std::uint8_t>> &actual, const std::map<std::string, std::vector<std::uint8_t>> &expected, const std::string &name,
                std::size_t rowBytes, int from, int to)
{
    const auto &a = actual.at(name), &b = expected.at(name);
    ASSERT_EQ(a.size(), b.size()) << name;
    for (int row = from; row < to; ++row)
        if (std::memcmp(a.data() + row * rowBytes, b.data() + row * rowBytes, rowBytes) != 0)
        {
            std::size_t at = 0;
            while (a[row * rowBytes + at] == b[row * rowBytes + at]) ++at;
            FAIL() << name << ": row " << row << " of " << from << " to " << to << " differs at byte " << at;
        }
}
template <class T> void advance(T *&pointer, int row, std::size_t width)
{
    if (pointer) pointer += static_cast<std::size_t>(row) * width;
}
using Snapshot = std::map<std::string, std::vector<std::uint8_t>>;
/** @brief Largest difference of FP32 rows [from, to), relative to the largest value of each row. */
double distance(const Snapshot &actual, const Snapshot &expected, const std::string &name, std::size_t columns, int from, int to)
{
    const auto *a = reinterpret_cast<const float *>(actual.at(name).data()), *b = reinterpret_cast<const float *>(expected.at(name).data());
    double worst = 0;
    for (int row = from; row < to; ++row)
    {
        double top = 1e-30, step = 0;
        for (std::size_t i = row * columns; i < (row + 1) * columns; ++i)
        {
            top = std::max(top, std::abs(static_cast<double>(b[i])));
            step = std::max(step, std::abs(static_cast<double>(a[i]) - b[i]));
        }
        worst = std::max(worst, step / top);
    }
    return worst;
}
/**
 * @brief Extents of row @p r alone: of a decode step, or of a chunk of one row when @p one points to a one.
 * @details BF16 products run on the tensor cores for a chunk and with FP32 instructions for a step, where a tile has a single row. The two
 * round differently, so the exact reference of a BF16 chunk is a chunk of one row, and a step has a tolerance. All other arithmetic is one.
 */
LiveExtents rowExtents(const LiveExtents &a, int r, const std::int32_t *one) { return {.position = a.position + r, .rows = one, .capacity = 1, .chunk = one != nullptr}; }
constexpr double kDenseTolerance = 1e-6; ///< Of one dense product whose input is the same.

/** @brief The view that a grid of one row has of row @p r of a chunk. */
template <class G> PreGridArguments rowOf(PreGridArguments a, int r, const std::int32_t *one = nullptr)
{
    constexpr std::size_t kHidden = G::hidden, kWidth = G::heads * G::headDim, kLow = G::outputGroups * G::outputRank;
    a.extents = rowExtents(a.extents, r, one);
    advance(a.prologue.embedding, r, kHidden); advance(a.prologue.slots, r, G::routes * kHidden);
    advance(a.prologue.shared, r, kHidden); advance(a.prologue.post, r, 4); advance(a.prologue.comb, r, 16);
    advance(a.trunk, r, 4 * kHidden); advance(a.normalized, r, kHidden);
    advance(a.mixer.products, r, kMixStride); advance(a.mixer.pre, r, 4); advance(a.mixer.post, r, 4); advance(a.mixer.comb, r, 16);
    advance(a.engramNative, r, a.engramNativeStride); advance(a.engramRows, r, G::engramInputs); advance(a.engramProjected, r, 5 * kHidden);
    advance(a.kv, r, G::headDim); advance(a.compressorKVRow, r, G::headDim); advance(a.compressorScoreRow, r, G::headDim);
    advance(a.queryLow, r, G::queryRank); advance(a.query, r, kWidth);
    advance(a.indexQueryRow, r, G::indexHeads * G::indexDim); advance(a.indexWeightRow, r, G::indexHeads);
    advance(a.shortlist, r, G::topK); advance(a.candidates, r, G::candidateBlocks);
    advance(a.attended, r, kWidth); advance(a.outputLow, r, kLow); advance(a.output, r, kHidden);
    return a;
}

/** @brief Time one grid on the device; with DEEPSEEK41_WAVES also what instrumented waves left behind the size word. */
void timeGrid(GridFixture &f, const IGridProgram &program, int rows, const std::map<std::string, std::vector<std::uint8_t>> &before)
{
    cudaEvent_t start, stop;
    cudaOk(cudaEventCreate(&start));
    cudaOk(cudaEventCreate(&stop));
    std::vector<float> times;
    for (int repeat = 0; repeat < 15; ++repeat)
    {
        if (repeat < 5) f.restore(before);
        cudaOk(cudaEventRecord(start, f.stream));
        program.record(f.stream, rows);
        cudaOk(cudaEventRecord(stop, f.stream));
        cudaOk(cudaEventSynchronize(stop));
        cudaOk(cudaEventElapsedTime(&times.emplace_back(), start, stop));
    }
    std::ranges::sort(times);
    std::cout << "    time " << times[7] << " ms";
    const auto waves = f.read<std::uint64_t>("blocks");
    if (std::getenv("DEEPSEEK41_WAVES"))
        for (std::size_t w = 5, last = 4; w < waves.size(); ++w)
            if (waves[w] != 0xa5a5a5a5a5a5a5a5ull) std::cout << " | " << w - 4 << ": " << static_cast<double>(waves[w] - waves[std::exchange(last, w)]) * 1e-6;
    std::cout << "\n";
}

/** @param timed Only time the chunk grid. */
template <class G> void replayPreChunk(const ChunkCase &c, TensorType dense, int poolRows, bool timed = false)
{
    SCOPED_TRACE(std::string(c.name) + ", rows " + std::to_string(c.rows) + " from " + std::to_string(c.first) + ", " + tensorTypeName(dense));
    GridFixture f(1000 + static_cast<unsigned>(c.rows * 7 + c.first));
    const auto R = static_cast<std::size_t>(c.rows);
    const bool owns = c.kind == PreGridKind::Source, selects = owns || c.kind == PreGridKind::Select, head = c.kind == PreGridKind::Head;
    std::vector<std::int32_t> positions(R);
    for (int r = 0; r < c.rows; ++r) positions[r] = c.first + r;
    PreGridArguments a;
    a.kind = c.kind;
    a.normEps = a.hcEps = 1e-6f;
    a.sinkhornIters = 20;
    const std::int32_t *const one = f.upload("one", std::vector<std::int32_t>{1});
    a.extents = {.position = f.upload("position", positions), .rows = f.upload("rows", std::vector{c.rows}), .rowsAfter = f.upload("rows_after", std::vector{c.rowsAfter}),
                 .blocks = f.buffer<std::int32_t>("blocks", 64), .capacity = c.rows + 3, .inputLimit = c.queryLimit && !owns ? c.queryLimit + G::window - 1 : 0, .queryLimit = c.queryLimit, .chunk = true};
    if (head) a.extents.inputLimit = a.extents.queryLimit = 1;
    const int inputs = trailingRows(a.extents.inputLimit, c.rows, c.rowsAfter), queries = trailingRows(a.extents.queryLimit, c.rows, c.rowsAfter);
    ASSERT_GT(inputs, 0);
    const auto rope = c.ratio == 0 ? RopePolicy::make(G::ropeDim, 1e4f, 0, 1, 32, 1) : RopePolicy::make(G::ropeDim, 1.6e5f, 65536, 16, 32, 1);
    for (int i = 0; i < G::ropeDim / 2; ++i) a.frequencies[i] = ropeFrequency(rope, i);

    constexpr std::size_t kHidden = G::hidden, kWidth = G::heads * G::headDim, kLow = G::outputGroups * G::outputRank;
    a.trunk = f.upload("trunk", f.uniform(R * 4 * kHidden, 3));
    a.mixer.pre = f.upload("pre", f.gain(R * 4));
    a.prologue.post = a.mixer.post = f.upload("post", f.gain(R * 4));
    a.prologue.comb = a.mixer.comb = f.upload("comb", f.gain(R * 16));
    if (c.embedding) a.prologue.embedding = f.upload("embedding", f.uniform(R * kHidden));
    else
    {
        a.prologue.slots = f.upload("slots", f.uniform(R * G::routes * kHidden));
        a.prologue.shared = f.upload("shared", f.uniform(R * kHidden));
    }
    a.normalized = f.buffer<float>("normalized", R * kHidden);
    a.normGain = f.upload("norm_gain", f.gain(kHidden));
    std::vector<TestMatrix> matrices;
    const auto matrix = [&](const char *name, int outputs, int in, bool grouped = false) { return matrices.emplace_back(f.matrix(name, outputs, in, dense, grouped)).grid; };
    if (!head)
    {
        a.mixer.weight = f.upload("mixer_fn", f.uniform(24u * 4 * kHidden, 1.0f / std::sqrt(4.0f * kHidden)));
        a.mixer.scale = f.upload("mixer_scale", f.gain(3));
        a.mixer.base = f.upload("mixer_base", f.normal(24));
        a.mixer.products = f.buffer<float>("mixer_products", R * kMixStride);
    }
    if (c.engram)
    {
        a.engram = matrix("engram_kv", 5 * G::hidden, G::engramInputs);
        a.engramTable = MatrixFormat::FP32;
        a.engramNativeStride = G::engramInputs * 4u + 64; // The table rows of another layer lie between those of two tokens.
        a.engramNative = reinterpret_cast<const std::byte *>(f.upload("engram_native", f.uniform(R * a.engramNativeStride / 4)));
        a.engramRows = f.buffer<float>("engram_rows", R * G::engramInputs);
        a.engramProjected = f.buffer<float>("engram_projected", R * 5 * kHidden);
        a.engramWeight = f.upload("engram_gate", f.gain(4 * kHidden));
    }
    constexpr WindowKVFormat window{G::headDim};
    constexpr CompressedKVFormat compressed{G::headDim};
    constexpr IndexKeyFormat indexFormat{G::indexDim};
    if (!head)
    {
        std::vector<std::uint8_t> ring(static_cast<std::size_t>(G::window) * window.bytes(), 0xA5);
        for (int p = std::max(0, c.first - G::window); p < c.first; ++p) window.pack(f.normal(G::headDim).data(), ring.data() + static_cast<std::size_t>(p % G::window) * window.bytes());
        a.ring = f.upload("ring", ring);
        a.windowKV = matrix("attn_kv", G::headDim, G::hidden);
        a.queryDown = matrix("attn_q_a", G::queryRank, G::hidden);
        a.queryUp = matrix("attn_q_b", kWidth, G::queryRank);
        a.outputDown = matrix("attn_output_a", kLow, kWidth / G::outputGroups, true);
        a.outputUp = matrix("attn_output_b", G::hidden, kLow);
        a.kvGain = f.upload("kv_gain", f.gain(G::headDim));
        a.queryGain = f.upload("query_gain", f.gain(G::queryRank));
        a.heads = G::heads;
        a.outputGroups = G::outputGroups;
        a.sinks = f.upload("sinks", f.normal(G::heads));
        a.kv = f.buffer<float>("kv", R * G::headDim);
        a.queryLow = f.buffer<float>("query_low", R * G::queryRank);
        a.query = f.buffer<float>("query", R * kWidth);
        a.attentionRows = c.attentionRows;
        a.attentionWeights = f.buffer<float>("attention_weights", static_cast<std::size_t>(c.attentionRows) * attentionWeightElements(G::heads, G::window, G::topK));
        a.attended = f.buffer<float>("attended", R * kWidth);
        a.outputLow = f.buffer<float>("output_low", R * kLow);
        a.output = f.buffer<float>("output", R * kHidden);
    }
    if (c.ratio)
    {
        ASSERT_LE((c.first + c.rows) / c.ratio, poolRows);
        a.ratio = c.ratio;
        a.poolRows = poolRows;
        std::vector<std::uint8_t> kvPool(static_cast<std::size_t>(poolRows) * compressed.bytes(), 0xA5), indexPool(static_cast<std::size_t>(poolRows) * indexFormat.bytes(), 0xA5);
        // A source stores the entries of the chunk itself; the other layers find them.
        const int stored = owns ? c.first / c.ratio : (c.first + c.rows) / c.ratio;
        const auto values = f.uniform(static_cast<std::size_t>(stored) * (G::headDim + G::indexDim));
        for (int e = 0; e < stored; ++e)
        {
            const float *row = values.data() + static_cast<std::size_t>(e) * (G::headDim + G::indexDim);
            compressed.pack(row, kvPool.data() + static_cast<std::size_t>(e) * compressed.bytes());
            // Equal keys give exact ties.
            indexFormat.pack(e % 7 == 3 ? std::vector<float>(G::indexDim, 0.5f).data() : row + G::headDim, indexPool.data() + static_cast<std::size_t>(e) * indexFormat.bytes());
        }
        a.kvPool = f.upload("kv_pool", kvPool);
        std::vector<std::int32_t> shortlist(R * G::topK, -1);
        for (int r = 0; r < c.rows && !selects; ++r)
        {
            const int visible = (c.first + r + 1) / c.ratio;
            for (int i = 0; i < std::min(G::topK, visible); ++i) shortlist[r * G::topK + i] = visible <= G::topK ? i : i * (visible / G::topK);
        }
        a.shortlist = f.upload("shortlist", shortlist);
        if (selects)
        {
            a.indexPool = f.upload("index_pool", indexPool);
            a.indexQuery = matrix("indexer.attn_q_b", G::indexHeads * G::indexDim, G::queryRank);
            a.indexWeights = matrix("indexer.proj", G::indexHeads, G::hidden);
            a.indexQueryRow = f.buffer<float>("index_query", R * G::indexHeads * G::indexDim);
            a.indexWeightRow = f.buffer<float>("index_weights", R * G::indexHeads);
            a.scoreRows = c.scoreRows;
            a.scoreStride = poolRows;
            a.scores = f.buffer<float>("scores", static_cast<std::size_t>(c.scoreRows) * poolRows);
            a.blockStride = poolRows / G::candidateBlockSize + 1;
            a.blockScores = f.buffer<float>("block_scores", static_cast<std::size_t>(c.scoreRows) * a.blockStride);
            a.selection = f.buffer<std::uint32_t>("selection", SelectionScratch::kWords);
            a.candidateUse = c.use;
            if (c.use != CandidateUse::None)
            {
                std::vector<std::int32_t> candidates(R * G::candidateBlocks, -1);
                for (int r = 0; r < c.rows && c.use == CandidateUse::Restrict; ++r)
                {
                    // Every block while they fit, as a selection leaves them; then every second one and the newest one, different for every row.
                    const int blocks = (c.first + r + 1 + G::candidateBlockSize - 1) / G::candidateBlockSize;
                    int used = 0;
                    const bool fits = blocks <= G::candidateBlocks;
                    for (int b = fits ? 0 : (blocks + r) % 2; b < blocks && used < G::candidateBlocks; b += fits ? 1 : 2) candidates[r * G::candidateBlocks + used++] = b;
                    if (!used) used = 1;
                    candidates[r * G::candidateBlocks + used - 1] = blocks - 1;
                }
                a.candidates = f.upload("candidates", candidates);
            }
        }
    }
    if (owns)
    {
        a.compressorKV = matrix("attn_compressor_kv", G::headDim, G::hidden);
        a.indexKey = matrix("indexer.attn_k", G::indexDim, G::headDim);
        a.compressorKVRow = f.buffer<float>("compressor_kv", R * G::headDim);
        a.latent = f.buffer<float>("latent", R * G::headDim);
        a.indexKeyRow = f.buffer<float>("index_key", R * G::indexDim);
        a.latentGain = f.upload("latent_gain", f.gain(G::headDim));
        a.indexKeyGain = f.upload("index_key_gain", f.gain(G::indexDim));
        if (c.ratio > 1)
        {
            a.compressorScore = matrix("attn_compressor_gate", G::headDim, G::hidden);
            a.compressorScoreRow = f.buffer<float>("compressor_score", R * G::headDim);
            a.carryKV = f.upload("carry_kv", f.normal(static_cast<std::size_t>(c.ratio) * G::headDim));
            a.carryScore = f.upload("carry_score", f.normal(static_cast<std::size_t>(c.ratio) * G::headDim));
        }
    }

    const auto geometry = admitGridGeometry(GridShape::of<G>());
    const auto before = f.snapshot();
    if (timed)
    {
        timeGrid(f, *preparePreGrid(DeviceId::cuda(0), geometry, a), inputs, before);
        std::cout << "    decode";
        return timeGrid(f, *preparePreGrid(DeviceId::cuda(0), geometry, rowOf<G>(a, 0)), 1, before);
    }
    const auto rowByRow = [&](const std::int32_t *one) {
        f.restore(before);
        for (int r = c.rows - inputs; r < c.rows; ++r) preparePreGrid(DeviceId::cuda(0), geometry, rowOf<G>(a, r, one))->record(f.stream);
        cudaOk(cudaStreamSynchronize(f.stream));
        auto rows = f.snapshot();
        f.restore(before);
        return rows;
    };
    const auto expected = rowByRow(dense == TensorType::BF16 ? one : nullptr);
    const auto program = preparePreGrid(DeviceId::cuda(0), geometry, a);
    const auto resources = program->resources();
    EXPECT_EQ(resources.privateBytes, 0u);
    std::cout << "  " << c.name << " " << tensorTypeName(dense) << ", rows " << c.rows << " from " << c.first << " (" << inputs << ", " << queries << "): " << program->work().blocks(inputs)
              << " blocks, " << resources.registers << " registers, " << resources.sharedBytes << " shared bytes\n";
    f.run(*program, inputs);
    const auto actual = f.snapshot();
    EXPECT_EQ(f.read<std::int32_t>("blocks").front(), program->work().blocks(inputs));

    const int firstInput = c.rows - inputs, firstQuery = c.rows - queries;
    expectRows(actual, expected, "trunk", 16 * kHidden, 0, c.rows);
    expectRows(actual, expected, "normalized", 4 * kHidden, 0, c.rows);
    if (!head)
    {
        expectRows(actual, expected, "ring", expected.at("ring").size(), 0, 1);
        expectRows(actual, expected, "kv", 4 * G::headDim, 0, c.rows);
        if (queries)
            for (const auto &[name, width] : std::initializer_list<std::pair<const char *, std::size_t>>{
                     {"pre", 4}, {"post", 4}, {"comb", 16}, {"query_low", G::queryRank}, {"query", kWidth}, {"attended", kWidth}, {"output_low", kLow}, {"output", kHidden}})
                expectRows(actual, expected, name, 4 * width, firstQuery, c.rows);
        // Rows without a query keep their read weights: the FFN half that would use them does not run.
        expectRows(actual, before, "pre", 16, c.embedding ? c.rows : firstInput, firstQuery);
        expectRows(actual, before, "output", 4 * kHidden, 0, firstQuery);
    }
    if (c.ratio)
    {
        expectRows(actual, expected, "kv_pool", expected.at("kv_pool").size(), 0, 1);
        if (selects) expectRows(actual, expected, "index_pool", expected.at("index_pool").size(), 0, 1);
        expectRows(actual, expected, "shortlist", 4 * G::topK, firstQuery, c.rows);
        if (selects && c.use != CandidateUse::None) expectRows(actual, expected, "candidates", 4 * G::candidateBlocks, firstQuery, c.rows);
        if (owns && c.ratio > 1 && (c.first + c.rows) % c.ratio)
        {
            // Only the slot of the open group is read again.
            expectRows(actual, expected, "carry_kv", 4 * G::headDim, 0, 1);
            expectRows(actual, expected, "carry_score", 4 * G::headDim, 0, 1);
        }
    }
    if (dense == TensorType::BF16 && !head && queries)
    {
        const auto step = rowByRow(nullptr);
        // The projection of n-gram rows is a dense product in front of the stream read.
        if (!c.engram)
        {
            expectRows(step, expected, "normalized", 4 * kHidden, 0, c.rows);
            const double low = distance(step, expected, "query_low", G::queryRank, firstQuery, c.rows);
            std::cout << "    decode against prefill: query_low " << low << "\n";
            EXPECT_LT(low, kDenseTolerance);
        }
    }
    f.expectGuards();
    for (int repeat = 0; repeat < 2; ++repeat)
    {
        f.restore(before);
        f.run(*program, inputs);
        ASSERT_EQ(f.snapshot(), actual) << "repeat " << repeat;
    }
}

enum class Routes { Mixed, Skewed };
/** @brief The operands of one post grid for a chunk, with every expert on the card. */
template <class G> struct PostChunk
{
    PostGridArguments a;
    std::vector<TestMatrix> matrices;
    std::optional<ExpertBank<G>> bank;

    PostChunk(GridFixture &f, int rows, Routes routes, TensorType dense, int limit = 0, int rowsAfter = 0, TensorType router = TensorType::FP32)
    {
        constexpr std::size_t kHidden = G::hidden, kRoutes = G::routes, kInner = G::expertWidth;
        const auto R = static_cast<std::size_t>(rows);
        a.normEps = a.hcEps = 1e-6f;
        a.sinkhornIters = 20;
        a.routeScale = 2.5f;
        a.routedLimit = a.sharedLimit = 0.4f;
        a.sharedWidth = G::expertWidth;
        std::vector<std::int32_t> positions(R);
        for (int r = 0; r < rows; ++r) positions[r] = 17 + r;
        a.extents = {.position = f.upload("position", positions), .rows = f.upload("rows", std::vector{rows}), .rowsAfter = f.upload("rows_after", std::vector{rowsAfter}),
                     .blocks = f.buffer<std::int32_t>("blocks", 64), .capacity = rows + 5, .inputLimit = limit, .queryLimit = limit, .chunk = true};
        a.trunk = f.upload("trunk", f.uniform(R * 4 * kHidden, 3));
        a.attention = f.upload("attention", f.uniform(R * kHidden));
        a.attentionPost = f.upload("attention_post", f.gain(R * 4));
        a.attentionComb = f.upload("attention_comb", f.gain(R * 16));
        a.mixer = {.weight = f.upload("mixer_fn", f.uniform(24 * 4 * kHidden, 1.0f / std::sqrt(4.0f * kHidden))), .scale = f.upload("mixer_scale", f.gain(3)), .base = f.upload("mixer_base", f.normal(24)),
                   .products = f.buffer<float>("mixer_products", R * kMixStride), .pre = f.upload("pre", f.gain(R * 4)), .post = f.buffer<float>("post", R * 4), .comb = f.buffer<float>("comb", R * 16)};
        a.normalized = f.buffer<float>("normalized", R * kHidden);
        a.normGain = f.upload("norm_gain", f.gain(kHidden));
        const auto matrix = [&](const char *name, int outputs, int in, TensorType type) { return matrices.emplace_back(f.matrix(name, outputs, in, type)).grid; };
        a.router = matrix("ffn_gate_inp", G::experts, G::hidden, router);
        a.sharedGate = matrix("ffn_gate_shexp", G::expertWidth, G::hidden, dense);
        a.sharedUp = matrix("ffn_up_shexp", G::expertWidth, G::hidden, dense);
        a.sharedDown = matrix("ffn_down_shexp", G::hidden, G::expertWidth, dense);
        // Skewed: every row takes the same experts, so one expert has all rows and most have none.
        auto bias = f.normal(G::experts, 0.05f);
        if (routes == Routes::Skewed)
            for (int r = 0; r < G::routes; ++r) bias[(r * 61 + 3) % G::experts] += 1000;
        a.routerBias = f.upload("bias", bias);
        a.routerLogits = f.buffer<float>("logits", R * G::experts);
        a.routeIds = f.buffer<float>("ids", R * kRoutes);
        a.routeWeights = f.buffer<float>("weights", R * kRoutes);
        a.experts = f.buffer<const void *>("selected", kRoutes);
        a.localRoutes = f.buffer<std::int32_t>("local_routes", 1 + kRoutes);
        a.expertRows = f.buffer<std::uint32_t>("expert_rows", static_cast<std::size_t>(G::experts) * expertRowWords(a.extents.capacity));
        a.expertFirst = f.buffer<std::int32_t>("expert_first", 2 * (G::experts + 1));
        a.routeOrder = f.buffer<std::int32_t>("route_order", R * kRoutes);
        a.inputCodes = f.buffer<std::int8_t>("input_codes", R * kHidden);
        a.inputScales = f.buffer<float>("input_scales", R * kHidden / 32);
        a.activationCodes = f.buffer<std::int8_t>("activation_codes", R * kRoutes * kInner);
        a.activationScales = f.buffer<float>("activation_scales", R * kRoutes * kInner / 32);
        a.slots = f.buffer<float>("slots", R * kRoutes * kHidden);
        a.sharedGateRow = f.buffer<float>("shared_gate", R * kInner);
        a.sharedUpRow = f.buffer<float>("shared_up", R * kInner);
        a.shared = f.buffer<float>("shared", R * kHidden);
        a.runtime = bank.emplace(f).runtime;
    }
};
/** @param router Encoding of the router, FP32 in the released file whatever the other dense matrices have. */
template <class G> void replayPostChunk(int rows, Routes routes, TensorType dense, int limit = 0, int rowsAfter = 0, bool timed = false, TensorType router = TensorType::FP32)
{
    SCOPED_TRACE("post, rows " + std::to_string(rows) + ", " + tensorTypeName(dense));
    GridFixture f(static_cast<unsigned>(rows));
    constexpr std::size_t kHidden = G::hidden, kRoutes = G::routes, kInner = G::expertWidth;
    const auto R = static_cast<std::size_t>(rows);
    PostChunk<G> operands(f, rows, routes, dense, limit, rowsAfter, router);
    PostGridArguments &a = operands.a;
    const std::int32_t *const one = f.upload("one", std::vector<std::int32_t>{1});
    const int inputs = trailingRows(limit, rows, rowsAfter), firstRow = rows - inputs;

    const auto geometry = admitGridGeometry(GridShape::of<G>());
    const auto before = f.snapshot();
    if (timed)
    {
        timeGrid(f, *preparePostGrid(DeviceId::cuda(0), geometry, a), inputs, before);
        a.extents = {.position = a.extents.position, .capacity = 1};
        std::cout << "    decode";
        return timeGrid(f, *preparePostGrid(DeviceId::cuda(0), geometry, a), 1, before);
    }
    const auto rowByRow = [&](const std::int32_t *single) {
        f.restore(before);
        for (int r = firstRow; r < rows; ++r)
        {
            auto one = a;
            one.extents = rowExtents(a.extents, r, single);
            advance(one.trunk, r, 4 * kHidden); advance(one.attention, r, kHidden); advance(one.attentionPost, r, 4); advance(one.attentionComb, r, 16); advance(one.normalized, r, kHidden);
            advance(one.mixer.products, r, kMixStride); advance(one.mixer.pre, r, 4); advance(one.mixer.post, r, 4); advance(one.mixer.comb, r, 16);
            advance(one.routerLogits, r, G::experts); advance(one.routeIds, r, kRoutes); advance(one.routeWeights, r, kRoutes); advance(one.slots, r, kRoutes * kHidden);
            advance(one.sharedGateRow, r, kInner); advance(one.sharedUpRow, r, kInner); advance(one.shared, r, kHidden);
            preparePostGrid(DeviceId::cuda(0), geometry, one)->record(f.stream);
        }
        cudaOk(cudaStreamSynchronize(f.stream));
        auto snapshot = f.snapshot();
        f.restore(before);
        return snapshot;
    };
    const auto expected = rowByRow(dense == TensorType::BF16 ? one : nullptr);
    const auto program = preparePostGrid(DeviceId::cuda(0), geometry, a);
    const auto resources = program->resources();
    EXPECT_EQ(resources.privateBytes, 0u);
    std::cout << "  post " << tensorTypeName(dense) << (routes == Routes::Skewed ? ", skewed" : "") << ", rows " << rows << " (" << inputs << "): " << program->work().blocks(inputs) << " blocks, "
              << resources.registers << " registers, " << resources.sharedBytes << " shared bytes\n";
    f.run(*program, inputs);
    const auto actual = f.snapshot();
    for (const auto &[name, width] : std::initializer_list<std::pair<const char *, std::size_t>>{
             {"trunk", 4 * kHidden}, {"normalized", kHidden}, {"pre", 4}, {"post", 4}, {"comb", 16}, {"logits", G::experts}, {"ids", kRoutes}, {"weights", kRoutes},
             {"shared_gate", kInner}, {"shared", kHidden}, {"slots", kRoutes * kHidden}})
        expectRows(actual, expected, name, 4 * width, 0, rows);
    // The order is by expert, then row, and holds every route of the live rows once.
    const auto order = f.read<std::int32_t>("route_order"), first = f.read<std::int32_t>("expert_first");
    const auto ids = f.read("ids");
    int entry = 0, used = 0;
    for (int e = 0; e < G::experts; ++e)
    {
        ASSERT_EQ(first[e], entry) << "expert " << e;
        for (int r = firstRow; r < rows; ++r)
            for (int slot = 0; slot < G::routes; ++slot)
                if (static_cast<int>(ids[r * G::routes + slot]) == e) ASSERT_EQ(order[entry++], r * G::routes + slot) << "expert " << e;
        used += entry != first[e];
    }
    EXPECT_EQ(entry, inputs * G::routes);
    if (routes == Routes::Skewed) EXPECT_EQ(used, G::routes);
    if (dense == TensorType::BF16)
    {
        const auto step = rowByRow(nullptr);
        // The experts read the same stream, so their bytes stay. Their outputs carry the weights of the routes, and an FP32 router gives the same ones.
        for (const auto &[name, width] : std::initializer_list<std::pair<const char *, std::size_t>>{{"normalized", kHidden}, {"ids", kRoutes}})
            expectRows(step, expected, name, 4 * width, 0, rows);
        if (router == TensorType::FP32)
            for (const auto &[name, width] : std::initializer_list<std::pair<const char *, std::size_t>>{{"logits", G::experts}, {"weights", kRoutes}, {"slots", kRoutes * kHidden}})
                expectRows(step, expected, name, 4 * width, 0, rows);
        else
        {
            // A BF16 router may give a weight another last bit. Where it gives the same weight, the output has the same bytes.
            const auto same = [&](const char *name, std::size_t index, std::size_t bytes) {
                return std::memcmp(step.at(name).data() + index * bytes, expected.at(name).data() + index * bytes, bytes) == 0;
            };
            int compared = 0;
            for (std::size_t slot = static_cast<std::size_t>(firstRow) * kRoutes; slot < R * kRoutes; ++slot)
                if (same("weights", slot, 4))
                {
                    ++compared;
                    EXPECT_TRUE(same("slots", slot, 4 * kHidden)) << "route slot " << slot;
                }
            // Measured: 185 and 161 of 260 routes of the tiny layer, 140 of 378 of the release layer.
            EXPECT_GE(compared * 4, static_cast<int>(static_cast<std::size_t>(inputs) * kRoutes));
            std::cout << "    BF16 router: " << compared << " of " << static_cast<std::size_t>(inputs) * kRoutes << " routes have the same weight\n";
        }
        const double logits = distance(step, expected, "logits", G::experts, firstRow, rows), shared = distance(step, expected, "shared", kHidden, firstRow, rows);
        std::cout << "    decode against prefill: logits " << logits << ", shared " << shared << "\n";
        EXPECT_LT(logits, kDenseTolerance);
        // Three products behind each other.
        EXPECT_LT(shared, 3 * kDenseTolerance);
    }
    f.expectGuards();
    f.restore(before);
    f.run(*program, inputs);
    ASSERT_EQ(f.snapshot(), actual);
}

/** @brief What goes wrong between the grid and the CPUs. */
enum class PacketFault { None, PeerAborted, AdmissionAborted, NobodyServes, OutputMissing };
/**
 * @brief One post grid whose experts lie on the card, on the CPU of its rank and on the CPU of another rank, a third each.
 * @details The outputs of a run with every expert on the card are the answers of both CPUs, so they are in place before the grid asks.
 */
template <class G> void replayExpertPackets(int rows, PacketFault fault = PacketFault::None, MoEOverlayActivationPrefillWirePolicy wire = MoEOverlayActivationPrefillWirePolicy::FP32Canonical)
{
    SCOPED_TRACE("expert packets, rows " + std::to_string(rows));
    GridFixture f(static_cast<unsigned>(rows) + 7);
    constexpr std::size_t kHidden = G::hidden, kRoutes = G::routes;
    constexpr int kOwnCPU = 1, kOtherCPU = 2, kLayer = 7;
    constexpr std::uint32_t kStage = 7;
    const auto R = static_cast<std::size_t>(rows);
    PostChunk<G> operands(f, rows, Routes::Mixed, TensorType::BF16);
    PostGridArguments &a = operands.a;
    const auto geometry = admitGridGeometry(GridShape::of<G>());
    const auto before = f.snapshot();
    f.run(*preparePostGrid(DeviceId::cuda(0), geometry, a), rows);
    const auto reference = f.snapshot();
    const auto ids = f.read("ids"), weights = f.read("weights"), slots = f.read("slots"), normalized = f.read("normalized");
    f.restore(before);

    // Places.
    std::vector<std::int32_t> participants(G::experts);
    auto table = f.read<DeviceMoELayerRuntime>("runtime");
    for (int e = 0; e < G::experts; ++e)
        if ((participants[e] = e % 3) != 0)
        {
            auto &bank = table.front().banks[0];
            bank.local_compute_mask[e] = bank.resident_participant_mask[e] = 0;
            bank.experts[e].owner_participant = -1;
        }
    const auto taken = [&](int participant) { return std::ranges::count_if(ids, [&](float id) { return participants[static_cast<int>(id)] == participant; }); };
    // A single row may leave a CPU without work, which then gets an empty packet.
    if (rows > 1)
    {
        ASSERT_GT(taken(kOwnCPU), 0);
        ASSERT_GT(taken(kOtherCPU), 0);
    }
    f.buffers.at("runtime")->upload(table.data(), sizeof(table.front()));
    if (fault == PacketFault::NobodyServes) participants[static_cast<int>(*std::ranges::find_if(ids, [&](float id) { return participants[static_cast<int>(id)] == kOwnCPU; }))] = 9;
    const std::uint32_t *const bankEpoch = f.upload("bank_epoch", std::vector<std::uint32_t>{5});
    const std::int32_t *const placed = f.upload("participants", participants);
    const MoEOverlayRoutePlacementDeviceBinding placement{.banks = {{placed, bankEpoch}, {placed, bankEpoch}},
        .ticket = f.upload("ticket", std::vector<DeviceMoEOverlayEpochTicket>{{.epoch = 5}}), .status = f.upload("ticket_status", std::vector<DeviceMoEOverlayEpochStatus>(1)),
        .expert_count = static_cast<std::uint32_t>(G::experts)};

    // The CPU of this rank returns its outputs in its own order.
    const auto capacity = a.extents.capacity;
    const auto entries = static_cast<std::size_t>(capacity) * kRoutes;
    std::vector<std::int32_t> originalSlots(entries, -1), compactSlots(entries, -1);
    std::vector<float> compact(entries * kHidden, NAN), canonical(entries * kHidden, NAN);
    std::uint64_t returned = 0, laneEntries = 0, laneRows = 0;
    for (std::size_t r = 0; r < R; ++r)
    {
        bool inLane = false;
        for (std::size_t slot = r * kRoutes; slot < (r + 1) * kRoutes; ++slot)
        {
            const int participant = participants[static_cast<int>(ids[slot])];
            if (participant == kOwnCPU)
            {
                const std::size_t place = R * kRoutes - 1 - returned;
                originalSlots[returned] = static_cast<std::int32_t>(slot);
                compactSlots[returned++] = static_cast<std::int32_t>(place);
                std::copy_n(slots.data() + slot * kHidden, kHidden, compact.data() + place * kHidden);
            }
            if (participant != kOtherCPU) continue;
            inLane = true;
            ++laneEntries;
            std::copy_n(slots.data() + slot * kHidden, kHidden, canonical.data() + slot * kHidden);
        }
        laneRows += inLane;
    }
    if (fault == PacketFault::OutputMissing) --returned;
    const MoEOverlaySharedDispatchTarget consumer{.participant = kOwnCPU};
    auto *const ticketSignal = f.upload("ticket_signal", std::vector<std::uint64_t>{0});
    a.hosted.dispatch = {
        .routes = {.experts = a.routeIds, .weights = a.routeWeights, .capacity = capacity, .top_k = G::routes, .expert_count = static_cast<std::uint32_t>(G::experts), .model_layer = kLayer},
        .placement = placement, .consumers = f.upload("consumers", std::vector{consumer}), .consumer_count = 1,
        .hidden = {.source = a.normalized, .destination = f.buffer<float>("ticket_hidden", entries / kRoutes * kHidden), .selected = f.buffer<std::int32_t>("ticket_rows", static_cast<std::size_t>(capacity) + 1),
                   .capacity = capacity, .width = G::hidden},
        .published_experts = f.buffer<float>("ticket_experts", entries), .published_weights = f.buffer<float>("ticket_weights", entries),
        .published_live_rows = f.buffer<std::int32_t>("ticket_live", 1), .published_epoch = f.buffer<std::uint64_t>("ticket_epoch", 1), .publication = {ticketSignal, 3}};
    a.hosted.returned = {
        .control = f.upload("return_control", std::vector<MoEOverlayCanonicalRouteTicketControl>{{.workspace_generation = 1, .published_sequence = 4, .consumed_sequence = 3, .live_entry_count = returned,
            .residency_epoch = 5, .layer_idx = kLayer, .route_capacity = static_cast<std::int32_t>(entries), .d_model = G::hidden,
            .publication_status = static_cast<std::int32_t>(MoEOverlayCanonicalRouteTicketStatus::Success)}}),
        .original_route_slots = f.upload("return_original", originalSlots), .compact_route_slots = f.upload("return_compact", compactSlots),
        .compact_preweighted_contributions_fp32 = f.upload("return_values", compact), .canonical_route_contributions_fp32 = a.slots, .route_capacity = entries, .d_model = G::hidden};
    a.hostedEntries = f.buffer<std::int32_t>("hosted_entries", 1);

    // The CPU of the other rank answers the seventh stage of its lane.
    const auto timeline = moeOverlayActivationLeasedTimelineValue(moeOverlayActivationBufferVisit(kStage));
    const auto side = moeOverlayActivationBufferIndex(kStage);
    std::vector<MoEOverlayActivationEpochControl> control(1);
    control.front().buffers[side].return_descriptor = {.digest = {11, 12}, .timeline = timeline, .placement_epoch = 5, .live_rows = laneRows, .live_entries = laneEntries, .stage_ordinal = kStage, .model_layer_index = kLayer};
    control.front().buffers[side].return_signal.value = fault == PacketFault::PeerAborted ? kMoEOverlayActivationAbortTimeline : timeline;
    if (fault == PacketFault::PeerAborted || fault == PacketFault::AdmissionAborted) control.front().buffers[side].return_descriptor = {};
    if (fault == PacketFault::AdmissionAborted) control.front().buffers[side].return_signal.value = kMoEOverlayActivationAbortTimeline;
    auto *const lane = f.upload("lane_control", control);
    MoEOverlayActivationDeviceEpochGrant grant{.digest = {11, 12}, .generation = 1, .placement_epoch = 5, .stage_count = 40, .physical_rows = capacity, .last_published_stage = kStage - 1, .last_consumed_stage = kStage - 1,
        .state = static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Active), .code = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success), .graph_role = MoEOverlayInferenceGraphRole::MainPrefill};
    if (fault == PacketFault::AdmissionAborted)
    {
        grant.state = static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Aborted);
        grant.code = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::InvalidControl);
    }
    auto *const held = f.upload("lane_grant", std::vector{grant});
    const MoEOverlayMappedDispatchDeviceView packet{.row_ids = f.buffer<std::int32_t>("lane_row_ids", capacity), .entry_offsets = f.buffer<std::int32_t>("lane_offsets", static_cast<std::size_t>(capacity) + 1),
        .expert_ids = f.buffer<std::int32_t>("lane_experts", entries), .route_weights = f.buffer<float>("lane_weights", entries), .original_route_slots = f.buffer<std::int32_t>("lane_original", entries),
        .compact_route_slots = f.buffer<std::int32_t>("lane_compact", entries), .hidden_rows_fp32 = f.buffer<float>("lane_hidden", static_cast<std::size_t>(capacity) * kHidden),
        .row_capacity = static_cast<std::size_t>(capacity), .entry_capacity = entries, .d_model = G::hidden, .top_k = G::routes};
    const MoEOverlayMappedReturnDeviceView outputs{.canonical_route_contributions_fp32 = f.upload("lane_outputs", canonical), .route_slot_capacity = entries, .d_model = G::hidden};
    a.lanes[0] = {.dispatch = {.placement = placement, .packet = packet, .control = lane, .grant = held, .target_participant_id = kOtherCPU, .retained_stage_count = 40, .physical_rows = capacity,
                               .stage_ordinal = kStage, .model_layer_index = kLayer, .prefill_wire_policy = wire},
                  .release = {&lane->buffers[side].dispatch_signal.value, timeline},
                  .returned = {.dispatch = packet, .returned = outputs, .control = lane, .grant = held, .retained_stage_count = 40, .physical_rows = capacity, .stage_ordinal = kStage,
                               .model_layer_index = kLayer, .prefill_wire_policy = wire},
                  .arrival = {&lane->buffers[side].return_signal.value, timeline}};
    a.laneCount = 1;
    a.laneOffsets = f.buffer<std::int32_t>("lane_places", 2 * (static_cast<std::size_t>(capacity) + 1));

    if (fault == PacketFault::NobodyServes || fault == PacketFault::OutputMissing)
    {
        // A trap ends the CUDA context, which nothing behind this line could still release.
        try
        {
            f.run(*preparePostGrid(DeviceId::cuda(0), geometry, a), rows);
        }
        catch (const std::exception &e)
        {
            std::cerr << "stopped: " << e.what() << std::endl;
            std::_Exit(3);
        }
        std::_Exit(0);
    }
    f.run(*preparePostGrid(DeviceId::cuda(0), geometry, a), rows);
    f.expectGuards();
    const auto actual = f.snapshot();
    for (const auto &[name, width] : std::initializer_list<std::pair<const char *, std::size_t>>{{"trunk", 4 * kHidden}, {"normalized", kHidden}, {"ids", kRoutes}, {"weights", kRoutes}, {"shared", kHidden}})
        expectRows(actual, reference, name, 4 * width, 0, rows);
    const auto after = f.read<MoEOverlayActivationDeviceEpochGrant>("lane_grant").front();
    const auto published = f.read<MoEOverlayActivationEpochControl>("lane_control").front();
    EXPECT_EQ(f.read<MoEOverlayCanonicalRouteTicketControl>("return_control").front().consumed_sequence, 4u) << "the CPU never gets its buffer back";
    EXPECT_EQ(f.read<std::uint64_t>("ticket_signal").front(), 3u);
    EXPECT_EQ(published.buffers[side].dispatch_signal.value, timeline) << "the other rank still waits for this layer";
    if (fault != PacketFault::None)
    {
        // The grid has ended, and the host learns the first cause.
        EXPECT_EQ(after.state, static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Aborted));
        EXPECT_EQ(after.code, static_cast<std::uint32_t>(fault == PacketFault::PeerAborted ? MoEOverlayActivationStatusCode::PeerAborted : MoEOverlayActivationStatusCode::InvalidControl));
        if (fault == PacketFault::PeerAborted) EXPECT_EQ(published.continuation_status.code, after.code);
        return;
    }
    expectRows(actual, reference, "slots", 4 * kRoutes * kHidden, 0, rows);

    // Both packets hold the rows and routes that their CPU takes, and no others.
    EXPECT_EQ(f.read<std::int32_t>("ticket_live").front(), rows);
    EXPECT_EQ(f.read<std::uint64_t>("ticket_epoch").front(), 5u);
    EXPECT_EQ(after.live_rows, laneRows);
    EXPECT_EQ(after.live_entries, laneEntries);
    EXPECT_EQ(after.last_published_stage, static_cast<std::int32_t>(kStage));
    EXPECT_EQ(after.last_consumed_stage, static_cast<std::int32_t>(kStage));
    const auto ticketHidden = f.read("ticket_hidden"), ticketExperts = f.read("ticket_experts"), ticketWeights = f.read("ticket_weights"), laneHidden = f.read("lane_hidden"), laneWeights = f.read("lane_weights");
    const auto rowIds = f.read<std::int32_t>("lane_row_ids"), offsets = f.read<std::int32_t>("lane_offsets"), experts = f.read<std::int32_t>("lane_experts"), original = f.read<std::int32_t>("lane_original"),
               places = f.read<std::int32_t>("lane_compact");
    const auto codes = f.read<std::int8_t>("input_codes");
    const auto scales = f.read("input_scales");
    // Fresh device memory holds 0xA5, so a word that nobody sent still does.
    const auto untouched = [&](const std::string &name, std::size_t from, std::size_t to) {
        const auto &bytes = actual.at(name);
        return std::all_of(bytes.begin() + static_cast<std::ptrdiff_t>(4 * from), bytes.begin() + static_cast<std::ptrdiff_t>(4 * to), [](auto b) { return b == 0xA5; });
    };
    int row = 0, entry = 0;
    for (std::size_t r = 0; r < R; ++r)
    {
        bool own = false;
        int place = 0;
        for (std::size_t slot = r * kRoutes; slot < (r + 1) * kRoutes; ++slot)
        {
            const int expert = static_cast<int>(ids[slot]);
            ASSERT_EQ(ticketExperts[slot], ids[slot]);
            ASSERT_EQ(ticketWeights[slot], weights[slot]);
            own |= participants[expert] == kOwnCPU;
            if (participants[expert] != kOtherCPU) continue;
            if (place == 0)
            {
                ASSERT_EQ(rowIds[row], static_cast<int>(r));
                ASSERT_EQ(offsets[row], entry);
            }
            ASSERT_EQ(experts[entry], expert);
            ASSERT_EQ(laneWeights[entry], weights[slot]);
            ASSERT_EQ(original[entry], static_cast<int>(slot));
            ASSERT_EQ(places[entry++], row * G::routes + place++);
        }
        if (own) ASSERT_EQ(std::memcmp(ticketHidden.data() + r * kHidden, normalized.data() + r * kHidden, 4 * kHidden), 0) << "row " << r;
        else ASSERT_TRUE(untouched("ticket_hidden", r * kHidden, (r + 1) * kHidden)) << "row " << r << " was sent to a CPU that computes nothing of it";
        if (!place) continue;
        const float *const sent = laneHidden.data() + static_cast<std::size_t>(row++) * kHidden;
        if (wire == MoEOverlayActivationPrefillWirePolicy::FP32Canonical) ASSERT_EQ(std::memcmp(sent, normalized.data() + r * kHidden, 4 * kHidden), 0) << "row " << r;
        else
        {
            ASSERT_EQ(std::memcmp(sent, codes.data() + r * kHidden, kHidden), 0) << "row " << r;
            ASSERT_EQ(std::memcmp(sent + kHidden / 4, scales.data() + r * kHidden / 32, kHidden / 32 * 4), 0) << "row " << r;
        }
    }
    EXPECT_EQ(offsets[row], entry);
    // Only the live rows and routes cross the host memory, not the capacity of the packets.
    EXPECT_EQ(after.published_payload_bytes, moeOverlayDispatchPayloadBytes(laneRows, laneEntries, G::hidden));
    EXPECT_TRUE(untouched("lane_hidden", laneRows * kHidden, static_cast<std::size_t>(capacity) * kHidden));
    for (const char *name : {"lane_experts", "lane_weights", "lane_original", "lane_compact"}) EXPECT_TRUE(untouched(name, laneEntries, entries)) << name;
    EXPECT_TRUE(untouched("ticket_hidden", R * kHidden, static_cast<std::size_t>(capacity) * kHidden));
    for (const char *name : {"ticket_experts", "ticket_weights"}) EXPECT_TRUE(untouched(name, R * kRoutes, entries)) << name;
    if (G::hidden == TinyGeometry::hidden && rows == 1) EXPECT_EQ(laneRows, 0u) << "this case is the one of a CPU without a route";
}
/** @brief The four kinds with odd and even starts, open groups, n-gram rows, a shortlist that fills inside the chunk, and bounded suffixes. */
template <class G> std::vector<ChunkCase> chunkCases(int rows, int ratioTwo, int ratioOne)
{
    using enum PreGridKind;
    return {{"first window layer", Window, 0, 0, rows, false, true},
            {"window layer with n-gram rows", Window, 0, G::window - 1, rows, true},
            {"source at the start", Source, 2, 0, rows},
            {"source behind an open group", Source, 2, 2 * ratioTwo + 1, rows, true},
            {"source at an even start", Source, 2, 2 * ratioTwo, rows},
            {"source of candidates, bounded", Source, 1, ratioOne, rows, false, false, CandidateUse::Publish, std::max(1, rows / 2)},
            {"source of candidates without queries", Source, 1, 3, rows, false, false, CandidateUse::Publish, 2, 5},
            {"selection inside candidates", Select, 1, ratioOne, rows, false, false, CandidateUse::Restrict, std::max(1, rows / 3), 0},
            {"reuse, suffix ends in the next chunk", Reuse, 1, ratioOne, rows, false, false, CandidateUse::None, 5, 4},
            {"reuse of ratio two", Reuse, 2, 2 * ratioTwo + 1, rows},
            {"head", Head, 0, 5, rows}};
}
} // namespace

TEST(CUDADeepSeekV41Chunks, TinyPreGrids)
{
    for (const auto dense : {TensorType::FP32, TensorType::BF16, TensorType::Q8_0})
        for (const int rows : {1, 2, 3, 14, 31})
            for (const auto &c : chunkCases<TinyGeometry>(rows, 11, 26)) replayPreChunk<TinyGeometry>(c, dense, 64);
}
TEST(CUDADeepSeekV41Chunks, TinyPostGrids)
{
    for (const auto dense : {TensorType::FP32, TensorType::BF16, TensorType::Q8_0})
        for (const int rows : {1, 2, 33, 64, 130})
            for (const auto routes : {Routes::Mixed, Routes::Skewed}) replayPostChunk<TinyGeometry>(rows, routes, dense);
    replayPostChunk<TinyGeometry>(20, Routes::Mixed, TensorType::BF16, 9, 3);
    for (const auto routes : {Routes::Mixed, Routes::Skewed}) replayPostChunk<TinyGeometry>(130, routes, TensorType::BF16, 0, 0, false, TensorType::BF16);
}
TEST(CUDADeepSeekV41ExpertPackets, KeepEveryByte)
{
    for (const int rows : {1, 2, 31, 32, 33, 64, 130}) replayExpertPackets<TinyGeometry>(rows);
    for (const int rows : {1, 63, 512}) replayExpertPackets<ReleaseGeometry>(rows);
    for (const int rows : {2, 130}) replayExpertPackets<TinyGeometry>(rows, PacketFault::None, MoEOverlayActivationPrefillWirePolicy::ExactQ8DispatchAllRoles);
    replayExpertPackets<ReleaseGeometry>(63, PacketFault::None, MoEOverlayActivationPrefillWirePolicy::ExactQ8DispatchAllRoles);
}
TEST(CUDADeepSeekV41ExpertPackets, AnAbortOfTheOtherRankEndsTheGrid)
{
    for (const int rows : {1, 33})
    {
        replayExpertPackets<TinyGeometry>(rows, PacketFault::PeerAborted);
        replayExpertPackets<TinyGeometry>(rows, PacketFault::AdmissionAborted);
    }
}
/** @brief The graphs of a card share the rows of their tickets layer by layer, keep headers of their own, and the whole memory is claimed once. */
TEST(CUDADeepSeekV41ExpertPackets, GraphsShareTheRowsOfTheirTickets)
{
    constexpr int kLayers = 3, kRows = 48, kTopK = 2, kWidth = 64, kFirst = 5;
    const auto card = DeviceId::cuda(0);
    if (!getBackendFor(card)) GTEST_SKIP() << "no CUDA backend";
    const auto bytes = MoEOverlaySerialTicketRows::physicalBytes(kLayers, kRows, kTopK, kWidth);
    PhysicalMemoryPlanBuilder plan;
    plan.add({.world_rank = 0, .device = DeviceId::cpu(), .total_bytes = 1ull << 30, .admission_available_bytes = 1ull << 30}, PhysicalMemoryOwner::ActivationTransportStaging, bytes);
    plan.add({.world_rank = 0, .device = card, .total_bytes = 1ull << 30, .admission_available_bytes = 1ull << 30}, PhysicalMemoryOwner::ExecutionWorkspace, 0);
    const auto memory = std::make_shared<PhysicalMemoryAuthority>(std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    const auto claimed = [&] { return memory->claimedBytes(DeviceId::cpu(), PhysicalMemoryOwner::ActivationTransportStaging, PhysicalMemoryMaterializationKind::NewAllocation); };
    {
        MoEOverlaySerialTicketRows shared(card, kFirst, kLayers, kRows, kTopK, kWidth, memory);
        EXPECT_EQ(claimed(), bytes);
        const std::array devices{card};
        const auto words = TransferEngine::instance().createMappedHostArena(devices);
        const auto bind = [&](MoEOverlayDispatchTicketStorage &ticket, int layer, int rows) {
            ticket.bindForGraphConstruction(ForwardGraphSubmissionIntent::Execute, layer, rows, kTopK, kWidth, card, 1, words, nullptr, &shared);
        };
        MoEOverlayDispatchTicketStorage large, small, next;
        bind(large, kFirst, kRows);
        bind(small, kFirst, 8);
        bind(next, kFirst + 1, kRows);
        EXPECT_TRUE(large.hasValidBoundIdentity());
        EXPECT_TRUE(small.hasValidBoundIdentity());
        EXPECT_LE(small.ticket().return_rows_fp32 + 8 * kWidth, large.ticket().return_rows_fp32 + kRows * kWidth);
        EXPECT_EQ(large.ticket().routing_indices_fp32, small.ticket().routing_indices_fp32);
        EXPECT_NE(large.ticket().header, small.ticket().header);
        EXPECT_NE(large.publicationTimelineAddress(), small.publicationTimelineAddress());
        EXPECT_EQ(large.ticket().header->bucket_row_capacity, kRows) << "the smaller graph has written the header of the larger one";
        const auto *const end = large.ticket().return_rows_fp32 + kRows * kWidth;
        EXPECT_LE(reinterpret_cast<const std::byte *>(end), reinterpret_cast<const std::byte *>(next.ticket().header)) << "two layers overlap";
        EXPECT_EQ(claimed(), bytes) << "another graph took more memory";
        MoEOverlayDispatchTicketStorage foreign;
        EXPECT_THROW(bind(foreign, kFirst, kRows + 1), std::logic_error);
    }
    EXPECT_EQ(claimed(), 0u);
}
/** @brief A route without an output must stop the grid, never leave the bytes of an earlier chunk in its slot. */
TEST(CUDADeepSeekV41ExpertPacketsDeathTest, ARouteWithoutAnOutputStopsTheGrid)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(replayExpertPackets<TinyGeometry>(33, PacketFault::NobodyServes), ::testing::ExitedWithCode(3), "stopped: ");
    EXPECT_EXIT(replayExpertPackets<TinyGeometry>(33, PacketFault::OutputMissing), ::testing::ExitedWithCode(3), "stopped: ");
}
class CUDADeepSeekV41ReleaseChunks : public ::testing::TestWithParam<int>
{
};
TEST_P(CUDADeepSeekV41ReleaseChunks, PreGrids)
{
    for (auto c : chunkCases<ReleaseGeometry>(GetParam(), 3000, 30000))
    {
        c.scoreRows = 200;
        c.attentionRows = 300;
        replayPreChunk<ReleaseGeometry>(c, TensorType::BF16, 40000);
    }
}
TEST_P(CUDADeepSeekV41ReleaseChunks, PostGrids)
{
    for (const auto routes : {Routes::Mixed, Routes::Skewed}) replayPostChunk<ReleaseGeometry>(GetParam(), routes, TensorType::BF16);
    if (GetParam() == 63) replayPostChunk<ReleaseGeometry>(GetParam(), Routes::Mixed, TensorType::BF16, 0, 0, false, TensorType::BF16);
}
INSTANTIATE_TEST_SUITE_P(Rows, CUDADeepSeekV41ReleaseChunks, ::testing::Values(1, 2, 63, 512, 513, 2048), [](const auto &info) { return "R" + std::to_string(info.param); });

/** @brief Device time of every grid for the largest chunk of a release layer. */
TEST(CUDADeepSeekV41Chunks, DISABLED_ReleaseGridTimes)
{
    using enum PreGridKind;
    const char *rows = std::getenv("DEEPSEEK41_CHUNK");
    const int R = rows ? std::atoi(rows) : 2048;
    for (ChunkCase c : {ChunkCase{"window", Window, 0, 4096, R}, {"window, n-gram rows", Window, 0, 4096, R, true}, {"source", Source, 2, 4096, R},
                        {"source of candidates", Source, 1, 4096, R, false, false, CandidateUse::Publish}, {"selection", Select, 1, 4096, R, false, false, CandidateUse::Restrict},
                        {"reuse", Reuse, 2, 4096, R}})
    {
        c.scoreRows = c.attentionRows = 512;
        std::cout << "  " << c.name << ", rows " << R << "\n";
        replayPreChunk<ReleaseGeometry>(c, TensorType::BF16, 8192, true);
    }
    std::cout << "  post, rows " << R << "\n";
    replayPostChunk<ReleaseGeometry>(R, Routes::Mixed, TensorType::BF16, 0, 0, true);
}

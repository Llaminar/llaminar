/**
 * @file Test__CUDADeepSeekV41Chunks.cpp
 * @brief A chunk grid gives every row the bytes that the decode grid gives it alone.
 *
 * The decode grids are checked against the CPU and FP64 in Test__CUDADeepSeekV41Grids.cpp. Here the same rows run once through them, one
 * by one, and once through a single chunk grid from the same state. Every operand that a later grid reads must be equal: streams, read
 * and write weights, window ring, compressed KV and index records, open groups, shortlists, candidate blocks, outputs and routed experts.
 */
#include "DeepSeekV41GridFixture.h"

#include <iostream>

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
/** @brief The decode grid's view of one row of a chunk. */
template <class G> PreGridArguments rowOf(PreGridArguments a, int r)
{
    constexpr std::size_t kHidden = G::hidden, kWidth = G::heads * G::headDim, kLow = G::outputGroups * G::outputRank;
    a.extents = {.position = a.extents.position + r, .capacity = 1};
    advance(a.prologue.embedding, r, kHidden); advance(a.prologue.slots, r, G::routes * kHidden); advance(a.prologue.routeWeights, r, G::routes);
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

template <class G> void replayPreChunk(const ChunkCase &c, TensorType dense, int poolRows)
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
    a.extents = {.position = f.upload("position", positions), .rows = f.upload("rows", std::vector{c.rows}), .rowsAfter = f.upload("rows_after", std::vector{c.rowsAfter}),
                 .capacity = c.rows + 3, .inputLimit = c.queryLimit && !owns ? c.queryLimit + G::window - 1 : 0, .queryLimit = c.queryLimit, .chunk = true};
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
        a.prologue.routeWeights = f.upload("route_weights", f.gain(R * G::routes));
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
                    // Every second block and the newest one; every row has its own.
                    const int blocks = (c.first + r + 1 + G::candidateBlockSize - 1) / G::candidateBlockSize;
                    int used = 0;
                    for (int b = (blocks + r) % 2; b < blocks && used < G::candidateBlocks; b += blocks > G::candidateBlocks ? 2 : 1) candidates[r * G::candidateBlocks + used++] = b;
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
    for (int r = c.rows - inputs; r < c.rows; ++r) preparePreGrid(DeviceId::cuda(0), geometry, rowOf<G>(a, r))->record(f.stream);
    cudaOk(cudaStreamSynchronize(f.stream));
    const auto expected = f.snapshot();
    f.restore(before);
    const auto program = preparePreGrid(DeviceId::cuda(0), geometry, a);
    const auto resources = program->resources();
    EXPECT_EQ(resources.privateBytes, 0u);
    std::cout << "  " << c.name << " " << tensorTypeName(dense) << ", rows " << c.rows << " from " << c.first << " (" << inputs << ", " << queries << "): " << program->work().blocks(inputs)
              << " blocks, " << resources.registers << " registers, " << resources.sharedBytes << " shared bytes\n";
    f.run(*program, inputs);
    const auto actual = f.snapshot();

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
    f.expectGuards();
    for (int repeat = 0; repeat < 2; ++repeat)
    {
        f.restore(before);
        f.run(*program, inputs);
        ASSERT_EQ(f.snapshot(), actual) << "repeat " << repeat;
    }
}

enum class Routes { Mixed, Skewed };
template <class G> void replayPostChunk(int rows, Routes routes, TensorType dense, int limit = 0, int rowsAfter = 0)
{
    SCOPED_TRACE("post, rows " + std::to_string(rows) + ", " + tensorTypeName(dense));
    GridFixture f(static_cast<unsigned>(rows));
    constexpr std::size_t kHidden = G::hidden, kRoutes = G::routes, kInner = G::expertWidth;
    const auto R = static_cast<std::size_t>(rows);
    PostGridArguments a;
    a.normEps = a.hcEps = 1e-6f;
    a.sinkhornIters = 20;
    a.routeScale = 2.5f;
    a.routedLimit = a.sharedLimit = 0.4f;
    std::vector<std::int32_t> positions(R);
    for (int r = 0; r < rows; ++r) positions[r] = 17 + r;
    a.extents = {.position = f.upload("position", positions), .rows = f.upload("rows", std::vector{rows}), .rowsAfter = f.upload("rows_after", std::vector{rowsAfter}),
                 .capacity = rows + 5, .inputLimit = limit, .queryLimit = limit, .chunk = true};
    const int inputs = trailingRows(limit, rows, rowsAfter), firstRow = rows - inputs;
    a.trunk = f.upload("trunk", f.uniform(R * 4 * kHidden, 3));
    a.attention = f.upload("attention", f.uniform(R * kHidden));
    a.attentionPost = f.upload("attention_post", f.gain(R * 4));
    a.attentionComb = f.upload("attention_comb", f.gain(R * 16));
    a.mixer = {.weight = f.upload("mixer_fn", f.uniform(24 * 4 * kHidden, 1.0f / std::sqrt(4.0f * kHidden))), .scale = f.upload("mixer_scale", f.gain(3)), .base = f.upload("mixer_base", f.normal(24)),
               .products = f.buffer<float>("mixer_products", R * kMixStride), .pre = f.upload("pre", f.gain(R * 4)), .post = f.buffer<float>("post", R * 4), .comb = f.buffer<float>("comb", R * 16)};
    a.normalized = f.buffer<float>("normalized", R * kHidden);
    a.normGain = f.upload("norm_gain", f.gain(kHidden));
    std::vector<TestMatrix> matrices;
    const auto matrix = [&](const char *name, int outputs, int in, TensorType type) { return matrices.emplace_back(f.matrix(name, outputs, in, type)).grid; };
    a.router = matrix("ffn_gate_inp", G::experts, G::hidden, dense == TensorType::Q8_0 ? TensorType::FP32 : dense);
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
    const ExpertBank<G> bank(f);
    a.runtime = bank.runtime;

    const auto geometry = admitGridGeometry(GridShape::of<G>());
    const auto before = f.snapshot();
    for (int r = firstRow; r < rows; ++r)
    {
        auto one = a;
        one.extents = {.position = a.extents.position + r, .capacity = 1};
        advance(one.trunk, r, 4 * kHidden); advance(one.attention, r, kHidden); advance(one.attentionPost, r, 4); advance(one.attentionComb, r, 16); advance(one.normalized, r, kHidden);
        advance(one.mixer.products, r, kMixStride); advance(one.mixer.pre, r, 4); advance(one.mixer.post, r, 4); advance(one.mixer.comb, r, 16);
        advance(one.routerLogits, r, G::experts); advance(one.routeIds, r, kRoutes); advance(one.routeWeights, r, kRoutes); advance(one.slots, r, kRoutes * kHidden);
        advance(one.sharedGateRow, r, kInner); advance(one.sharedUpRow, r, kInner); advance(one.shared, r, kHidden);
        preparePostGrid(DeviceId::cuda(0), geometry, one)->record(f.stream);
    }
    cudaOk(cudaStreamSynchronize(f.stream));
    const auto expected = f.snapshot();
    f.restore(before);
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
    f.expectGuards();
    f.restore(before);
    f.run(*program, inputs);
    ASSERT_EQ(f.snapshot(), actual);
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
}
INSTANTIATE_TEST_SUITE_P(Rows, CUDADeepSeekV41ReleaseChunks, ::testing::Values(1, 2, 63, 512, 513, 2048), [](const auto &info) { return "R" + std::to_string(info.param); });

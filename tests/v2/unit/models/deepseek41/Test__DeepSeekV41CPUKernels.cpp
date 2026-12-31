/**
 * @file Test__DeepSeekV41CPUKernels.cpp
 * @brief A complete tiny DeepSeek-V4.1 decoder over the production CPU primitives.
 *
 * Expected logits and shortlists come from the Python reference, for a model in which no rounding decision depends on
 * the last bits (make_tiny_model_golden.py). The other tests require identical BYTES for any
 * chunking, for decode, for the bounded prefill suffix and for any thread count: these are properties the engine
 * relies on for prefix reuse, and rounding of stored state would turn a single differing bit into a visible error.
 */
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "kernels/deepseek41/DeepSeekV41Kernels.h"
#include "models/deepseek41/DeepSeekV41Config.h"

#include <gtest/gtest.h>
#include <omp.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace llaminar2;
using namespace llaminar2::deepseek41;

namespace
{
#include "fixtures/deepseek41_tiny_model_golden.inc"

constexpr int kVocab = 50, kLayers = 8, kHidden = 64, kHeads = 4, kDim = 64, kRank = 32, kLow = 32, kWindow = 4, kIndexHeads = 4, kIndexDim = 32,
              kTopK = 5, kBlocks = 3, kBlockSize = 4, kExperts = 6, kUsed = 2, kInner = 48, kContext = 64, kLength = static_cast<int>(std::size(kTokens));
constexpr int kRatio[kLayers] = {0, 2, 2, 2, 1, 1, 1, 1}, kSource[kLayers] = {-1, 1, 1, 3, 4, 4, 4, 4};
constexpr float kEps = 1e-20f, kHCEps = 1e-6f;
constexpr int kLastSource = 4;
using Values = std::vector<float>;

/** @brief Weights as a pure function of name and index; see make_tiny_model_golden.py. */
Values uniform(const std::string &name, std::size_t count)
{
    std::uint64_t seed = 0xCBF29CE484222325ull;
    for (const char c : std::to_string(kSalt) + ":" + name) seed = (seed ^ static_cast<unsigned char>(c)) * 0x100000001B3ull;
    Values out(count);
    for (std::size_t i = 0; i < count; ++i)
    {
        std::uint64_t z = seed + (i + 1) * 0x9E3779B97F4A7C15ull;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        out[i] = static_cast<float>(z >> 40) * 0x1p-23f - 1.0f;
    }
    return out;
}

const Values &matrix(const std::string &name, int rows, int columns)
{
    static std::map<std::string, Values> cache;
    auto [entry, fresh] = cache.try_emplace(name);
    if (fresh)
    {
        entry->second = uniform(name, static_cast<std::size_t>(rows) * columns);
        const float scale = 1.75f / std::sqrt(static_cast<float>(columns));
        for (float &v : entry->second) v *= scale;
    }
    return entry->second;
}
const Values &gain(const std::string &name, int count)
{
    static std::map<std::string, Values> cache;
    auto [entry, fresh] = cache.try_emplace(name);
    if (fresh)
    {
        entry->second = uniform(name, count);
        for (float &v : entry->second) v = v * 0.25f + 1.0f;
    }
    return entry->second;
}

/** @brief Serial product; its value does not depend on the number of rows. */
Values multiply(const float *x, int rows, int columns, const float *weight, int outputs)
{
    Values y(static_cast<std::size_t>(rows) * outputs);
    for (int r = 0; r < rows; ++r)
        for (int o = 0; o < outputs; ++o)
        {
            float sum = 0;
            for (int k = 0; k < columns; ++k) sum = std::fma(x[r * columns + k], weight[o * columns + k], sum);
            y[r * outputs + o] = sum;
        }
    return y;
}

DeepSeekV41EngramGeometry engramGeometry()
{
    DeepSeekV41EngramGeometry g;
    g.layers = {0, 2};
    g.maximumOrder = 3;
    g.headsPerOrder = 2;
    g.compressedPad = 1;
    g.multipliers = {12345677, 7654321, 1111111, 9999991, 3333333, 5555555};
    g.primes = {11, 13, 17, 19, 23, 29, 31, 37};
    g.offsets = {0, 11, 24, 41, 60, 83, 112, 143};
    return g;
}

/** @brief Request state exactly as the engine will keep it: packed rings, shared pools, one open group per source. */
struct State
{
    int frontier = 0;
    std::vector<std::uint8_t> ring[kLayers], kv[kLayers], index[kLayers];
    Values carryKV[kLayers], carryScore[kLayers];
    State()
    {
        for (int l = 0; l < kLayers; ++l)
        {
            ring[l].assign(kWindow * WindowKVFormat{kDim}.bytes(), 0xAA); // Poison: an early read must show.
            if (kSource[l] != l) continue;
            const int rows = kContext / kRatio[l];
            kv[l].assign(rows * CompressedKVFormat{kDim}.bytes(), 0xAA);
            index[l].assign(rows * IndexKeyFormat{kIndexDim}.bytes(), 0xAA);
            carryKV[l].assign(kRatio[l] * kDim, NAN);
            carryScore[l].assign(kRatio[l] * kDim, NAN);
        }
    }
};

struct Output
{
    int first = 0; ///< Position of the first logit row.
    Values logits;
    std::map<int, std::vector<std::int32_t>> selected; ///< By index layer.
};

/**
 * @brief Run one chunk.
 * @param promptEnd With a value, layers behind the last source compute only what the last prompt row needs.
 */
Output forward(State &s, int rows, int promptEnd = 0)
{
    const auto v4 = deepseek4::createCPUDeepSeekV4Kernels();
    const auto need = [&](int layer) { // First input position of a layer.
        if (!promptEnd || layer <= kLastSource) return 0;
        return layer == kLayers ? promptEnd - 1 : std::max(0, promptEnd - 1 - (kWindow - 1) * (kLayers - layer));
    };
    const RopePolicy plain = RopePolicy::make(16, 1e4f, 0, 1, 32, 1), yarn = RopePolicy::make(16, 1.6e5f, 64, 16, 32, 1);
    Output out;
    RowSpan in{s.frontier, rows};
    const int end = in.end();
    Values trunk(static_cast<std::size_t>(rows) * 4 * kHidden), pre(rows * 4, 0.0f);
    const Values &embedding = matrix("token_embd.weight", kVocab, kHidden);
    for (int r = 0; r < rows; ++r)
    {
        pre[r * 4] = 1;
        for (int j = 0; j < 4; ++j) std::copy_n(embedding.data() + kTokens[in.first + r] * kHidden, kHidden, trunk.data() + (r * 4 + j) * kHidden);
    }
    std::vector<std::int32_t> selected, candidates;
    int selectedFirst = 0;
    const auto dropTo = [&](Values &v, int width, int from) { v.erase(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(from) * width); };
    for (int l = 0; l < kLayers; ++l)
    {
        const std::string p = "blk." + std::to_string(l) + ".";
        const RopePolicy &rope = kRatio[l] ? yarn : plain;
        if (l == 0 || l == 2)
        {
            static const auto geometry = engramGeometry();
            Values looked(static_cast<std::size_t>(in.rows) * 32);
            const Values &table = matrix("per_layer_token_embd.weight", 180, 8);
            for (int r = 0; r < in.rows; ++r)
            {
                std::int32_t history[3];
                std::int64_t ids[4];
                for (int b = 0; b < 3; ++b) history[b] = in.first + r - b < 0 ? 1 : kTokens[in.first + r - b] / 2;
                geometry.hash(l / 2, history, ids);
                for (int h = 0; h < 4; ++h) std::copy_n(table.data() + ids[h] * 8, 8, looked.data() + r * 32 + h * 8);
            }
            const Values projected = multiply(looked.data(), in.rows, 32, matrix(p + "engram_kv.weight", 5 * kHidden, 32).data(), 5 * kHidden);
            cpuEngramWrite({.rows = in.rows, .hidden = kHidden, .eps = kEps, .projected = projected.data(),
                            .weight = gain(p + "engram_gate.weight", 4 * kHidden).data(), .trunk = trunk.data()});
        }
        Values x(static_cast<std::size_t>(in.rows) * kHidden);
        cpuHCRead({.rows = in.rows, .hidden = kHidden, .eps = kEps, .trunk = trunk.data(), .pre = pre.data(), .gain = gain(p + "attn_norm.weight", kHidden).data(), .output = x.data()});
        const bool source = kSource[l] == l;
        if (source)
        {
            const Values kv = multiply(x.data(), in.rows, kHidden, matrix(p + "attn_compressor_kv.weight", kDim, kHidden).data(), kDim);
            const Values score = multiply(x.data(), in.rows, kHidden, matrix(p + "attn_compressor_gate.weight", kDim, kHidden).data(), kDim);
            const int groups = in.endGroup(kRatio[l]) - in.firstGroup(kRatio[l]);
            Values latent(static_cast<std::size_t>(groups) * kDim + 1);
            cpuCompress({.span = in, .ratio = kRatio[l], .dim = kDim, .eps = kEps, .kv = kv.data(), .score = score.data(), .carryKV = s.carryKV[l].data(),
                         .carryScore = s.carryScore[l].data(), .gain = gain(p + "attn_compressor_norm.weight", kDim).data(), .latent = latent.data()});
            Values key = multiply(latent.data(), groups, kDim, matrix(p + "indexer.attn_k.weight", kIndexDim, kDim).data(), kIndexDim);
            key.push_back(0);
            PublishArgs publish{.span = in, .ratio = kRatio[l], .dim = kIndexDim, .poolRows = kContext / kRatio[l], .record = PublishArgs::Record::IndexKey,
                                .gain = gain(p + "indexer.k_norm.weight", kIndexDim).data(), .eps = kEps, .rope = rope, .values = key.data(), .pool = s.index[l].data()};
            cpuPublish(publish);
            publish.dim = kDim;
            publish.record = PublishArgs::Record::CompressedKV;
            publish.gain = nullptr;
            publish.values = latent.data();
            publish.pool = s.kv[l].data();
            cpuPublish(publish);
        }
        const int firstQuery = std::max(in.first, need(l + 1));
        const RowSpan queries{firstQuery, std::max(0, end - firstQuery)};
        const int skipped = in.rows - queries.rows;
        Values kv = multiply(x.data(), in.rows, kHidden, matrix(p + "attn_kv.weight", kDim, kHidden).data(), kDim);
        kv.push_back(0);
        cpuHeads({.span = in, .heads = 1, .dim = kDim, .normalize = true, .eps = kEps, .gain = gain(p + "attn_kv_a_norm.weight", kDim).data(), .rope = rope,
                  .rounding = HeadRounding::WindowKV, .data = kv.data()});
        const WindowStoreArgs store{.span = in, .dim = kDim, .window = kWindow, .kv = kv.data(), .ring = s.ring[l].data()};
        if (queries.rows == 0)
        {
            cpuWindowStore(store);
            // Behind the last source nothing reads these rows again; the next layers start at later positions.
            in = {end, 0};
            trunk.clear();
            pre.clear();
            if (l >= kLastSource) { bool more = false; for (int n = l + 1; n < kLayers; ++n) more |= end > need(n); if (!more) break; }
            continue;
        }
        dropTo(x, kHidden, skipped);
        Values qr = multiply(x.data(), queries.rows, kHidden, matrix(p + "attn_q_a.weight", kRank, kHidden).data(), kRank);
        cpuHeads({.span = queries, .heads = 1, .dim = kRank, .normalize = true, .eps = kEps, .gain = gain(p + "attn_q_a_norm.weight", kRank).data(), .rope = {.ropeDim = 0}, .data = qr.data()});
        Values q = multiply(qr.data(), queries.rows, kRank, matrix(p + "attn_q_b.weight", kHeads * kDim, kRank).data(), kHeads * kDim);
        cpuHeads({.span = queries, .heads = kHeads, .dim = kDim, .rope = rope, .data = q.data()});
        const bool selects = source || l == 6;
        if (selects)
        {
            Values iq = multiply(qr.data(), queries.rows, kRank, matrix(p + "indexer.attn_q_b.weight", kIndexHeads * kIndexDim, kRank).data(), kIndexHeads * kIndexDim);
            cpuHeads({.span = queries, .heads = kIndexHeads, .dim = kIndexDim, .rope = rope, .rounding = HeadRounding::IndexKey, .data = iq.data()});
            const Values weights = multiply(x.data(), queries.rows, kHidden, matrix(p + "indexer.proj.weight", kIndexHeads, kHidden).data(), kIndexHeads);
            ShortlistArgs list{.span = queries, .heads = kIndexHeads, .dim = kIndexDim, .ratio = kRatio[l], .topK = kTopK, .poolRows = kContext / kRatio[l],
                               .query = iq.data(), .weights = weights.data(), .weightScale = 1.0f / std::sqrt(static_cast<float>(kIndexDim * kIndexHeads)),
                               .pool = s.index[kSource[l]].data(), .use = l == 4 ? CandidateUse::Publish : l > 4 ? CandidateUse::Restrict : CandidateUse::None,
                               .candidateBlocks = kBlocks, .blockSize = kBlockSize, .scoreRows = 7};
            if (l == 4) candidates.assign(queries.rows * kBlocks, -9);
            // A later layer may query fewer rows than the source that published them.
            list.candidates = candidates.empty() ? nullptr : candidates.data() + candidates.size() - static_cast<std::size_t>(queries.rows) * kBlocks;
            Values scores(list.scoreStride() * list.scoreRows, NAN);
            selected.assign(static_cast<std::size_t>(queries.rows) * kTopK, -9);
            list.scores = scores.data();
            list.selected = selected.data();
            cpuShortlist(list);
            selectedFirst = queries.first;
            out.selected[l] = selected;
        }
        Values attended(q.size());
        cpuAttention({.queries = queries, .keys = in, .heads = kHeads, .dim = kDim, .window = kWindow, .topK = kRatio[l] ? kTopK : 0,
                      .scale = 1.0f / std::sqrt(static_cast<float>(kDim)), .rope = rope, .query = q.data(), .chunkKV = kv.data(), .ring = s.ring[l].data(),
                      .pool = kRatio[l] ? s.kv[kSource[l]].data() : nullptr,
                      .selected = kRatio[l] ? selected.data() + static_cast<std::size_t>(queries.first - selectedFirst) * kTopK : nullptr,
                      .sinks = [&] { static std::map<int, Values> sinks; auto [e, fresh] = sinks.try_emplace(l); if (fresh) e->second = uniform(p + "attn_sinks.weight", kHeads); return e->second.data(); }(),
                      .output = attended.data()});
        cpuWindowStore(store);
        const deepseek4::RowExtent extent{queries.rows};
        Values low(static_cast<std::size_t>(queries.rows) * kLow);
        v4->groupedProjection({.extent = extent, .groups = 2, .rank = 16, .groupWidth = 128, .format = deepseek4::WeightFormat::FP32,
                               .weight = matrix(p + "attn_output_a.weight", kLow, 128).data(), .input = attended.data(), .output = low.data()}, nullptr);
        Values block = multiply(low.data(), queries.rows, kLow, matrix(p + "attn_output_b.weight", kHidden, kLow).data(), kHidden);

        dropTo(trunk, 4 * kHidden, skipped);
        Values post(queries.rows * 4), comb(queries.rows * 16);
        pre.assign(queries.rows * 4, NAN);
        const auto mix = [&](const char *part) {
            Values mixes(queries.rows * 24);
            const Values base = uniform(p + "hc_" + part + "_base.weight", 24);
            cpuHCMix({.rows = queries.rows, .hidden = kHidden, .sinkhornIters = 20, .normEps = kEps, .hcEps = kHCEps, .trunk = trunk.data(),
                      .weight = matrix(p + "hc_" + part + "_fn.weight", 24, 4 * kHidden).data(), .mixes = mixes.data(),
                      .scale = gain(p + "hc_" + part + "_scale.weight", 3).data(), .base = base.data(), .nextPre = pre.data(), .post = post.data(), .comb = comb.data()});
        };
        const auto write = [&] {
            v4->hcWrite({.extent = extent, .hidden = kHidden, .block = block.data(), .post = post.data(), .comb = comb.data(), .trunk = trunk.data(), .output = trunk.data()}, nullptr);
        };
        mix("attn");
        write();
        Values y(static_cast<std::size_t>(queries.rows) * kHidden);
        cpuHCRead({.rows = queries.rows, .hidden = kHidden, .eps = kEps, .trunk = trunk.data(), .pre = pre.data(), .gain = gain(p + "ffn_norm.weight", kHidden).data(), .output = y.data()});
        mix("ffn");
        const Values logits = multiply(y.data(), queries.rows, kHidden, matrix(p + "ffn_gate_inp.weight", kExperts, kHidden).data(), kExperts);
        const Values bias = uniform(p + "exp_probs_b.bias", kExperts);
        std::vector<std::int32_t> ids(queries.rows * kUsed);
        Values routes(queries.rows * kUsed);
        v4->route({.extent = extent, .experts = kExperts, .topK = kUsed, .routeScale = 1.5f, .logits = logits.data(), .bias = bias.data(), .ids = ids.data(), .weights = routes.data()}, nullptr);
        const auto expert = [&](const float *row, const std::string &kind, int id) {
            const int count = id < 0 ? 1 : kExperts;
            const auto weight = [&](const char *role, int o, int k) { return matrix(p + "ffn_" + role + kind, count * o, k).data() + (id < 0 ? 0 : id * o * k); };
            Values g = multiply(row, 1, kHidden, weight("gate", kInner, kHidden), kInner), u = multiply(row, 1, kHidden, weight("up", kInner, kHidden), kInner);
            for (int i = 0; i < kInner; ++i) { const float a = std::min(g[i], 10.f); g[i] = a / (1 + std::exp(-a)) * std::clamp(u[i], -10.f, 10.f); }
            return multiply(g.data(), 1, kInner, weight("down", kHidden, kInner), kHidden);
        };
        for (int r = 0; r < queries.rows; ++r)
        {
            Values sum = expert(y.data() + r * kHidden, "_shexp.weight", -1);
            for (int k = 0; k < kUsed; ++k)
            {
                const Values part = expert(y.data() + r * kHidden, "_exps.weight", ids[r * kUsed + k]);
                for (int c = 0; c < kHidden; ++c) sum[c] += routes[r * kUsed + k] * part[c];
            }
            std::copy(sum.begin(), sum.end(), block.begin() + r * kHidden);
        }
        write();
        in = queries;
    }
    s.frontier = end;
    out.first = in.first;
    if (in.rows == 0) return out;
    Values x(static_cast<std::size_t>(in.rows) * kHidden);
    cpuHCRead({.rows = in.rows, .hidden = kHidden, .eps = kEps, .trunk = trunk.data(), .pre = pre.data(), .gain = gain("output_norm.weight", kHidden).data(), .output = x.data()});
    out.logits = multiply(x.data(), in.rows, kHidden, matrix("output.weight", kVocab, kHidden).data(), kVocab);
    return out;
}

const Output &whole()
{
    static const Output result = [] { State s; return forward(s, kLength); }();
    return result;
}
void expectSameBytes(const float *a, const float *b, std::size_t count, const std::string &what)
{
    ASSERT_EQ(std::memcmp(a, b, count * sizeof(float)), 0) << what;
}
} // namespace

TEST(DeepSeekV41CPUKernels, MatchesTheReferenceDecoder)
{
    const auto &out = whole();
    const int layers[] = {1, 3, 4, 6};
    // Earlier rows do not depend on later ones, so the leading rows stand for a prompt of that length.
    constexpr std::size_t checked = std::size(kLogits) / kVocab;
    static_assert(std::size(kSelected) == 4 * checked * kTopK);
    for (int i = 0; i < 4; ++i)
        for (std::size_t k = 0; k < checked * kTopK; ++k)
            ASSERT_EQ(out.selected.at(layers[i])[k], kSelected[i * checked * kTopK + k]) << "layer " << layers[i] << " row " << k / kTopK;
    ASSERT_EQ(out.logits.size(), static_cast<std::size_t>(kLength) * kVocab);
    float worst = 0, largest = 0;
    ASSERT_TRUE(std::ranges::all_of(out.logits, [](float v) { return std::isfinite(v); }));
    for (std::size_t i = 0; i < std::size(kLogits); ++i)
    {
        worst = std::max(worst, std::abs(out.logits[i] - kLogits[i]));
        largest = std::max(largest, std::abs(kLogits[i]));
    }
    RecordProperty("worst", std::to_string(worst));
    EXPECT_GT(largest, 0.5f) << "an all-zero expectation would prove nothing";
    EXPECT_LT(worst, 2e-4f) << "largest logit " << largest;
}

TEST(DeepSeekV41CPUKernels, ChunkingDoesNotChangeOneByte)
{
    for (const std::vector<int> &pattern : std::vector<std::vector<int>>{{1}, {2}, {3}, {7}, {1, 4, 2}, {32}, {kLength - 1, 1}})
    {
        State s;
        for (std::size_t i = 0; s.frontier < kLength; ++i)
        {
            const int first = s.frontier, rows = std::min(pattern[i % pattern.size()], kLength - first);
            const auto out = forward(s, rows);
            ASSERT_EQ(out.first, first);
            expectSameBytes(out.logits.data(), whole().logits.data() + first * kVocab, out.logits.size(), "chunk of " + std::to_string(rows) + " at " + std::to_string(first));
        }
    }
}

TEST(DeepSeekV41CPUKernels, BoundedPrefillThenDecodeDoesNotChangeOneByte)
{
    for (const int prompt : {1, 3, 10, 13, 14, 30, 45})
        for (const int chunk : {1, 4, 9, 64})
        {
            State s;
            Output last;
            while (s.frontier < prompt) last = forward(s, std::min(chunk, prompt - s.frontier), prompt);
            const std::string where = "prompt " + std::to_string(prompt) + " chunk " + std::to_string(chunk);
            ASSERT_EQ(last.first, prompt - 1) << where;
            ASSERT_EQ(last.logits.size(), static_cast<std::size_t>(kVocab)) << where;
            expectSameBytes(last.logits.data(), whole().logits.data() + (prompt - 1) * kVocab, kVocab, where);
            while (s.frontier < kLength)
            {
                const int at = s.frontier;
                const auto out = forward(s, 1);
                expectSameBytes(out.logits.data(), whole().logits.data() + at * kVocab, kVocab, where + " decode " + std::to_string(at));
            }
        }
}

TEST(DeepSeekV41CPUKernels, ThreadCountDoesNotChangeOneByte)
{
    const int before = omp_get_max_threads();
    for (const int threads : {1, 3, 8})
    {
        omp_set_num_threads(threads);
        State s;
        const auto out = forward(s, kLength);
        expectSameBytes(out.logits.data(), whole().logits.data(), out.logits.size(), std::to_string(threads) + " threads");
    }
    omp_set_num_threads(before);
}

/** @brief Frequencies of the release model, bit for bit as the official code computes them (rope_frequencies of the reference). */
TEST(DeepSeekV41CPUKernels, FrequenciesAreTheOfficialOnes)
{
    constexpr std::uint32_t window[] = {
        0x3F800000, 0x3F3FF911, 0x3F0FF59A, 0x3ED7E89B, 0x3EA1E89B, 0x3E72D423, 0x3E361887, 0x3E088D77, 0x3DCCCCCD, 0x3D99940D, 0x3D6655C2,
        0x3D2CBA15, 0x3D0186E3, 0x3CC2434F, 0x3C91AD39, 0x3C5A7BF2, 0x3C23D70A, 0x3BF5B9B0, 0x3BB8449C, 0x3B8A2E77, 0x3B4F3E38, 0x3B1B690D,
        0x3AE91528, 0x3AAEC98E, 0x3A83126F, 0x3A44948C, 0x3A136A16, 0x39DD1725, 0x39A5CB60, 0x3978A815, 0x393A7753, 0x390BD472};
    constexpr std::uint32_t compressed[] = {
        0x3F800000, 0x3F300A3A, 0x3EF21C1F, 0x3EA67D01, 0x3E64F92E, 0x3E1D7475, 0x3DD88CB4, 0x3D94E963, 0x3D4CCCCD, 0x3D0CD4FB, 0x3CC1B019,
        0x3C8530CE, 0x3C372DBF, 0x3BFBED88, 0x3BAD3D5E, 0x3B6E4237, 0x3B147AE1, 0x3AB714E0, 0x3A5EBDB6, 0x3A0530CE, 0x399BB3AF, 0x39305978,
        0x38BE904D, 0x383E9B5F, 0x37A3D70C, 0x36B443D0, 0x3677EBA6, 0x362A7BE8, 0x35EA77FF, 0x35A13BDC, 0x355DBF30, 0x35187C4D};
    const RopePolicy plain = RopePolicy::make(64, 1e4f, 0, 1, 32, 1), yarn = RopePolicy::make(64, 1.6e5f, 65536, 16, 32, 1);
    for (int pair = 0; pair < 32; ++pair)
    {
        EXPECT_EQ(std::bit_cast<std::uint32_t>(ropeFrequency(plain, pair)), window[pair]) << "window pair " << pair;
        EXPECT_EQ(std::bit_cast<std::uint32_t>(ropeFrequency(yarn, pair)), compressed[pair]) << "compressed pair " << pair;
    }
}

/** @brief The mixer sums 20,480 products per output in the release model: accurate, and the same bits for any chunk and thread count. */
TEST(DeepSeekV41CPUKernels, MixerProductIsAccurateAndIndependentOfTheChunk)
{
    constexpr int hidden = 5120, rows = 7, width = 4 * hidden;
    // Values with a mean, because the rounding errors of one long chain then add up.
    Values trunk = uniform("mixer trunk", static_cast<std::size_t>(rows) * width), weight = uniform("mixer weight", 24 * width);
    for (auto *values : {&trunk, &weight})
        for (float &v : *values) v += 1.5f;
    const Values scale(3, 0.01f), base(24, 0.0f);
    const auto run = [&](int first, int count) {
        Values out(count * 24, NAN), pre(count * 4), post(count * 4), comb(count * 16);
        cpuHCMix({.rows = count, .hidden = hidden, .normEps = kEps, .hcEps = kHCEps, .trunk = trunk.data() + static_cast<std::size_t>(first) * width,
                  .weight = weight.data(), .mixes = out.data(), .scale = scale.data(), .base = base.data(), .nextPre = pre.data(), .post = post.data(), .comb = comb.data()});
        for (const auto *part : {&pre, &post, &comb}) out.insert(out.end(), part->begin(), part->end());
        return out;
    };
    const int before = omp_get_max_threads();
    omp_set_num_threads(1);
    const auto chunk = run(0, rows);
    double worst = 0;
    for (int r = 0; r < rows; ++r)
        for (int o = 0; o < 24; ++o)
        {
            double exact = 0;
            for (int k = 0; k < width; ++k) exact += static_cast<double>(trunk[static_cast<std::size_t>(r) * width + k]) * weight[static_cast<std::size_t>(o) * width + k];
            worst = std::max(worst, std::abs(chunk[r * 24 + o] / exact - 1));
        }
    RecordProperty("worst", std::to_string(worst));
    EXPECT_LT(worst, 5e-7);
    for (const int threads : {3, 8})
    {
        omp_set_num_threads(threads);
        const auto again = run(0, rows);
        EXPECT_EQ(std::memcmp(again.data(), chunk.data(), chunk.size() * sizeof(float)), 0) << threads << " threads";
        for (int r = 0; r < rows; ++r)
        {
            const auto alone = run(r, 1);
            EXPECT_EQ(std::memcmp(alone.data(), chunk.data() + r * 24, 24 * sizeof(float)), 0) << "row " << r;
            EXPECT_EQ(std::memcmp(alone.data() + 24, chunk.data() + rows * 24 + r * 4, 4 * sizeof(float)), 0) << "row " << r;
        }
    }
    omp_set_num_threads(before);
}

/** @brief The two-level selection against its definition, with many more blocks than are kept. */
TEST(DeepSeekV41CPUKernels, CandidateSelectionFollowsItsDefinition)
{
    constexpr int entries = 301, heads = 6, dim = 128, topK = 20, keep = 9, size = 8, first = 150, rows = entries - first;
    const IndexKeyFormat format{dim};
    std::vector<std::uint8_t> pool(static_cast<std::size_t>(entries) * format.bytes());
    const Values raw = uniform("keys", static_cast<std::size_t>(entries) * dim);
    for (int e = 0; e < entries; ++e) format.pack(raw.data() + e * dim, pool.data() + e * format.bytes());
    const auto run = [&](const char *name, CandidateUse use, std::vector<std::int32_t> &candidates) {
        Values query = uniform(std::string("query") + name, static_cast<std::size_t>(rows) * heads * dim), weights = uniform(std::string("weight") + name, rows * heads);
        cpuHeads({.span = {first, rows}, .heads = heads, .dim = dim, .rope = {.ropeDim = 0}, .rounding = HeadRounding::IndexKey, .data = query.data()});
        std::vector<std::int32_t> selected(rows * topK, -9);
        ShortlistArgs a{.span = {first, rows}, .heads = heads, .dim = dim, .topK = topK, .poolRows = entries, .query = query.data(), .weights = weights.data(),
                        .weightScale = 0.25f, .pool = pool.data(), .use = use, .candidateBlocks = keep, .blockSize = size, .candidates = candidates.data(),
                        .scoreRows = 32, .selected = selected.data()};
        Values scores(a.scoreStride() * a.scoreRows, NAN);
        a.scores = scores.data();
        const auto published = candidates;
        cpuShortlist(a);
        int excluded = 0;
        for (int r = 0; r < rows; ++r)
        {
            const int visible = first + r + 1, blocks = (visible + size - 1) / size;
            const auto kept = [&](int block) { return use != CandidateUse::Restrict || std::count(&published[r * keep], &published[r * keep] + keep, block) != 0; };
            std::vector<std::pair<double, int>> all;
            std::vector<double> best(blocks, -INFINITY);
            for (int e = 0; e < visible; ++e)
            {
                double score = 0;
                for (int h = 0; h < heads; ++h)
                {
                    double dot = 0;
                    for (int c = 0; c < dim; ++c) dot += static_cast<double>(query[(r * heads + h) * dim + c]) * format.value(pool.data() + e * format.bytes(), c);
                    score += std::max(dot, 0.0) * weights[r * heads + h] * 0.25;
                }
                best[e / size] = std::max(best[e / size], score);
                if (kept(e / size)) all.emplace_back(-score, e); else ++excluded;
            }
            const auto ids = [&](std::vector<std::pair<double, int>> ranked, int count) {
                std::ranges::sort(ranked);
                std::vector<std::int32_t> out;
                for (int i = 0; i < std::min<int>(count, ranked.size()); ++i) out.push_back(ranked[i].second);
                std::ranges::sort(out);
                out.resize(count, -1);
                return out;
            };
            EXPECT_EQ(ids(all, topK), std::vector(&selected[r * topK], &selected[r * topK] + topK)) << name << " row " << r;
            if (use != CandidateUse::Publish) continue;
            best.back() = INFINITY; // The newest block is always kept.
            std::vector<std::pair<double, int>> ranked;
            for (int b = 0; b < blocks; ++b) ranked.emplace_back(-best[b], b);
            EXPECT_EQ(ids(ranked, keep), std::vector(&candidates[r * keep], &candidates[r * keep] + keep)) << name << " row " << r;
        }
        return excluded;
    };
    std::vector<std::int32_t> candidates(rows * keep, -9);
    EXPECT_EQ(run("source", CandidateUse::Publish, candidates), 0);
    EXPECT_GT(run("select", CandidateUse::Restrict, candidates), rows * 50) << "the filter must exclude most entries";
}

TEST(DeepSeekV41CPUKernels, RefusesImpossibleOperandsBeforeWriting)
{
    std::vector<std::uint8_t> pool(4 * 288, 7);
    Values values(8 * 64, 1.0f);
    PublishArgs publish{.span = {0, 8}, .ratio = 2, .dim = 64, .poolRows = 3, .rope = {.ropeDim = 16}, .values = values.data(), .pool = pool.data()};
    EXPECT_THROW(cpuPublish(publish), std::invalid_argument); // Four groups, three rows.
    EXPECT_TRUE(std::ranges::all_of(pool, [](auto b) { return b == 7; }));
    ShortlistArgs list{.span = {0, 1}, .heads = 1, .dim = 32, .topK = 9, .poolRows = 4, .query = values.data(), .weights = values.data(), .pool = pool.data(),
                       .use = CandidateUse::Publish, .candidateBlocks = 2, .blockSize = 4, .scoreRows = 1, .scores = values.data()};
    std::int32_t ids[9];
    list.candidates = list.selected = ids;
    EXPECT_THROW(cpuShortlist(list), std::invalid_argument); // Five guaranteed candidates for nine slots.
    EXPECT_THROW(cpuCompress({.span = {0, 2}, .ratio = 2, .dim = 64, .kv = values.data(), .gain = values.data(), .latent = values.data()}), std::invalid_argument);
}

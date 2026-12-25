/**
 * @file Test__DeepSeekV4CPUKernels.cpp
 * @brief Device-free regressions for the DeepSeek-V4 CPU primitive bundle.
 *
 * The central invariant of the DeepSeek-V4 state machines is that the value at
 * position p depends only on tokens [0, p]: a whole-prompt prefill, any chunk
 * split and token-by-token decode must publish identical compressed pools,
 * indexer selections and attention outputs. Each test compares the ring-based
 * kernels against an independent whole-sequence formulation of DeepSeek's
 * reference (inference/model.py) and against differently chunked execution.
 * The SwiGLU-clamp regressions prove that every CPU clamp entry point equals
 * the unchanged SwiGLU program applied to reference-clamped operands.
 */
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "kernels/deepseek4/DeepSeekV4Math.h"
#include "kernels/deepseek4/DeepSeekV4KVFormat.h"
#include "models/deepseek4/DeepSeekV4BufferLayout.h"
#include "models/deepseek4/DeepSeekV4Config.h"
#include "execution/local_execution/graph/GraphResolver.h"
#include "kernels/IMoEKernel.h"
#include "kernels/KernelFactory.h"
#include "kernels/common/CountedIndexerPass.h"
#include "kernels/common/CountedIndexerKeyRanges.h"
#include "kernels/common/CountedIndexerOwnership.h"
#include "kernels/cuda/deepseek4/CountedIndexerScoreLayout.h"
#include "kernels/common/DeviceSwiGLUNumericalContract.h"
#include "kernels/cpu/deepseek4/CPUPackedKeys.h"
#include "kernels/cpu/deepseek4/CPUResidualStreams.h"
#include "kernels/cpu/gemm/CPUProjectionQ8Publication.h"
#include "tensors/TensorClasses.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numeric>
#include <omp.h>
#include <random>
#include <vector>

using namespace llaminar2::deepseek4;

namespace
{
std::vector<float> randomVector(std::size_t n, unsigned seed, float scale = 1.0f)
{
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (auto &x : v) x = dist(rng);
    return v;
}

std::unique_ptr<IDeepSeekV4Kernels> kernels() { return createCPUDeepSeekV4Kernels(); }

/** @brief A product that is rounded before anything is added. The volatile copy keeps the compiler from fusing a reference. */
float rounded(float x, float y)
{
    volatile float product = x * y;
    return product;
}

/** @brief Call @p body with every instruction set that this machine can run. */
template <class Body>
void forEachISA(Body body)
{
    for (const auto isa : {llaminar2::ISALevel::Scalar, llaminar2::ISALevel::AVX2, llaminar2::ISALevel::AVX512})
        if (isa <= llaminar2::activeISALevel())
        {
            SCOPED_TRACE(::testing::Message() << "instruction set " << static_cast<int>(isa));
            body(isa);
        }
}

/** @brief Whole-sequence compressor (DeepSeek Compressor.forward at start_pos 0). */
std::vector<float> referenceCompress(const std::vector<float> &kv, const std::vector<float> &score,
                                     const std::vector<float> &ape, const std::vector<float> &gain,
                                     int seq, int ratio, int d, const RopePolicy &rope)
{
    const bool overlap = ratio == 4;
    const int width = overlap ? 2 * d : d;
    const int blocks = seq / ratio;
    std::vector<float> out(static_cast<std::size_t>(blocks) * d);
    for (int b = 0; b < blocks; ++b)
    {
        for (int c = 0; c < d; ++c)
        {
            std::vector<std::pair<float, float>> entries; // (score, kv)
            if (overlap)
                for (int e = 0; e < ratio; ++e)
                {
                    const int p = (b - 1) * ratio + e;
                    if (p >= 0) entries.push_back({score[p * width + c] + ape[e * width + c], kv[p * width + c]});
                }
            for (int e = 0; e < ratio; ++e)
            {
                const int p = b * ratio + e;
                const int ch = overlap ? d + c : c;
                entries.push_back({score[p * width + ch] + ape[e * width + ch], kv[p * width + ch]});
            }
            float m = -INFINITY;
            for (auto &e : entries) m = std::max(m, e.first);
            double sum = 0, acc = 0;
            for (auto &e : entries)
            {
                const double w = std::exp(e.first - m);
                sum += w;
                acc += w * e.second;
            }
            out[b * d + c] = static_cast<float>(acc / sum);
        }
        double ss = 0;
        for (int c = 0; c < d; ++c) ss += out[b * d + c] * out[b * d + c];
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / d) + 1e-6f);
        for (int c = 0; c < d; ++c) out[b * d + c] *= inv * gain[c];
        math::rotateTail(&out[b * d], d, rope, b * ratio, false);
    }
    return out;
}

/** @brief Decode @p blocks packed records of @p entryBytes into FP32 rows. */
std::vector<float> decodePool(const std::vector<std::uint8_t> &pool, CompressedStream stream, int d, int ropeDim,
                              int blocks)
{
    std::vector<float> out(static_cast<std::size_t>(blocks) * d);
    const CompressorGeometry g{4, d, blocks, stream, ropeDim};
    for (int b = 0; b < blocks; ++b)
        for (int c = 0; c < d; ++c)
        {
            const std::uint8_t *entry = &pool[static_cast<std::size_t>(b) * g.entryBytes()];
            out[static_cast<std::size_t>(b) * d + c] = stream == CompressedStream::Attention
                ? qat::decodeKVChannel({d, ropeDim}, entry, c) : qat::decodeIndexerChannel({d}, entry, c);
        }
    return out;
}

/**
 * @brief Run pool + store over [0, seq) split into chunks of @p chunk rows.
 * @details Mirrors the graph order: the pool reads the chunk scratch and the
 * carried state, then the store carries the chunk's last 2*ratio rows.
 * @return Packed pool bytes for every completed block.
 */
std::vector<std::uint8_t> chunkedCompress(const std::vector<float> &kv, const std::vector<float> &score,
                                          const std::vector<float> &ape, const std::vector<float> &gain, int seq,
                                          int ratio, int d, const RopePolicy &rope, int chunk,
                                          CompressedStream stream = CompressedStream::Attention)
{
    auto k = kernels();
    CompressorGeometry g{ratio, d, seq / ratio + 1, stream, stream == CompressedStream::Attention ? rope.ropeDim : 0};
    const int width = g.projectionWidth();
    std::vector<float> stateKV(static_cast<std::size_t>(g.stateRows()) * width, NAN);
    std::vector<float> stateScore(stateKV.size(), NAN);
    std::vector<std::uint8_t> pool(static_cast<std::size_t>(g.poolRows) * g.entryBytes(), 0xEE);
    for (int start = 0; start < seq; start += chunk)
    {
        const int rows = std::min(chunk, seq - start);
        std::vector<std::int32_t> pos(rows);
        for (int r = 0; r < rows; ++r) pos[r] = start + r;
        CompressorPoolArgs p{{rows, nullptr}, g, pos.data(), &kv[start * width], &score[start * width], ape.data(),
                             stateKV.data(), stateScore.data(), gain.data(), 1e-6f, rope, pool.data()};
        k->compressorPool(p, nullptr);
        CompressorStoreArgs s{{rows, nullptr}, g, pos.data(), &kv[start * width], &score[start * width],
                              ape.data(), stateKV.data(), stateScore.data()};
        k->compressorStore(s, nullptr);
    }
    pool.resize(static_cast<std::size_t>(seq / ratio) * g.entryBytes());
    return pool;
}

/** @brief Largest magnitude of a row (QAT error scale). */
float rowMax(const float *row, int n)
{
    float m = 0.0f;
    for (int i = 0; i < n; ++i) m = std::max(m, std::fabs(row[i]));
    return m;
}
} // namespace

TEST(DeepSeekV4CPUKernels, SinkhornIsDoublyStochastic)
{
    auto comb = randomVector(16, 1, 2.0f);
    math::sinkhorn(comb.data(), 4, 20, 1e-6f);
    for (int j = 0; j < 4; ++j)
    {
        float row = 0, col = 0;
        for (int k = 0; k < 4; ++k) { row += comb[j * 4 + k]; col += comb[k * 4 + j]; }
        EXPECT_NEAR(row, 1.0f, 1e-3f);
        EXPECT_NEAR(col, 1.0f, 1e-5f);
    }
}

TEST(DeepSeekV4CPUKernels, HyperConnectionReadWriteMatchesDefinition)
{
    const int rows = 3, hc = 4, H = 8, mix = (2 + hc) * hc;
    auto trunk = randomVector(rows * hc * H, 2);
    auto mixes = randomVector(rows * mix, 3);
    std::vector<float> scale{0.5f, 0.7f, 1.1f};
    auto base = randomVector(mix, 4, 0.3f);
    std::vector<float> out(rows * H), post(rows * hc), comb(rows * hc * hc);
    auto k = kernels();
    HCReadArgs read{{rows, nullptr}, hc, H, false, 1e-6f, 1e-6f, 20, trunk.data(), mixes.data(), scale.data(),
                    base.data(), nullptr, 1e-6f, nullptr, out.data(), post.data(), comb.data()};
    k->hcRead(read, nullptr);
    for (int r = 0; r < rows; ++r)
    {
        double ss = 0;
        for (int i = 0; i < hc * H; ++i) ss += trunk[r * hc * H + i] * trunk[r * hc * H + i];
        const float rs = 1.0f / std::sqrt(static_cast<float>(ss / (hc * H)) + 1e-6f);
        for (int d = 0; d < H; ++d)
        {
            float y = 0;
            for (int j = 0; j < hc; ++j)
                y += (math::sigmoid(mixes[r * mix + j] * rs * scale[0] + base[j]) + 1e-6f) * trunk[(r * hc + j) * H + d];
            EXPECT_NEAR(out[r * H + d], y, 1e-5f);
        }
        for (int j = 0; j < hc; ++j)
            EXPECT_NEAR(post[r * hc + j], 2 * math::sigmoid(mixes[r * mix + hc + j] * rs * scale[1] + base[hc + j]), 1e-6f);
    }
    auto block = randomVector(rows * H, 5);
    std::vector<float> written(trunk);
    HCWriteArgs write{{rows, nullptr}, hc, H, block.data(), post.data(), comb.data(), written.data(), written.data()};
    k->hcWrite(write, nullptr); // in place
    for (int r = 0; r < rows; ++r)
        for (int kk = 0; kk < hc; ++kk)
            for (int d = 0; d < H; ++d)
            {
                float y = post[r * hc + kk] * block[r * H + d];
                for (int j = 0; j < hc; ++j) y += comb[(r * hc + j) * hc + kk] * trunk[(r * hc + j) * H + d];
                EXPECT_NEAR(written[(r * hc + kk) * H + d], y, 1e-5f);
            }
}

/** @brief Every element of a stream mix and a stream write has the bits of its own scalar chain, on every instruction set. */
TEST(DeepSeekV4CPUKernels, ResidualStreamsRunTheScalarChainOfEveryElement)
{
    const auto same = [](const std::vector<float> &a, const std::vector<float> &b) {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    };
    for (const int count : {1, 2, 4, 5, cpu_streams::kMaxStreams})
        for (const int hidden : {1, 7, 8, 16, 23, 31, 4096})
        {
            SCOPED_TRACE(::testing::Message() << count << " streams of " << hidden);
            const auto cells = static_cast<std::size_t>(count) * hidden;
            auto streams = randomVector(cells, 71), block = randomVector(hidden, 72), post = randomVector(count, 73),
                 comb = randomVector(static_cast<std::size_t>(count) * count, 74), weights = randomVector(count, 75);
            // Signed zeros and denormals must survive too: an element of negative zeros only stays negative.
            for (int j = 0; j < count; ++j) streams[static_cast<std::size_t>(j) * hidden] = std::copysign(0.0f, -comb[j * count]);
            block[0] = std::copysign(0.0f, -post[0]);
            for (std::size_t i = hidden; i < cells; i += 11) streams[i] *= 1e-39f;
            std::vector<float> mixed(hidden), written(cells);
            for (int d = 0; d < hidden; ++d)
            {
                float sum = 0.0f;
                for (int j = 0; j < count; ++j) sum = sum + rounded(weights[j], streams[static_cast<std::size_t>(j) * hidden + d]);
                mixed[d] = sum;
                for (int k = 0; k < count; ++k)
                {
                    sum = rounded(post[k], block[d]);
                    for (int j = 0; j < count; ++j) sum = sum + rounded(comb[j * count + k], streams[static_cast<std::size_t>(j) * hidden + d]);
                    written[static_cast<std::size_t>(k) * hidden + d] = sum;
                }
            }
            EXPECT_TRUE(std::signbit(written[0])) << "the reference must contain a negative zero";
            forEachISA([&](llaminar2::ISALevel isa) {
                std::vector<float> out(hidden, 7.0f), apart(cells, 7.0f), inPlace(streams);
                cpu_streams::mix(isa, streams.data(), count, hidden, weights.data(), out.data());
                cpu_streams::write(isa, streams.data(), count, hidden, block.data(), post.data(), comb.data(), apart.data());
                cpu_streams::write(isa, inPlace.data(), count, hidden, block.data(), post.data(), comb.data(), inPlace.data());
                EXPECT_TRUE(same(out, mixed));
                EXPECT_TRUE(same(apart, written));
                EXPECT_TRUE(same(inPlace, written));
            });
        }
}

TEST(DeepSeekV4CPUKernels, CompressorChunkingMatchesWholeSequence)
{
    // Blocks straddle chunk boundaries for every chunk size below, including
    // sizes that are not multiples of 4 or 128; the carried 2*ratio state must
    // reproduce the whole-prompt pool byte-for-byte.
    const int d = 128;
    const RopePolicy rope = RopePolicy::make(64, 160000.0f, 65536, 16.0f, 32.0f, 1.0f);
    for (int ratio : {4, 128})
        for (auto stream : {CompressedStream::Attention, CompressedStream::Indexer})
        {
            if (ratio == 128 && stream == CompressedStream::Indexer) continue;
            const int seq = ratio == 4 ? 37 : 300;
            const int width = ratio == 4 ? 2 * d : d;
            auto kv = randomVector(seq * width, 10 + ratio);
            auto score = randomVector(seq * width, 20 + ratio);
            auto ape = randomVector(ratio * width, 30 + ratio, 0.5f);
            auto gain = randomVector(d, 40 + ratio, 0.1f);
            for (auto &g : gain) g += 1.0f;
            const auto whole = chunkedCompress(kv, score, ape, gain, seq, ratio, d, rope, seq, stream);
            const std::vector<int> chunks = ratio == 4 ? std::vector<int>{1, 3, 5, 6, 7, 9}
                                                       : std::vector<int>{1, 7, 100, 129, 200};
            for (int chunk : chunks)
                ASSERT_EQ(chunkedCompress(kv, score, ape, gain, seq, ratio, d, rope, chunk, stream), whole)
                    << "ratio " << ratio << " chunk " << chunk;
            // Against the independent whole-sequence formulation: exactly its QAT
            // rounding up to one quantization step where the FP32 pooled value
            // sits on a rounding boundary.
            auto expected = referenceCompress(kv, score, ape, gain, seq, ratio, d, rope);
            const int blocks = seq / ratio;
            for (int b = 0; b < blocks; ++b)
            {
                float *row = &expected[static_cast<std::size_t>(b) * d];
                if (stream == CompressedStream::Indexer) qat::hadamard(row, d);
                qat::apply(stream == CompressedStream::Attention ? ActivationQuant::FP8NopeBF16Rope
                                                                 : ActivationQuant::None, row, d, rope.ropeDim);
            }
            const auto got = decodePool(whole, stream, d, rope.ropeDim, blocks);
            for (int b = 0; b < blocks; ++b)
            {
                const float *want = &expected[static_cast<std::size_t>(b) * d];
                const float scale = rowMax(want, d);
                const float relative = stream == CompressedStream::Attention ? 0.0625f : 0.34f;
                const float absolute = stream == CompressedStream::Attention ? scale / 224.0f : scale / 6.0f;
                for (int c = 0; c < d; ++c)
                    ASSERT_NEAR(got[static_cast<std::size_t>(b) * d + c], want[c],
                                relative * std::fabs(want[c]) + absolute)
                        << "ratio " << ratio << " block " << b << " channel " << c;
            }
        }
}

/** @brief The record decoder returns the exact value of every FP8 code at every finite scale, and of BF16 payloads. */
TEST(DeepSeekV4CPUKernels, PackedKeyDecodeCoversEveryCodeAndScale)
{
    const PackedKVEntryFormat format{320, 64}; // 256 FP8 channels hold every code once.
    std::mt19937 bits(81);
    for (int exponent = 0; exponent < 255; ++exponent)
    {
        SCOPED_TRACE(::testing::Message() << "scale byte " << exponent);
        std::vector<std::uint8_t> entry(format.entryBytes());
        for (int code = 0; code < 256; ++code) entry[code] = static_cast<std::uint8_t>(code);
        for (int b = 0; b < format.scaleCount(); ++b) entry[format.scaleOffset() + b] = static_cast<std::uint8_t>(exponent);
        for (int c = 0; c < format.ropeDim; ++c)
        {
            const auto payload = qat::encodeBF16(std::ldexp(static_cast<float>(static_cast<int>(bits() % 512) - 256), static_cast<int>(bits() % 40) - 20));
            entry[format.ropeOffset() + 2 * c] = static_cast<std::uint8_t>(payload);
            entry[format.ropeOffset() + 2 * c + 1] = static_cast<std::uint8_t>(payload >> 8);
        }
        std::vector<float> expected(format.headDim);
        for (int c = 0; c < format.headDim; ++c) expected[c] = qat::decodeKVChannel(format, entry.data(), c);
        forEachISA([&](llaminar2::ISALevel isa) {
            std::vector<float> decoded(format.headDim, 7.0f);
            cpu_keys::decode(isa, format, entry.data(), decoded.data());
            EXPECT_EQ(std::memcmp(decoded.data(), expected.data(), decoded.size() * sizeof(float)), 0);
        });
    }
}

/** @brief Tiles of keys and groups of heads leave every head with the bits of its own one-key loop. */
TEST(DeepSeekV4CPUKernels, KeyTilesFoldEveryHeadInKeyOrder)
{
    constexpr float scale = 0.37f;
    for (const int dim : {8, 40, 64, 200, kMaxHeadDim})
        for (const int count : {1, 15, 16, 17, 47})
            for (const int heads : {1, 2, 3, 7, cpu_keys::kTaskHeads})
            {
                SCOPED_TRACE(::testing::Message() << heads << " heads, " << count << " keys of " << dim);
                const auto query = randomVector(static_cast<std::size_t>(heads) * dim, 91, 0.2f), sinks = randomVector(heads, 92, 3.0f);
                auto keys = randomVector(static_cast<std::size_t>(count) * dim, 93);
                for (std::size_t i = 0; i < keys.size(); i += 13) keys[i] *= i % 2 ? 0.0f : 1e-39f;
                std::vector<float> expected(query.size());
                for (int h = 0; h < heads; ++h)
                {
                    const float *q = query.data() + static_cast<std::size_t>(h) * dim;
                    float *out = expected.data() + static_cast<std::size_t>(h) * dim;
                    float maximum = sinks[h], denominator = 1.0f;
                    for (int k = 0; k < count; ++k)
                    {
                        const float *key = keys.data() + static_cast<std::size_t>(k) * dim;
                        float dot = 0.0f;
                        for (int c = 0; c < dim; ++c) dot = dot + rounded(q[c], key[c]);
                        const float logit = rounded(dot, scale), top = std::max(maximum, logit);
                        const float keep = expf(maximum - top), weight = expf(logit - top);
                        denominator = std::fma(denominator, keep, weight);
                        for (int c = 0; c < dim; ++c) out[c] = std::fma(out[c], keep, rounded(weight, key[c]));
                        maximum = top;
                    }
                    for (int c = 0; c < dim; ++c) out[c] = out[c] / denominator;
                }
                forEachISA([&](llaminar2::ISALevel isa) {
                    std::vector<float> output(query.size(), 7.0f);
                    // Every other key is handed over in the caller's buffer, as a packed one is.
                    cpu_keys::attend(isa, query.data(), sinks.data(), heads, dim, scale, count, [&](int i, float *buffer) -> const float * {
                        const float *key = keys.data() + static_cast<std::size_t>(i) * dim;
                        return i % 2 ? std::copy_n(key, dim, buffer) - dim : key;
                    }, output.data());
                    EXPECT_EQ(std::memcmp(output.data(), expected.data(), output.size() * sizeof(float)), 0);
                });
            }
}

/** @brief A tile of index keys gets the score of the packed one-key dot, fused over the heads in ascending order. */
TEST(DeepSeekV4CPUKernels, IndexTilesScoreLikeThePackedDot)
{
    constexpr float weightScale = 0.011f;
    for (const int dim : {32, 64, 128, 256})
        for (const int heads : {1, 2, 5, 64})
        {
            const PackedIndexerKeyFormat format{dim};
            const auto weights = randomVector(heads, 95);
            auto query = randomVector(static_cast<std::size_t>(heads) * dim, 96), values = randomVector(static_cast<std::size_t>(cpu_keys::kTileKeys) * dim, 97);
            for (int h = 0; h < heads; ++h) qat::apply(ActivationQuant::HadamardFP4, query.data() + static_cast<std::size_t>(h) * dim, dim, 0);
            std::vector<std::uint8_t> records(static_cast<std::size_t>(cpu_keys::kTileKeys) * format.entryBytes());
            const std::uint8_t *entries[cpu_keys::kTileKeys];
            std::vector<float> expected(cpu_keys::kTileKeys);
            for (int k = 0; k < cpu_keys::kTileKeys; ++k)
            {
                auto *record = records.data() + static_cast<std::size_t>(k) * format.entryBytes();
                qat::packIndexerKey(format, values.data() + static_cast<std::size_t>(k) * dim, record);
                entries[k] = record;
                for (int h = 0; h < heads; ++h)
                    expected[k] = qat::indexerAccumulate(expected[k], qat::indexerDot(format, query.data() + static_cast<std::size_t>(h) * dim, record), weights[h], weightScale);
            }
            for (const int count : {1, 7, 8, 9, cpu_keys::kTileKeys})
                forEachISA([&](llaminar2::ISALevel isa) {
                    SCOPED_TRACE(::testing::Message() << count << " keys of " << dim << ", " << heads << " heads");
                    cpu_keys::IndexTile tile;
                    std::vector<float> scores(cpu_keys::kTileKeys, 7.0f);
                    cpu_keys::gather(isa, format, entries, count, tile);
                    cpu_keys::scores(isa, query.data(), weights.data(), heads, weightScale, dim, tile, count, scores.data());
                    EXPECT_EQ(std::memcmp(scores.data(), expected.data(), count * sizeof(float)), 0);
                    EXPECT_TRUE(std::all_of(scores.begin() + count, scores.end(), [](float x) { return x == 7.0f; }));
                });
        }
}

/** @brief Selections and scores equal a full sort, however the blocks are split and whoever owns the team. */
TEST(DeepSeekV4CPUKernels, IndexSelectionDoesNotDependOnItsTasks)
{
    constexpr int heads = 3, dim = 128, ratio = 4, topK = 24, poolRows = 700;
    const PackedIndexerKeyFormat format{dim};
    // Every key occurs seven times, so ties decide most selections.
    const auto values = randomVector(100 * dim, 98);
    std::vector<std::uint8_t> pool(static_cast<std::size_t>(poolRows) * format.entryBytes());
    for (int b = 0; b < poolRows; ++b)
        qat::packIndexerKey(format, values.data() + static_cast<std::size_t>(b % 100) * dim, pool.data() + static_cast<std::size_t>(b) * format.entryBytes());
    const int before = omp_get_max_threads();
    for (const int rows : {1, 2, 5, 40})
        for (const int start : {0, topK * ratio - 2, 1000, poolRows * ratio - 1})
        {
            SCOPED_TRACE(::testing::Message() << rows << " rows from " << start);
            auto query = randomVector(static_cast<std::size_t>(rows) * heads * dim, 99);
            const auto weights = randomVector(static_cast<std::size_t>(rows) * heads, 100);
            for (int h = 0; h < rows * heads; ++h) qat::apply(ActivationQuant::HadamardFP4, query.data() + static_cast<std::size_t>(h) * dim, dim, 0);
            std::vector<std::int32_t> positions(rows), expected(static_cast<std::size_t>(rows) * topK, -1);
            std::iota(positions.begin(), positions.end(), start);
            std::vector<float> expectedScores(static_cast<std::size_t>(rows) * poolRows, 7.0f);
            for (int r = 0; r < rows; ++r)
            {
                const int visible = std::min((positions[r] + 1) / ratio, poolRows);
                float *score = expectedScores.data() + static_cast<std::size_t>(r) * poolRows;
                for (int b = 0; b < visible; ++b)
                {
                    score[b] = 0.0f;
                    for (int h = 0; h < heads; ++h)
                        score[b] = qat::indexerAccumulate(score[b], qat::indexerDot(format, query.data() + (static_cast<std::size_t>(r) * heads + h) * dim,
                            pool.data() + static_cast<std::size_t>(b) * format.entryBytes()), weights[r * heads + h], 0.05f);
                }
                std::vector<std::int32_t> order(visible);
                std::iota(order.begin(), order.end(), 0);
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[a] > score[b]; });
                order.resize(std::min(visible, topK));
                std::sort(order.begin(), order.end());
                std::copy(order.begin(), order.end(), expected.begin() + static_cast<std::ptrdiff_t>(r) * topK);
            }
            for (const int threads : {1, 3, 8})
                for (const int scoreRows : {1, 3, rows})
                    for (const bool inside : {false, true})
                    {
                        SCOPED_TRACE(::testing::Message() << threads << " threads, " << scoreRows << " rows per pass" << (inside ? ", inside a team" : ""));
                        omp_set_num_threads(threads);
                        std::vector<std::int32_t> selected(expected.size(), 77);
                        std::vector<float> scores(static_cast<std::size_t>(scoreRows) * poolRows, 7.0f);
                        const auto k = kernels();
                        IndexerTopKArgs args{};
                        args.extent = {rows, nullptr};
                        args.heads = heads; args.format = format; args.ratio = ratio; args.topK = topK;
                        args.poolRows = poolRows; args.scoreRows = scoreRows; args.weightScale = 0.05f;
                        args.positions = positions.data(); args.query = query.data(); args.weights = weights.data(); args.pool = pool.data();
                        args.scores = scores.data(); args.selected = selected.data();
                        if (inside)
                        {
#pragma omp parallel
                            k->indexerTopK(args, nullptr);
                        }
                        else k->indexerTopK(args, nullptr);
                        EXPECT_EQ(selected, expected);
                        // The scratch keeps the last pass. Nothing behind the visible blocks of its rows was ever written.
                        for (int last = (rows - 1) / scoreRows * scoreRows, r = last; r < rows; ++r)
                            EXPECT_EQ(std::memcmp(scores.data() + static_cast<std::size_t>(r - last) * poolRows,
                                          expectedScores.data() + static_cast<std::size_t>(r) * poolRows, poolRows * sizeof(float)), 0);
                    }
        }
    omp_set_num_threads(before);
}

/** @brief Work is split so that the busiest worker has the least to do. */
TEST(DeepSeekV4CPUKernels, TasksKeepEveryWorkerBusy)
{
    const auto headsPerTask = [](int rows, int workers) { return cpu_keys::unitsPerTask(rows, 64, cpu_keys::kTaskHeads, 2, workers); };
    EXPECT_EQ(headsPerTask(1, 32), 2);   // 32 tasks
    EXPECT_EQ(headsPerTask(4, 32), 8);   // 32 tasks
    EXPECT_EQ(headsPerTask(5, 32), 11);  // 30 tasks; ten heads would leave three of 35 for a second round
    EXPECT_EQ(headsPerTask(512, 32), 16);
    for (const int workers : {1, 3, 28, 64})
        for (const int rows : {1, 2, 7, 100})
        {
            EXPECT_GE(headsPerTask(rows, workers), 1);
            EXPECT_LE(headsPerTask(rows, workers), cpu_keys::kTaskHeads);
        }
}

TEST(DeepSeekV4CPUKernels, IndexerSelectsBestVisibleBlocksWithStableTies)
{
    const int heads = 2, dim = 32, poolRows = 6, topK = 3;
    const PackedIndexerKeyFormat format{dim};
    std::vector<std::uint8_t> pool(static_cast<std::size_t>(poolRows) * format.entryBytes());
    for (int b = 0; b < poolRows; ++b)
    {
        std::vector<float> key(dim, 0.0f);
        key[0] = static_cast<float>(b % 3); // ties: b, b+3 (exact in E2M1)
        qat::packIndexerKey(format, key.data(), &pool[static_cast<std::size_t>(b) * format.entryBytes()]);
    }
    std::vector<float> query(heads * dim, 0.0f);
    query[0] = 1.0f;                                  // head 0 sees channel 0
    std::vector<float> weights{1.0f, 0.5f};
    std::vector<std::int32_t> pos{23};                // (23+1)/4 = 6 visible
    std::vector<std::int32_t> selected(topK);
    std::vector<float> scores(poolRows);
    auto k = kernels();
    IndexerTopKArgs a{{1, nullptr}, heads, format, 4, topK, poolRows, 1, pos.data(), query.data(), weights.data(),
                      1.0f, pool.data(), scores.data(), selected.data()};
    k->indexerTopK(a, nullptr);
    EXPECT_EQ(selected, (std::vector<std::int32_t>{1, 2, 5}));
    pos[0] = 6; // one visible block
    k->indexerTopK(a, nullptr);
    EXPECT_EQ(selected, (std::vector<std::int32_t>{0, -1, -1}));
}

TEST(DeepSeekV4CPUKernels, IndexerScoreScratchIsBoundedAndTotal)
{
    // 1M context: 262144 CSA pool rows of FP32 scores are 1 MiB per row, so a
    // 4096-row chunk scores in passes of 64 rows (64 MiB) instead of 4 GiB.
    EXPECT_EQ(llaminar2::deepSeekV4IndexerScoreRows(4096, 1 << 20), 64);
    EXPECT_EQ(llaminar2::deepSeekV4IndexerScoreRows(4096, 32768), 2048);
    EXPECT_EQ(llaminar2::deepSeekV4IndexerScoreRows(16, 32768), 16);
    EXPECT_EQ(llaminar2::deepSeekV4IndexerScoreRows(4096, 1 << 30), 1); // never zero rows
    for (int rows : {1, 7, 64, 4096})
        for (int context : {16, 32768, 1 << 20, 1 << 24})
        {
            const int passRows = llaminar2::deepSeekV4IndexerScoreRows(rows, context);
            const std::size_t poolRows = (static_cast<std::size_t>(context) + 3) / 4;
            ASSERT_GE(passRows, 1);
            ASSERT_LE(passRows, rows);
            ASSERT_TRUE(passRows == 1 ||
                        passRows * poolRows * sizeof(float) <= llaminar2::kDeepSeekV4IndexerScoreBudgetBytes);
        }
}

TEST(DeepSeekV4CPUKernels, SparseAttentionChunkingMatchesDecode)
{
    // Window keys come from the chunk's QAT kv when in the chunk, else from the
    // packed window ring; packing is lossless for QAT values, so any chunking
    // reproduces whole-prompt attention bit-for-bit.
    const int heads = 2, dim = 128, rope_dim = 64, window = 5, seq = 13, ratio = 4;
    const PackedKVEntryFormat format{dim, rope_dim};
    const RopePolicy rope = RopePolicy::make(rope_dim, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    auto q = randomVector(seq * heads * dim, 50);
    auto kv = randomVector(seq * dim, 51);
    for (int p = 0; p < seq; ++p) qat::apply(ActivationQuant::FP8NopeBF16Rope, &kv[p * dim], dim, rope_dim);
    std::vector<std::uint8_t> pool(static_cast<std::size_t>(seq / ratio) * format.entryBytes());
    auto poolValues = randomVector((seq / ratio) * dim, 52);
    for (int b = 0; b < seq / ratio; ++b)
        qat::packKVEntry(format, &poolValues[b * dim], &pool[static_cast<std::size_t>(b) * format.entryBytes()]);
    std::vector<float> sinks{0.3f, -0.4f};
    auto k = kernels();
    auto run = [&](int chunk) {
        std::vector<std::uint8_t> ring(static_cast<std::size_t>(window) * format.entryBytes(), 0xEE);
        std::vector<float> out(q.size());
        for (int start = 0; start < seq; start += chunk)
        {
            const int rows = std::min(chunk, seq - start);
            std::vector<std::int32_t> pos(rows);
            for (int r = 0; r < rows; ++r) pos[r] = start + r;
            SparseAttentionArgs a{{rows, nullptr}, heads, format, window, ratio, 0, CompressedAccess::All,
                                  1.0f / std::sqrt(float(dim)), rope, pos.data(), &q[start * heads * dim],
                                  &kv[start * dim], ring.data(), pool.data(), nullptr, sinks.data(),
                                  &out[start * heads * dim]};
            k->sparseAttention(a, nullptr);
            RawStoreArgs s{{rows, nullptr}, format, window, pos.data(), &kv[start * dim], ring.data()};
            k->rawStore(s, nullptr);
        }
        return out;
    };
    const auto whole = run(seq);
    for (int chunk : {1, 2, 3, 6})
    {
        const auto chunked = run(chunk);
        for (std::size_t i = 0; i < whole.size(); ++i) ASSERT_EQ(whole[i], chunked[i]) << "chunk " << chunk;
    }
}

/** @test An empty selection slot holds no block, wherever it stands: blocks behind it count, in slot order. */
TEST(DeepSeekV4CPUKernels, SparseAttentionReadsBlocksBehindEmptySlots)
{
    constexpr int heads = 3, dim = 128, window = 4, blocks = 6, topK = 5, position = 4 * blocks;
    const PackedKVEntryFormat format{dim, 64};
    const RopePolicy rope = RopePolicy::make(64, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    const auto q = randomVector(heads * dim, 60), values = randomVector(blocks * dim, 61), history = randomVector(window * dim, 63);
    auto kv = randomVector(dim, 62);
    qat::apply(ActivationQuant::FP8NopeBF16Rope, kv.data(), dim, 64);
    const auto bytes = static_cast<std::size_t>(format.entryBytes());
    std::vector<std::uint8_t> pool(blocks * bytes), ring(window * bytes);
    for (int b = 0; b < blocks; ++b) qat::packKVEntry(format, &values[b * dim], &pool[b * bytes]);
    for (int p = 0; p < window; ++p) qat::packKVEntry(format, &history[p * dim], &ring[p * bytes]);
    const std::vector<float> sinks{0.3f, -0.4f, 0.1f};
    const auto k = kernels();
    const auto run = [&](const std::vector<std::int32_t> &selected, CompressedAccess access = CompressedAccess::Selected) {
        const std::int32_t at = position;
        std::vector<float> out(q.size());
        k->sparseAttention({{1, nullptr}, heads, format, window, 4, topK, access, 1.0f / std::sqrt(float(dim)), rope,
                            &at, q.data(), kv.data(), ring.data(), pool.data(), selected.data(), sinks.data(), out.data()}, nullptr);
        return out;
    };
    const auto packed = run({4, 1, 3, -1, -1});
    EXPECT_NE(packed, run({4, 1, -1, -1, -1})) << "the last block must matter";
    for (const auto &selected : std::vector<std::vector<std::int32_t>>{{4, 1, -1, 3, -1}, {-1, 4, 1, -1, 3}, {-1, -1, 4, 1, 3}})
        EXPECT_EQ(run(selected), packed);
    const std::vector<std::int32_t> none(topK, -1);
    EXPECT_EQ(run(none), run(none, CompressedAccess::None));
}

TEST(DeepSeekV4CPUKernels, ImageSpanExtentFollowsGetImageVisible)
{
    // vLLM ids: base + {START 0, PAD 1, IMAGE 2, NEWLINE 3, END 4}.
    const ImageSentinelIds ids{1000, 5};
    const std::int32_t S = 1000, P = 1001, I = 1002, N = 1003, E = 1004;
    // text, pad prefix, block 1 [3,8), block 2 directly after [8,11), text, unterminated block.
    const std::vector<std::int32_t> t{7, P, P, S, I, I, N, E, S, I, E, 9, S, I};
    const int rows = static_cast<int>(t.size());
    const auto at = [&](int r) { return imageSpanExtent(t.data(), rows, r, ids); };
    for (int r : {0, 1, 2, 11, 12, 13})
        EXPECT_EQ(at(r).left + at(r).right, 0) << "row " << r << " is outside every complete span";
    for (int r = 3; r < 8; ++r)
    {
        EXPECT_EQ(at(r).left, r - 3);
        EXPECT_EQ(at(r).right, 7 - r);
    }
    for (int r = 8; r < 11; ++r)
    {
        EXPECT_EQ(at(r).left, r - 8);
        EXPECT_EQ(at(r).right, 10 - r);
    }
    EXPECT_EQ(imageSpanExtent(t.data(), rows, 5, ImageSentinelIds{}).right, 0) << "count 0 disables vision";
    EXPECT_EQ(imageSpanExtent(nullptr, rows, 5, ids).right, 0);
}

TEST(DeepSeekV4CPUKernels, SparseAttentionImageSpansAreBidirectionalAndChunkSafe)
{
    // A block wider than the window: every span row sees the whole span (both
    // directions), rows outside keep the causal window, and any chunking that
    // keeps the span whole reproduces the whole-prompt result bit for bit.
    const int heads = 2, dim = 128, rope_dim = 64, window = 3, seq = 14, ratio = 4;
    const PackedKVEntryFormat format{dim, rope_dim};
    const RopePolicy rope = RopePolicy::make(rope_dim, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    const ImageSentinelIds ids{1000, 5};
    std::vector<std::int32_t> tokens{5, 6, 1001, 1000, 1002, 1002, 1003, 1002, 1004, 7, 8, 9, 10, 11};
    auto q = randomVector(seq * heads * dim, 60);
    const auto baseKV = randomVector(seq * dim, 61);
    std::vector<std::uint8_t> pool(static_cast<std::size_t>(seq / ratio) * format.entryBytes());
    auto poolValues = randomVector((seq / ratio) * dim, 62);
    for (int b = 0; b < seq / ratio; ++b)
        qat::packKVEntry(format, &poolValues[b * dim], &pool[static_cast<std::size_t>(b) * format.entryBytes()]);
    std::vector<float> sinks{0.1f, -0.2f};
    auto k = kernels();
    auto run = [&](const std::vector<int> &cuts, std::vector<float> kv, const std::int32_t *tok) {
        for (int p = 0; p < seq; ++p) qat::apply(ActivationQuant::FP8NopeBF16Rope, &kv[p * dim], dim, rope_dim);
        std::vector<std::uint8_t> ring(static_cast<std::size_t>(window) * format.entryBytes(), 0xEE);
        std::vector<float> out(q.size());
        for (std::size_t c = 0; c + 1 < cuts.size(); ++c)
        {
            const int start = cuts[c], rows = cuts[c + 1] - cuts[c];
            std::vector<std::int32_t> pos(rows);
            for (int r = 0; r < rows; ++r) pos[r] = start + r;
            SparseAttentionArgs a{{rows, nullptr}, heads, format, window, ratio, 0, CompressedAccess::All,
                                  1.0f / std::sqrt(float(dim)), rope, pos.data(), &q[start * heads * dim],
                                  &kv[start * dim], ring.data(), pool.data(), nullptr, sinks.data(),
                                  &out[start * heads * dim], nullptr, 1, tok ? tok + start : nullptr,
                                  tok ? ids : ImageSentinelIds{}};
            k->sparseAttention(a, nullptr);
            RawStoreArgs s{{rows, nullptr}, format, window, pos.data(), &kv[start * dim], ring.data()};
            k->rawStore(s, nullptr);
        }
        return out;
    };
    const auto row = [&](const std::vector<float> &o, int r) {
        return std::vector<float>(o.begin() + r * heads * dim, o.begin() + (r + 1) * heads * dim);
    };
    const auto whole = run({0, seq}, baseKV, tokens.data());
    const auto text = run({0, seq}, baseKV, nullptr);
    // Rows before the span and the pad prefix are unaffected by vision.
    for (int r : {0, 1, 2}) EXPECT_EQ(row(whole, r), row(text, r)) << "row " << r;
    // A span row attends to the span END (a future key): perturbing it changes row 4.
    auto bumped = baseKV;
    for (int c = 0; c < dim; ++c) bumped[8 * dim + c] += 1.0f;
    const auto future = run({0, seq}, bumped, tokens.data());
    EXPECT_NE(row(future, 4), row(whole, 4)) << "span rows see the whole block";
    EXPECT_EQ(row(future, 2), row(whole, 2)) << "rows before the block do not see it";
    // The START key (outside row 7's causal window of 3) is visible to row 7.
    auto startBumped = baseKV;
    for (int c = 0; c < dim; ++c) startBumped[3 * dim + c] += 1.0f;
    EXPECT_NE(row(run({0, seq}, startBumped, tokens.data()), 7), row(whole, 7));
    EXPECT_EQ(row(run({0, seq}, startBumped, nullptr), 7), row(text, 7)) << "text rows keep the causal window";
    // Chunkings that keep [3, 9) whole are exact.
    for (const auto &cuts : std::vector<std::vector<int>>{{0, 3, 9, seq}, {0, 1, 2, 3, 9, 12, seq}, {0, 9, 10, seq}})
    {
        const auto chunked = run(cuts, baseKV, tokens.data());
        for (std::size_t i = 0; i < whole.size(); ++i) ASSERT_EQ(whole[i], chunked[i]);
    }
}

TEST(DeepSeekV4CPUKernels, ImageHCExpandSelectsOnlyMappedSentinelRows)
{
    const int width = 4, rows = 5, copies = 4;
    const ImageSentinelIds ids{1000, 5};
    std::vector<std::int32_t> tokens{5, 1000, 1002, 1004, 1002};
    std::vector<std::int32_t> positions{10, 11, 12, 13, 14};
    std::vector<float> bank{1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3};
    // Position 14 is a sentinel with map 0 (not part of an admitted image): it keeps its embedding.
    std::vector<std::int32_t> map(16, 0);
    map[11] = 1, map[12] = 3, map[13] = 2, map[10] = 2;
    const std::vector<float> source(rows * width, -1.0f);
    const std::array expected{-1.f, 1.f, 3.f, 2.f, -1.f};
    const PromptImageEmbedding image{3, 16, ids, tokens.data(), positions.data(), bank.data(), map.data()};
    std::vector<float> result(rows * width * copies);
    for (const int active : {rows, 3, 0, 1, rows})
    {
        std::fill(result.begin(), result.end(), 99.f);
        kernels()->hcExpand({{rows, &active}, copies, width, source.data(), result.data(), image}, nullptr);
        for (int r = 0; r < rows; ++r)
            for (int d = 0; d < width * copies; ++d)
                EXPECT_EQ(result[r * width * copies + d], r < active ? expected[r] : 99.f);
    }
    EXPECT_EQ(source, std::vector<float>(rows * width, -1.f));
}

TEST(DeepSeekV4CPUKernels, GroupedProjectionQ8MatchesDequantized)
{
    const int rows = 2, groups = 2, rank = 3, width = 64;
    auto x = randomVector(rows * groups * width, 60);
    std::vector<std::uint8_t> q8(static_cast<std::size_t>(groups * rank) * (width / 32) * 34);
    std::vector<float> dequant(static_cast<std::size_t>(groups * rank) * width);
    std::mt19937 rng(61);
    for (int o = 0; o < groups * rank; ++o)
        for (int b = 0; b < width / 32; ++b)
        {
            std::uint8_t *blk = &q8[(static_cast<std::size_t>(o) * (width / 32) + b) * 34];
            const std::uint16_t half = 0x2C00; // 0.0625
            std::memcpy(blk, &half, 2);
            for (int i = 0; i < 32; ++i)
            {
                const auto v = static_cast<std::int8_t>(static_cast<int>(rng() % 255) - 127);
                blk[2 + i] = static_cast<std::uint8_t>(v);
                dequant[static_cast<std::size_t>(o) * width + b * 32 + i] = 0.0625f * v;
            }
        }
    std::vector<float> a(rows * groups * rank), b(a.size());
    auto k = kernels();
    k->groupedProjection({{rows, nullptr}, groups, rank, width, WeightFormat::Q8_0, q8.data(), x.data(), a.data()}, nullptr);
    k->groupedProjection({{rows, nullptr}, groups, rank, width, WeightFormat::FP32, dequant.data(), x.data(), b.data()}, nullptr);
    for (std::size_t i = 0; i < a.size(); ++i) EXPECT_NEAR(a[i], b[i], 1e-4f);
}

TEST(DeepSeekV4CPUKernels, RouteScoreAndHash)
{
    const int experts = 5, topK = 2;
    std::vector<float> logits{0.1f, 2.0f, -1.0f, 1.5f, 0.0f};
    std::vector<float> bias{0.0f, 0.0f, 10.0f, 0.0f, 0.0f};
    std::vector<std::int32_t> ids(topK);
    std::vector<float> w(topK);
    auto k = kernels();
    k->route({{1, nullptr}, experts, topK, 1.5f, logits.data(), bias.data(), nullptr, 0, nullptr, ids.data(), w.data()}, nullptr);
    EXPECT_EQ(ids, (std::vector<std::int32_t>{2, 1}));
    const float s2 = math::sqrtSoftplus(-1.0f), s1 = math::sqrtSoftplus(2.0f);
    EXPECT_NEAR(w[0], s2 / (s1 + s2) * 1.5f, 1e-6f);
    std::vector<std::int32_t> table{4, 0, 3, 1}, tokens{1};
    k->route({{1, nullptr}, experts, topK, 1.0f, logits.data(), nullptr, table.data(), 2, tokens.data(), ids.data(), w.data()}, nullptr);
    EXPECT_EQ(ids, (std::vector<std::int32_t>{3, 1}));
    EXPECT_NEAR(w[0] + w[1], 1.0f, 1e-6f);
}

// ---------------------------------------------------------------------------
// SwiGLU operand clamp (DeepSeek-V4 `swiglu_clamp_exp` / `swiglu_clamp_shexp`)
// ---------------------------------------------------------------------------

namespace
{
/** @brief DeepSeek inference/model.py Expert.forward: clamp(up,±L), clamp(gate,max=L). */
void referenceClamp(float &gate, float &up, float limit)
{
    up = std::min(std::max(up, -limit), limit);
    gate = std::min(gate, limit);
}

std::uint32_t bits(float value)
{
    std::uint32_t out = 0;
    std::memcpy(&out, &value, sizeof(out));
    return out;
}
} // namespace

TEST(DeepSeekV4SwiGLUClamp, ContractClampsOperandsAndKeepsUnclampedBytes)
{
    namespace contract = llaminar2::device_swiglu_contract;
    const auto gate = randomVector(4096, 71, 12.0f);
    const auto up = randomVector(4096, 72, 12.0f);
    int bound = 0;
    for (std::size_t i = 0; i < gate.size(); ++i)
    {
        // limit <= 0 is byte-identical to the ordinary contract.
        EXPECT_EQ(bits(contract::swigluValue(gate[i], up[i], 0.0f)), bits(contract::swigluValue(gate[i], up[i])));
        float g = gate[i], u = up[i];
        referenceClamp(g, u, 10.0f);
        bound += (g != gate[i]) || (u != up[i]);
        EXPECT_EQ(bits(contract::swigluValue(gate[i], up[i], 10.0f)), bits(contract::swigluValue(g, u)));
    }
    EXPECT_GT(bound, 100) << "fixture must exercise the clamp";
    // NaN propagates instead of being clamped to a finite value.
    EXPECT_TRUE(std::isnan(contract::swigluValue(std::nanf(""), 1.0f, 10.0f)));
}

TEST(DeepSeekV4SwiGLUClamp, CPUMoEKernelClampAndActivation)
{
    constexpr int n = 777; // ragged: not a vector multiple
    const auto gate = randomVector(n, 81, 12.0f);
    const auto up = randomVector(n, 82, 12.0f);
    auto kernel = llaminar::v2::kernels::KernelFactory::createMoEKernel(llaminar2::DeviceId::cpu());
    ASSERT_NE(kernel, nullptr);

    llaminar2::FP32Tensor gate_tensor({static_cast<std::size_t>(n)});
    llaminar2::FP32Tensor up_tensor({static_cast<std::size_t>(n)});
    std::memcpy(gate_tensor.mutable_data(), gate.data(), n * sizeof(float));
    std::memcpy(up_tensor.mutable_data(), up.data(), n * sizeof(float));
    ASSERT_TRUE(kernel->clampSwiGLUOperands(&gate_tensor, &up_tensor, n, 10.0f));
    for (int i = 0; i < n; ++i)
    {
        float g = gate[i], u = up[i];
        referenceClamp(g, u, 10.0f);
        EXPECT_EQ(bits(gate_tensor.data()[i]), bits(g));
        EXPECT_EQ(bits(up_tensor.data()[i]), bits(u));
    }
    // A non-positive limit never touches the operands.
    ASSERT_TRUE(kernel->clampSwiGLUOperands(&gate_tensor, &up_tensor, n, 0.0f));

    std::vector<float> activated = gate;
    kernel->setExpertSwiGLUActivationPolicy(llaminar2::ExpertSwiGLUActivationPolicy::fromOperandLimit(10.0f));
    kernel->swiGLU(activated.data(), up.data(), n);
    for (int i = 0; i < n; ++i)
        EXPECT_EQ(bits(activated[i]),
                  bits(llaminar2::device_swiglu_contract::swigluValue(gate[i], up[i], 10.0f)));
}

TEST(DeepSeekV4SwiGLUClamp, GroupedQ8PublicationEqualsPreClampedOperands)
{
    constexpr int rows = 3, k = 128, blocks = k / 32;
    const auto gate = randomVector(rows * k, 91, 12.0f);
    const auto up = randomVector(rows * k, 92, 12.0f);
    std::vector<float> gate_clamped = gate, up_clamped = up;
    for (int i = 0; i < rows * k; ++i)
        referenceClamp(gate_clamped[i], up_clamped[i], 10.0f);

    for (const auto policy : {llaminar2::CPUProjectionNumericalPolicy::BackendNative,
                              llaminar2::CPUProjectionNumericalPolicy::GPUAlignedExpert})
    {
        std::vector<llaminar2::Q8_1Block> fused(rows * blocks), expected(rows * blocks);
        llaminar2::cpu::native_quantised::swiglu_quantize_activations_to_q8_1(gate.data(), up.data(), fused.data(),
                                                       rows, k, blocks, policy, 10.0f);
        llaminar2::cpu::native_quantised::swiglu_quantize_activations_to_q8_1(gate_clamped.data(), up_clamped.data(), expected.data(),
                                                       rows, k, blocks, policy, 0.0f);
        EXPECT_EQ(std::memcmp(fused.data(), expected.data(), fused.size() * sizeof(llaminar2::Q8_1Block)), 0);
    }
}

// ============================================================================
// Official QAT rounding and packed persistent records (DeepSeekV4KVFormat.h)
// ============================================================================
namespace
{
/** @brief (block amax, probe value, expected QAT value) from kernel.py semantics. */
struct QATCase
{
    float amax, value, expected;
};

/**
 * Expected values were produced by python/reference/deepseek4.py fp8_qat /
 * fp4_qat (torch float8_e4m3fn cast, FP32 scale arithmetic): scale ties,
 * RNE mantissa ties, subnormals, the 1e-4 / 6*2^-126 amax floors, and the
 * FP32 rounding of 1/448 and 1/6 (6 * fl(1/6) rounds to exactly 1).
 */
constexpr QATCase kFP8Cases[] = {
    {0x1p+0f, 0x1.333334p-2f, 0x1.4p-2f},          // 0.3 -> 0.3125
    {0x1p+0f, -0x1.333334p-2f, -0x1.4p-2f},
    {0x1p+0f, 0x1.1p-4f, 0x1p-4f},                 // scaled 17: tie -> even mantissa 16
    {0x1p+0f, 0x1.3p-4f, 0x1.4p-4f},               // scaled 19: tie -> 20
    {0x1p+0f, 0x1.8p-17f, 0x1p-16f},               // subnormal 1.5 * 2^-9: tie -> 2 * 2^-9
    {0x1p+0f, 0x1p-18f, 0.0f},                     // subnormal 0.5 * 2^-9: tie -> 0
    {0x1p+0f, 0x1.2cp+0f, 0x1.2p+0f},              // 1.171875 -> 1.125
    {0x1p+0f, 0x1p+0f, 0x1p+0f},
    {0x1.cp+0f, 0x1p+0f, 0x1p+0f},
    {0x1.cp+0f, 0x1.f7cedap-4f, 0x1p-3f},          // mantissa carry into the next binade
    {0x1.cp+8f, 0x1.a66666p+1f, 0x1.ap+1f},        // amax 448
    {0x1.cp+8f, 0x1.cp+8f, 0x1.cp+8f},
    {0.0f, 0.0f, 0.0f},
    {0x1.a36e2ep-15f, 0x1.f75104p-16f, 0x1p-15f},  // amax below the 1e-4 floor
    {0x1.93e594p+99f, 0x1.9d971ep+89f, 0x1.ap+89f},
    {0x1.0624dep-10f, -0x1.6f0068p-11f, -0x1.6p-11f},
};

constexpr QATCase kFP4Cases[] = {
    {0x1.8p+2f, 0x1p+0f, 0x1p+0f},
    {0x1.8p+2f, 0x1.4p+2f, 0x1p+2f},               // 5 -> tie -> 4
    {0x1.8p+2f, 0x1p-1f, 0x1p-1f},                 // scale is exactly 1, not 2
    {0x1.8p+2f, 0x1.8p+2f, 0x1.8p+2f},
    {0x1.8p+1f, 0x1.4p+1f, 0x1p+1f},               // 2.5 -> 2
    {0x1.8p+1f, -0x1.4p+0f, -0x1p+0f},             // -1.25 -> -1
    {0x1.8p+1f, 0x1.8p-1f, 0x1.8p-1f},
    {0x1.8p+1f, 0x1.cp+0f, 0x1p+1f},               // 1.75 -> 2
    {0x1.0624dep-10f, 0x1.a36e2ep-12f, 0x1.8p-12f},
    {0.0f, 0.0f, 0.0f},
    {0x1.8p+3f, -0x1.cp+2f, -0x1p+3f},
};
} // namespace

TEST(DeepSeekV4QAT, FP8BlockRoundingMatchesOfficialHandValues)
{
    for (const auto &c : kFP8Cases)
    {
        std::vector<float> block(kFP8BlockSize, 0.0f);
        block[0] = c.amax;
        block[1] = c.value;
        qat::fakeQuantFP8Block(block.data(), kFP8BlockSize);
        EXPECT_EQ(block[1], c.expected) << "amax " << c.amax << " value " << c.value;
    }
}

TEST(DeepSeekV4QAT, FP4BlockRoundingMatchesOfficialHandValues)
{
    for (const auto &c : kFP4Cases)
    {
        std::vector<float> block(kFP4BlockSize, 0.0f);
        block[0] = c.amax;
        block[1] = c.value;
        qat::fakeQuantFP4Block(block.data(), kFP4BlockSize);
        EXPECT_EQ(block[1], c.expected) << "amax " << c.amax << " value " << c.value;
    }
}

TEST(DeepSeekV4QAT, CodecsAreExhaustivelyConsistent)
{
    // Every finite E4M3 code decodes to a value that re-encodes to itself, and
    // decoding is strictly monotonic over the positive codes.
    for (int code = 0; code < 256; ++code)
    {
        if ((code & 0x7F) == 0x7F) continue; // NaN encodings
        const float v = qat::decodeE4M3(static_cast<std::uint8_t>(code));
        if (code == 0x80) { EXPECT_TRUE(std::signbit(v) && v == 0.0f); continue; }
        EXPECT_EQ(qat::encodeE4M3(v), code) << code;
        if (code > 0 && code < 0x7F) EXPECT_GT(v, qat::decodeE4M3(static_cast<std::uint8_t>(code - 1)));
    }
    EXPECT_EQ(qat::decodeE4M3(0x7E), 448.0f);
    EXPECT_EQ(qat::decodeE4M3(0x01), 0x1p-9f);
    EXPECT_EQ(qat::encodeE4M3(1000.0f), 0x7E); // satfinite
    const float e2m1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    for (int code = 0; code < 16; ++code)
    {
        const float v = qat::decodeE2M1(static_cast<std::uint8_t>(code));
        EXPECT_EQ(std::fabs(v), e2m1[code & 7]);
        if (code != 8) EXPECT_EQ(qat::encodeE2M1(v), code);
    }
    EXPECT_EQ(qat::decodeBF16(qat::encodeBF16(1.00390625f)), 1.0f);     // tie -> even
    EXPECT_EQ(qat::decodeBF16(qat::encodeBF16(1.01171875f)), 1.015625f); // tie -> even (up)
}

TEST(DeepSeekV4QAT, HadamardIsSylvesterOrderedAndOrthonormal)
{
    float v[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    qat::hadamard(v, 4);
    EXPECT_EQ(v[0], 5.0f);
    EXPECT_EQ(v[1], -1.0f);
    EXPECT_EQ(v[2], -2.0f);
    EXPECT_EQ(v[3], 0.0f);
    auto x = randomVector(128, 70);
    auto y = x;
    qat::hadamard(y.data(), 128);
    qat::hadamard(y.data(), 128);
    for (int i = 0; i < 128; ++i) EXPECT_NEAR(y[i], x[i], 1e-5f);
}

TEST(DeepSeekV4QAT, PackedRecordsUseTheReleaseLayoutAndRoundTripExactly)
{
    const PackedKVEntryFormat kv{512, 64};
    const PackedIndexerKeyFormat idx{128};
    ASSERT_EQ(kv.entryBytes(), 584);
    ASSERT_EQ(kv.ropeOffset(), 448);
    ASSERT_EQ(kv.scaleOffset(), 576);
    ASSERT_EQ(kv.scaleCount(), 7);
    ASSERT_EQ(idx.entryBytes(), 68);
    ASSERT_EQ(idx.scaleOffset(), 64);
    ASSERT_EQ((PackedKVEntryFormat{256, 64}.entryBytes()), 328); // tiny model geometry

    for (unsigned seed = 0; seed < 8; ++seed)
    {
        // Mixed magnitudes per block exercise subnormal codes and scale ties.
        auto raw = randomVector(512, 80 + seed, seed % 2 ? 3.0f : 1e-3f);
        raw[seed] = 448.0f * (seed + 1);
        std::vector<std::uint8_t> entry(kv.entryBytes(), 0xEE);
        qat::packKVEntry(kv, raw.data(), entry.data());
        EXPECT_EQ(entry[583], 0); // pad
        auto qatValues = raw;
        qat::apply(ActivationQuant::FP8NopeBF16Rope, qatValues.data(), 512, 64);
        for (int c = 0; c < 512; ++c) ASSERT_EQ(qat::decodeKVChannel(kv, entry.data(), c), qatValues[c]) << c;
        // Packing a QAT vector is lossless (idempotent values).
        std::vector<std::uint8_t> again(kv.entryBytes());
        qat::packKVEntry(kv, qatValues.data(), again.data());
        for (int c = 0; c < 512; ++c) ASSERT_EQ(qat::decodeKVChannel(kv, again.data(), c), qatValues[c]) << c;

        auto key = randomVector(128, 90 + seed, seed % 2 ? 0.7f : 1e-30f);
        qat::hadamard(key.data(), 128);
        std::vector<std::uint8_t> packed(idx.entryBytes(), 0xEE);
        qat::packIndexerKey(idx, key.data(), packed.data());
        auto keyQat = key;
        for (int b = 0; b < 128; b += kFP4BlockSize) qat::fakeQuantFP4Block(&keyQat[b], kFP4BlockSize);
        for (int c = 0; c < 128; ++c) ASSERT_EQ(qat::decodeIndexerChannel(idx, packed.data(), c), keyQat[c]) << c;
        qat::packIndexerKey(idx, keyQat.data(), packed.data());
        for (int c = 0; c < 128; ++c) ASSERT_EQ(qat::decodeIndexerChannel(idx, packed.data(), c), keyQat[c]) << c;

        // The exact-block indexer dot equals the dot of decoded values.
        auto q = randomVector(128, 100 + seed);
        qat::apply(ActivationQuant::HadamardFP4, q.data(), 128, 0);
        double reference = 0.0;
        for (int c = 0; c < 128; ++c) reference += static_cast<double>(q[c]) * keyQat[c];
        EXPECT_NEAR(qat::indexerDot(idx, q.data(), packed.data()), reference, 1e-6 * (1.0 + std::fabs(reference)));
    }
}

TEST(DeepSeekV4QAT, ScaleBytesFollowTheRecordLayout)
{
    const PackedKVEntryFormat kv{512, 64};
    std::vector<float> v(512, 0.0f);
    v[0] = 1.0f;        // block 0: scale 2^-8 -> UE8M0 119
    v[64] = 448.0f;     // block 1: scale 2^0  -> 127
    v[448] = 1.5f;      // first rope channel, BF16 0x3FC0
    std::vector<std::uint8_t> entry(kv.entryBytes());
    qat::packKVEntry(kv, v.data(), entry.data());
    EXPECT_EQ(entry[576], 119);
    EXPECT_EQ(entry[577], 127);
    EXPECT_EQ(entry[0], 0x78); // 256 = 2^8: exponent 15, mantissa 0
    EXPECT_EQ(entry[64], 0x7E);
    EXPECT_EQ(entry[448], 0xC0);
    EXPECT_EQ(entry[449], 0x3F);
}

namespace
{
/**
 * @brief The CUDA indexer's integer block: int8 query integers times 2 * E2M1 keys, rescaled.
 * @return false when the query block is not an exact int8 multiple (the kernel traps).
 */
bool integerIndexerBlock(const float *q, const std::uint8_t *nibbles, float &block)
{
    int maxClass = 0;
    for (int i = 0; i < kFP4BlockSize; ++i) maxClass = std::max(maxClass, qat::indexerExponentClass(q[i]));
    const int basis = qat::indexerQueryBasis(maxClass);
    int sum = 0;
    for (int i = 0; i < kFP4BlockSize; ++i)
    {
        int integer = 0;
        if (!qat::indexerQueryInteger(q[i], basis, integer)) return false;
        EXPECT_LE(std::abs(integer), 127) << "query integer must fit int8";
        sum += integer * qat::e2m1Twice(nibbles[i]);
    }
    block = qat::indexerBlockValue(sum, basis);
    return true;
}

/** @brief qat::indexerDot's block: ascending fused multiply-adds of q and decoded E2M1 keys. */
float sequentialIndexerBlock(const float *q, const std::uint8_t *nibbles)
{
    float block = 0.0f;
    for (int i = 0; i < kFP4BlockSize; ++i) block = qat::fmaRn(q[i], qat::decodeE2M1(nibbles[i]), block);
    return block;
}

/** @brief FP4-QAT value: E2M1 code times the block scale 2^k (k >= -126, exact). */
float fp4QATValue(std::uint8_t code, int k) { return qat::mulRn(qat::decodeE2M1(code), qat::exp2i(k)); }
} // namespace

/**
 * @test The CUDA indexer's integer (IMMA) block dot is bit-identical to qat::indexerDot.
 *
 * Proof obligation of the integer formulation (see DeepSeekV4KVFormat.h): every
 * FP4-QAT query block is an exact int8 multiple, and S * 2^(basis - 151) is the
 * binary32 word the sequential fused multiply-adds produce. Checked
 * exhaustively over every (query code, key code) pair at every admissible
 * query scale exponent, for blocks of 32 equal products (largest partial sums)
 * and alternating signs (cancellation to zero), then on random blocks from
 * random and real QAT rounding, and on complete records whose key scale bytes
 * span 0..254 (including subnormal and zero scales). Values that are not FP4-QAT
 * multiples, non-finite values and blocks beyond kIndexerMaxQueryClass (where
 * sequential partial sums could overflow) must be rejected.
 */
TEST(DeepSeekV4QAT, IntegerIndexerBlockDotIsBitIdentical)
{
    for (int nibble = 0; nibble < 16; ++nibble)
        ASSERT_EQ(static_cast<float>(qat::e2m1Twice(static_cast<std::uint8_t>(nibble))),
                  2.0f * qat::decodeE2M1(static_cast<std::uint8_t>(nibble)))
            << nibble;

    float q[kFP4BlockSize];
    std::uint8_t k[kFP4BlockSize];
    const auto expectIdentical = [&](const char *what) {
        float integer = NAN;
        ASSERT_TRUE(integerIndexerBlock(q, k, integer)) << what << ": QAT block rejected";
        const float sequential = sequentialIndexerBlock(q, k);
        ASSERT_EQ(qat::bitsOf(integer), qat::bitsOf(sequential)) << what << ": q0 " << q[0] << " k0 " << int(k[0]);
    };
    // 6 * 2^116 is the largest FP4-QAT magnitude inside kIndexerMaxQueryClass.
    for (int scale = -126; scale <= 116; ++scale)
        for (int qc = 0; qc < 16; ++qc)
            for (int kc = 0; kc < 16; ++kc)
            {
                for (int i = 0; i < kFP4BlockSize; ++i)
                {
                    q[i] = fp4QATValue(static_cast<std::uint8_t>(qc), scale);
                    k[i] = static_cast<std::uint8_t>(kc);
                }
                expectIdentical("equal products");
                for (int i = 1; i < kFP4BlockSize; i += 2) k[i] = static_cast<std::uint8_t>(kc ^ 0x8);
                expectIdentical("alternating signs");
            }

    std::mt19937 rng(4242);
    std::uniform_int_distribution<int> code(0, 15), exponent(-126, 116), byte(0, 254);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (int trial = 0; trial < (1 << 18); ++trial)
    {
        // Alternate synthetic E2M1 blocks (sparse, saturated or uniform codes)
        // with the producer's own rounding of normal values at random scales.
        const int kq = exponent(rng);
        for (int i = 0; i < kFP4BlockSize; ++i)
        {
            const int mode = trial % 4;
            const int qc = mode == 0 ? (code(rng) < 12 ? 0 : code(rng)) : mode == 1 ? (0x7 | (code(rng) & 0x8)) : code(rng);
            q[i] = mode == 3 ? qat::mulRn(normal(rng), qat::exp2i(std::clamp(kq, -100, 100))) : fp4QATValue(static_cast<std::uint8_t>(qc), kq);
            k[i] = static_cast<std::uint8_t>(code(rng));
        }
        if (trial % 4 == 3) qat::fakeQuantFP4Block(q, kFP4BlockSize);
        expectIdentical("random block");
    }

    // Whole records: the integer blocks followed by the unchanged scaled
    // accumulation equal qat::indexerDot for every scale byte.
    const PackedIndexerKeyFormat format{128};
    std::vector<std::uint8_t> entry(format.entryBytes());
    std::vector<float> query(128);
    for (int trial = 0; trial < 4096; ++trial)
    {
        // One FP4 scale per 32-value query block, as fp4_act_quant produces.
        for (int blk = 0; blk < format.scaleCount(); ++blk)
        {
            const int k = exponent(rng);
            for (int i = 0; i < kFP4BlockSize; ++i)
                query[blk * kFP4BlockSize + i] = fp4QATValue(static_cast<std::uint8_t>(code(rng)), k);
        }
        for (int b = 0; b < format.scaleOffset(); ++b) entry[b] = static_cast<std::uint8_t>(code(rng) | (code(rng) << 4));
        for (int s = 0; s < format.scaleCount(); ++s)
            entry[format.scaleOffset() + s] = static_cast<std::uint8_t>(trial < 255 ? (trial + s) % 255 : byte(rng));
        float dot = 0.0f;
        for (int blk = 0; blk < format.scaleCount(); ++blk)
        {
            std::uint8_t nibbles[kFP4BlockSize];
            for (int i = 0; i < kFP4BlockSize; ++i)
            {
                const std::uint8_t pair = entry[(blk * kFP4BlockSize + i) / 2];
                nibbles[i] = static_cast<std::uint8_t>(i % 2 ? pair >> 4 : pair & 0xF);
            }
            float block = NAN;
            ASSERT_TRUE(integerIndexerBlock(&query[blk * kFP4BlockSize], nibbles, block));
            dot = qat::fmaRn(block, qat::exp2i(static_cast<int>(entry[format.scaleOffset() + blk]) - 127), dot);
        }
        ASSERT_EQ(qat::bitsOf(dot), qat::bitsOf(qat::indexerDot(format, query.data(), entry.data()))) << trial;
    }

    // Not FP4-QAT: more significant bits than an int8 multiple holds, or non-finite.
    int integer = 0;
    const int basis = qat::indexerQueryBasis(qat::indexerExponentClass(1.0f));
    // A block maximum of 1.0 maps to 64 granules of 2^-6.
    EXPECT_TRUE(qat::indexerQueryInteger(1.0f, basis, integer));
    EXPECT_EQ(integer, 64);
    EXPECT_TRUE(qat::indexerQueryInteger(-0x1p-6f, basis, integer));
    EXPECT_EQ(integer, -1);
    EXPECT_FALSE(qat::indexerQueryInteger(0x1p-7f, basis, integer));
    EXPECT_FALSE(qat::indexerQueryInteger(1.0f + 0x1p-10f, basis, integer));
    EXPECT_FALSE(qat::indexerQueryInteger(1.0f / 3.0f, basis, integer));
    // Blocks whose partial sums could overflow are rejected even when exact multiples.
    const float huge = fp4QATValue(0x7, 117);
    EXPECT_GT(qat::indexerExponentClass(huge), qat::kIndexerMaxQueryClass);
    EXPECT_FALSE(qat::indexerQueryInteger(huge, qat::indexerQueryBasis(qat::indexerExponentClass(huge)), integer));
    EXPECT_FALSE(qat::indexerQueryInteger(INFINITY, qat::indexerQueryBasis(255), integer));
    EXPECT_FALSE(qat::indexerQueryInteger(NAN, qat::indexerQueryBasis(255), integer));
}

// ============================================================================
// Admission: one inventory prices exactly what the arena allocates
// ============================================================================
TEST(DeepSeekV4BufferLayout, CountedIndexerPitchFollowsLiveChunkNotCapacity)
{
    constexpr unsigned topK = 512, ratio = 4, resident = 132;
    for (const int context : {33024, 131072, 1048576})
    {
        SCOPED_TRACE(context);
        const unsigned pool = (context + ratio - 1) / ratio;
        for (const int width : {4096, 3072, 17, 1})
        {
            SCOPED_TRACE(width);
            const auto admitted = llaminar2::deepSeekV4IndexerScoreRows(width, context);
            const auto check = [&](unsigned start, unsigned live, unsigned wantPitch)
            {
                const auto pass = CountedIndexerPass::forChunk(start, live, ratio, topK, pool, admitted);
                EXPECT_EQ(pass.pitch, wantPitch);
                if (!wantPitch)
                    EXPECT_EQ(pass.rows, live);
                else
                {
                    const std::size_t capacity = std::size_t(admitted) * pool;
                    EXPECT_LE(std::size_t(pass.rows) * pass.pitch, capacity);
                    EXPECT_EQ(pass.rows, std::min<std::size_t>(live, capacity / wantPitch));
                }
                EXPECT_EQ(pass.blocks(resident), std::min(resident, pass.rows));
            };
            check(0, 0, 0);
            check(2047, 1, 0);   // 512 keys: no score view.
            check(2051, 1, 513); // First competitive key.
            check(16384 - width, width, 4096);
            check(32768 - width, width, 8192);
            check(context - width, width, pool);
            check(2051, 1, 513); // Short replay after a deep capture reused the slab.
            check(2047, 1, 0);
        }
    }
}

TEST(DeepSeekV4BufferLayout, CountedIndexerKeyRangesCoverRaggedRowsExactlyOnce)
{
    constexpr unsigned ratio = 4, resident = 132;
    bool crossedInteriorSaturation = false;
    for (const auto context : {33024u, 262144u, 1048576u})
    // Competitive production shortlists guarantee pool > topK, hence pool >= 1.
    // Also cover the positive lower bound that the prefix helper can represent.
    for (const auto pool : {1u, 17u, context / ratio})
    for (const auto keyTile : {8u, 32u, 64u, 128u})
    for (const auto groupRows : {1u, 4u, 8u, 16u})
    for (const auto rows : {0u, 1u, 7u, 64u, 137u, 263u})
    {
        const auto finalTile = 1u + (pool - 1u) / keyTile;
        const auto firstKeyOfFinalTile = (finalTile - 1u) * keyTile + 1u;
        const auto centeredAt = [=](unsigned boundary) { return std::max(boundary, rows / 2u) - rows / 2u; };
        const auto clampedPool = centeredAt(pool * ratio);
        const auto clampedTiles = centeredAt(firstKeyOfFinalTile * ratio);
        for (const auto start : {context - rows, clampedPool, clampedPool + 1u,
                                 clampedTiles, clampedTiles + 1u, clampedTiles + 3u})
        {
            SCOPED_TRACE(::testing::Message() << context << '/' << pool << '/' << keyTile << '/'
                << groupRows << '/' << rows << '/' << start);
            const CountedIndexerKeyRanges split{start, rows, groupRows, ratio, keyTile, pool};
            if (split.groups() >= 3 && split.tiles(0) < finalTile && split.tiles(split.groups() - 2u) == finalTile)
                crossedInteriorSaturation = true;
            std::vector<std::uint64_t> prefix{0};
            for (unsigned base = 0; base < rows; base += groupRows)
            {
                const auto v = std::min(pool, (start + std::min(rows, base + groupRows)) / ratio);
                prefix.push_back(prefix.back() + (v + keyTile - 1u) / keyTile);
                ASSERT_EQ(split.prefix(static_cast<unsigned>(prefix.size() - 1u)), prefix.back());
            }
            const auto total = prefix.back();
            std::uint64_t prev = 0;
            for (unsigned cta = 0; cta < resident; ++cta)
            {
                const auto first = CountedIndexerKeyRanges::boundary(total, cta, resident);
                const auto last = CountedIndexerKeyRanges::boundary(total, cta + 1u, resident);
                ASSERT_EQ(first, prev);
                ASSERT_LE(last - first, (total + resident - 1u) / resident);
                if (first < last)
                {
                    const auto group = split.locate(first);
                    ASSERT_LT(group + 1u, prefix.size());
                    EXPECT_LE(prefix[group], first);
                    EXPECT_LT(first, prefix[group + 1u]);
                }
                prev = last;
            }
            EXPECT_EQ(prev, total);
        }
    }
    EXPECT_TRUE(crossedInteriorSaturation);
}

TEST(DeepSeekV4BufferLayout, CountedIndexerScoreLayoutResolvesEveryAdmittedGeometry)
{
    using namespace llaminar2::deepseek4::cuda::counted_indexer;
    constexpr std::array<unsigned, 6> sms{80, 86, 89, 90, 120, 121};
    constexpr std::array<ScoreGeometry, 6> shapes{{
        {64, 128, 16, 16, 2308}, // Exact release tile.
        {33, 128, 16, 16, 1192}, // Odd head count.
        {64, 64, 16, 16, 1284}, // Different K dimension.
        {64, 128, 8, 16, 2308}, // Short query tile.
        {64, 128, 16, 8, 2308}, // Narrow CTA.
        {64, 128, 16, 16, 2312}, // Foreign query pitch must not enter the fixed body.
    }};
    unsigned fixed = 0;
    for (const auto sm : sms)
        for (std::size_t shape = 0; shape < shapes.size(); ++shape)
        {
            SCOPED_TRACE(::testing::Message() << "sm=" << sm << " shape=" << shape);
            const auto actual = resolveScoreLayout(sm / 10u, sm % 10u, shapes[shape]);
            EXPECT_EQ(actual, sm == 90 && shape == 0 ? ScoreLayout::Sm90Fixed : ScoreLayout::General);
            fixed += actual == ScoreLayout::Sm90Fixed;
        }
    EXPECT_EQ(fixed, 1u);
}

TEST(DeepSeekV4BufferLayout, CountedIndexerOwnershipSnapsOnlySaturatedRowWaves)
{
    constexpr unsigned ratio = 4, ctas = 132;
    for (const unsigned rows : {0, 7, 1047, 1048, 1049, 1055, 1056, 1057, 2096, 2097, 2112, 3072})
    for (const unsigned groupRows : {8, 16})
    for (const unsigned keyTile : {64, 128})
    for (const unsigned pool : {513, 8192, 65472, 262144})
    for (const unsigned first : {2048u, pool * ratio - 1u, pool * ratio - rows / 2u})
    {
        std::vector<std::uint64_t> prefix{0};
        for (unsigned base = 0; base < rows; base += groupRows)
        {
            const auto v = std::min(pool, (first + std::min(rows, base + groupRows)) / ratio);
            prefix.push_back(prefix.back() + (v + keyTile - 1u) / keyTile);
        }
        const unsigned groups = static_cast<unsigned>(prefix.size() - 1u);
        const CountedIndexerOwnership owner{{first, rows, groupRows, ratio, keyTile, pool}, ctas};
        std::uint64_t tiles = 0;
        for (unsigned cta = 0; cta < ctas; ++cta)
        {
            auto cursor = owner.begin(cta);
            auto index = prefix.back() * cta / ctas;
            const auto end = prefix.back() * (cta + 1u) / ctas;
            unsigned nextGroup = cta;
            while (cursor.more())
            {
                const auto range = owner.take(cursor);
                ASSERT_LT(range.group, groups);
                ASSERT_LT(range.firstTile, range.pastTile);
                ASSERT_LE(range.pastTile, prefix[range.group+1u] - prefix[range.group]);
                if (groups >= ctas)
                {
                    ASSERT_EQ(range.group, nextGroup);
                    ASSERT_EQ(range.firstTile, 0u);
                    ASSERT_EQ(range.pastTile, prefix[range.group+1u] - prefix[range.group]);
                    nextGroup += ctas;
                }
                else
                {
                    ASSERT_EQ(prefix[range.group] + range.firstTile, index);
                    index = prefix[range.group] + range.pastTile;
                    ASSERT_LE(index, end);
                }
                tiles += range.pastTile - range.firstTile;
            }
            if (groups < ctas) EXPECT_EQ(index, end);
            else EXPECT_GE(nextGroup, groups);
        }
        EXPECT_EQ(tiles, prefix.back());
    }
}

TEST(DeepSeekV4BufferLayout, ExtensionBytesEqualResolvedDeclarations)
{
    using namespace llaminar2;
    DeepSeekV4MemoryGeometry g{43, 4096, 4, 64, 512, 1024, 8, 1024, 128, 64, 128, 512, 256, 6, 21, 20, 64};
    for (int rows : {1, 512, 4096})
        for (int context : {32768, 1 << 20})
        {
            GraphResolverConfig resolver;
            resolver.seq_len = rows;
            resolver.d_model = static_cast<int>(g.hidden);
            applyDeepSeekV4BufferGeometry(resolver, g, rows, context);
            GraphSchema schema;
            applyDeepSeekV4BufferLayout(schema,
                deepSeekV4PromptImageLayout(g.image_bank_rows != 0, 1, PromptEmbeddingPeerPublication::None),
                coreAttentionActivationLayout(AttentionStateOwner::ModelBanks, DeviceId::cpu()));
            std::size_t resolved = 0;
            for (const auto &spec : schema.layer_buffers)
            {
                std::size_t elements = 1;
                for (const auto &axis : spec.shape)
                    elements *= BufferAllocator::evaluateFormula(axis, resolver);
                resolved += elements * 4;
            }
            const std::size_t trunk = 2ull * rows * (g.hc - 1) * g.hidden * sizeof(float);
            EXPECT_EQ(deepSeekV4ArenaExtensionBytes(g, rows, context), resolved + trunk)
                << "rows " << rows << " context " << context;
        }
    // Context-proportional state: 21 * (584/4 + 68/4) + 20 * 584/128 bytes per token.
    const double perToken = static_cast<double>(deepSeekV4PersistentPoolBytes(g, 1 << 20)) / (1 << 20);
    EXPECT_NEAR(perToken, 21.0 * (584.0 / 4 + 68.0 / 4) + 20.0 * 584.0 / 128, 0.5);
    // At 1M the scratch bound holds (64 rows x 262144 x 4 B) instead of 4 GiB.
    GraphResolverConfig resolver;
    applyDeepSeekV4BufferGeometry(resolver, g, 4096, 1 << 20);
    EXPECT_EQ(resolver.custom_formulas.at("dsv4_idx_score_rows") * resolver.custom_formulas.at("dsv4_csa_pool_rows") * 4,
              kDeepSeekV4IndexerScoreBudgetBytes);
}

namespace llaminar2::deepseek4
{
/** @test The GPU indexer-score grid grows with the pool only up to its fixed per-row bound. */
TEST(DeepSeekV4IndexerScoreGrid, BoundedIndependentlyOfContextCapacity)
{
    EXPECT_EQ(deepSeekV4IndexerScoreGridX(0), 0);
    EXPECT_EQ(deepSeekV4IndexerScoreGridX(1), 1);
    EXPECT_EQ(deepSeekV4IndexerScoreGridX(kDeepSeekV4IndexerScoreThreads), 1);
    EXPECT_EQ(deepSeekV4IndexerScoreGridX(kDeepSeekV4IndexerScoreThreads + 1), 2);
    // 32K context: 8,192 pool blocks need 32 CTAs (unchanged geometry).
    EXPECT_EQ(deepSeekV4IndexerScoreGridX(32768 / 4), 32);
    // 1M context previously launched 1,024 CTAs per row.
    EXPECT_EQ(deepSeekV4IndexerScoreGridX(1048576 / 4), kDeepSeekV4IndexerScoreMaxBlocksPerRow);
    EXPECT_EQ(deepSeekV4IndexerScoreGridX(kDeepSeekV4IndexerScoreMaxBlocksPerRow * kDeepSeekV4IndexerScoreThreads),
              kDeepSeekV4IndexerScoreMaxBlocksPerRow);
}
} // namespace llaminar2::deepseek4

/**
 * @file Test__DeepSeekV4PrefixArchive.cpp
 * @brief Restoring an archived DeepSeek-V4 prefix reproduces uninterrupted inference byte for byte.
 *
 * DeepSeekV4AuxiliaryState archives only the live extents of the model-owned
 * attention banks: pool rows completed per logical block, and the window ring
 * plus carried compressor rows at the archive frontier. These tests drive the
 * CPU DeepSeek-V4 primitives through one layer of each compression ratio:
 *
 *  - path A runs the whole prompt;
 *  - path B runs a prefix, exports its blocks and endpoint, scrambles every
 *    bank word, imports the archive, then runs the remaining positions.
 *
 * Every later attention output, indexer selection and completed pool row must
 * equal path A bit for bit. Equality proves the archived extents suffice:
 * any row a later position reads but the archive omitted would hold the
 * scrambled pattern. Frontiers cover position 1, ring wrap, block-aligned and
 * unaligned ends, and both carried-state cases (ratio 4 overlap, ratio 128).
 * The geometry tests pin the extents and the admission maxima.
 */
#include "models/deepseek4/DeepSeekV4AuxiliaryState.h"
#include "models/deepseek4/DeepSeekV4BufferLayout.h"
#include "models/deepseek4/DeepSeekV4Config.h"
#include "DeepSeekV4MetadataFixture.h"
#include "kernels/deepseek4/DeepSeekV4ArchiveGeometry.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "kernels/deepseek4/DeepSeekV4KVFormat.h"
#include "kernels/cpu/CPURingKVCache.h"
#include "tensors/Tensors.h"
#include "utils/MPIContext.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <random>
#include <vector>
#include "models/deepseek4/DeepSeekV4BufferId.h"

namespace llaminar2
{
namespace
{
using namespace deepseek4;

constexpr int kWindow = 8, kHeads = 2, kDim = 512, kRope = 64, kIdxHeads = 2, kIdxDim = 128, kTopK = 4;
constexpr int kTokens = 300, kContext = 320, kBlock = 64, kChunk = 37;
const std::vector<int> kRatios{0, 4, 128};

std::vector<float> randomVector(std::size_t n, unsigned seed, float scale = 1.0f)
{
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (auto &x : v) x = dist(rng);
    return v;
}

int poolRows(int ratio) { return ratio ? (kContext + ratio - 1) / ratio : 0; }
int compWidth(int ratio) { return ratio == 4 ? 2 * kDim : ratio ? kDim : 0; }

/** @brief Per-position inputs shared by both paths. */
struct Inputs
{
    PackedKVEntryFormat kv{kDim, kRope};
    PackedIndexerKeyFormat idx{kIdxDim};
    RopePolicy rope = RopePolicy::make(kRope, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    std::vector<float> q, rawKV, idxQ, idxW, sinks;
    std::vector<std::vector<float>> compKV, compScore, compApe, compGain;
    std::vector<float> idxKV, idxScore, idxApe, idxGain;
    Inputs()
    {
        q = randomVector(static_cast<std::size_t>(kTokens) * kHeads * kDim, 1);
        rawKV = randomVector(static_cast<std::size_t>(kTokens) * kDim, 2);
        for (int p = 0; p < kTokens; ++p) qat::apply(ActivationQuant::FP8NopeBF16Rope, &rawKV[p * kDim], kDim, kRope);
        idxQ = randomVector(static_cast<std::size_t>(kTokens) * kIdxHeads * kIdxDim, 3);
        for (int t = 0; t < kTokens * kIdxHeads; ++t) qat::apply(ActivationQuant::HadamardFP4, &idxQ[t * kIdxDim], kIdxDim, 0);
        idxW = randomVector(static_cast<std::size_t>(kTokens) * kIdxHeads, 4);
        sinks = {0.25f, -0.5f};
        for (int ratio : kRatios)
        {
            const std::size_t width = compWidth(ratio);
            compKV.push_back(randomVector(kTokens * width, 10 + ratio));
            compScore.push_back(randomVector(kTokens * width, 20 + ratio));
            compApe.push_back(randomVector(std::max(ratio, 1) * width, 30 + ratio, 0.5f));
            auto gain = randomVector(kDim, 40 + ratio, 0.1f);
            for (auto &g : gain) g += 1.0f;
            compGain.push_back(gain);
        }
        idxKV = randomVector(kTokens * 2 * kIdxDim, 50);
        idxScore = randomVector(kTokens * 2 * kIdxDim, 51);
        idxApe = randomVector(4 * 2 * kIdxDim, 52, 0.5f);
        idxGain = randomVector(kIdxDim, 53, 0.1f);
        for (auto &g : idxGain) g += 1.0f;
    }
};

/** @brief One sequence's banks for every layer, as 4-byte arena roots. */
struct Banks
{
    std::vector<std::unique_ptr<FP32Tensor>> ring, compKV, compScore, compPool, idxKV, idxScore, idxPool;
    Banks(const Inputs &in)
    {
        const auto tensor = [](std::size_t bytes) {
            return std::make_unique<FP32Tensor>(std::vector<size_t>{std::max<std::size_t>(1, (bytes + 3) / 4)});
        };
        for (int ratio : kRatios)
        {
            ring.push_back(tensor(static_cast<std::size_t>(kWindow) * in.kv.entryBytes()));
            const std::size_t state = static_cast<std::size_t>(2 * std::max(ratio, 1)) * compWidth(ratio) * 4;
            compKV.push_back(tensor(state));
            compScore.push_back(tensor(state));
            compPool.push_back(tensor(static_cast<std::size_t>(poolRows(ratio)) * in.kv.entryBytes()));
            idxKV.push_back(tensor(8 * 2 * kIdxDim * 4));
            idxScore.push_back(tensor(8 * 2 * kIdxDim * 4));
            idxPool.push_back(tensor(static_cast<std::size_t>(poolRows(4)) * in.idx.entryBytes()));
        }
        fill(0);
    }
    void fill(std::uint8_t byte)
    {
        for (auto *group : {&ring, &compKV, &compScore, &compPool, &idxKV, &idxScore, &idxPool})
            for (auto &t : *group) std::memset(t->raw_mutable_data(), byte, t->size_bytes());
    }
    static std::uint8_t *bytes(const std::unique_ptr<FP32Tensor> &t) { return static_cast<std::uint8_t *>(t->raw_mutable_data()); }
    static float *floats(const std::unique_ptr<FP32Tensor> &t) { return static_cast<float *>(t->raw_mutable_data()); }
};

/** @brief Outputs indexed by absolute position. */
struct Outputs
{
    std::vector<std::vector<float>> attention; ///< [layer][position * heads * dim]
    std::vector<std::int32_t> selected;        ///< [position * topK] of the ratio-4 layer
    Outputs()
        : attention(kRatios.size(), std::vector<float>(static_cast<std::size_t>(kTokens) * kHeads * kDim, NAN)),
          selected(static_cast<std::size_t>(kTokens) * kTopK, -9)
    {
    }
};

/** @brief Run positions [from, to) through every layer in chunks, in the production stage order. */
void run(const IDeepSeekV4Kernels &k, const Inputs &in, Banks &b, int from, int to, Outputs &out)
{
    for (int start = from; start < to; start += kChunk)
    {
        const int rows = std::min(kChunk, to - start);
        std::vector<std::int32_t> pos(rows);
        for (int r = 0; r < rows; ++r) pos[r] = start + r;
        for (std::size_t l = 0; l < kRatios.size(); ++l)
        {
            const int ratio = kRatios[l];
            const RowExtent extent{rows, nullptr};
            if (ratio != 0)
            {
                const CompressorGeometry g{ratio, kDim, poolRows(ratio), CompressedStream::Attention, kRope};
                const std::size_t at = static_cast<std::size_t>(start) * g.projectionWidth();
                k.compressorPool({extent, g, pos.data(), &in.compKV[l][at], &in.compScore[l][at], in.compApe[l].data(),
                                  Banks::floats(b.compKV[l]), Banks::floats(b.compScore[l]), in.compGain[l].data(),
                                  1e-6f, in.rope, Banks::bytes(b.compPool[l])}, nullptr);
                k.compressorStore({extent, g, pos.data(), &in.compKV[l][at], &in.compScore[l][at], in.compApe[l].data(),
                                   Banks::floats(b.compKV[l]), Banks::floats(b.compScore[l])}, nullptr);
            }
            if (ratio == 4)
            {
                const CompressorGeometry g{4, kIdxDim, poolRows(4), CompressedStream::Indexer, 0};
                const std::size_t at = static_cast<std::size_t>(start) * g.projectionWidth();
                k.compressorPool({extent, g, pos.data(), &in.idxKV[at], &in.idxScore[at], in.idxApe.data(),
                                  Banks::floats(b.idxKV[l]), Banks::floats(b.idxScore[l]), in.idxGain.data(), 1e-6f,
                                  in.rope, Banks::bytes(b.idxPool[l])}, nullptr);
                k.compressorStore({extent, g, pos.data(), &in.idxKV[at], &in.idxScore[at], in.idxApe.data(),
                                   Banks::floats(b.idxKV[l]), Banks::floats(b.idxScore[l])}, nullptr);
                std::vector<float> scores(static_cast<std::size_t>(rows) * poolRows(4));
                k.indexerTopK({extent, kIdxHeads, in.idx, 4, kTopK, poolRows(4), rows, pos.data(),
                               &in.idxQ[static_cast<std::size_t>(start) * kIdxHeads * kIdxDim],
                               &in.idxW[static_cast<std::size_t>(start) * kIdxHeads],
                               1.0f / std::sqrt(static_cast<float>(kIdxDim * kIdxHeads)), Banks::bytes(b.idxPool[l]),
                               scores.data(), &out.selected[static_cast<std::size_t>(start) * kTopK]}, nullptr);
            }
            const auto access = ratio == 0 ? CompressedAccess::None
                              : ratio == 4 ? CompressedAccess::Selected : CompressedAccess::All;
            k.sparseAttention({extent, kHeads, in.kv, kWindow, ratio, ratio == 4 ? kTopK : 0, access,
                               1.0f / std::sqrt(static_cast<float>(kDim)), in.rope, pos.data(),
                               &in.q[static_cast<std::size_t>(start) * kHeads * kDim],
                               &in.rawKV[static_cast<std::size_t>(start) * kDim], Banks::bytes(b.ring[l]),
                               ratio ? Banks::bytes(b.compPool[l]) : nullptr,
                               ratio == 4 ? &out.selected[static_cast<std::size_t>(start) * kTopK] : nullptr,
                               in.sinks.data(), &out.attention[l][static_cast<std::size_t>(start) * kHeads * kDim]},
                              nullptr);
            k.rawStore({extent, in.kv, kWindow, pos.data(), &in.rawKV[static_cast<std::size_t>(start) * kDim],
                        Banks::bytes(b.ring[l])}, nullptr);
        }
    }
}

DeepSeekV4ArchiveGeometry geometry(const Inputs &in)
{
    DeepSeekV4ArchiveGeometry g;
    g.window = kWindow;
    g.contextTokens = kContext;
    g.kvEntryBytes = static_cast<std::size_t>(in.kv.entryBytes());
    g.indexerEntryBytes = static_cast<std::size_t>(in.idx.entryBytes());
    for (int ratio : kRatios) g.layers.push_back({ratio, compWidth(ratio), ratio == 4 ? 2 * kIdxDim : 0});
    return g;
}

std::unique_ptr<DeepSeekV4AuxiliaryState> owner(IKVCache &cache, const Inputs &in, Banks &b)
{
    using Owner = DeepSeekV4AuxiliaryState;
    Owner::Params params{.cache = cache, .device = DeviceId::cpu(), .geometry = geometry(in), .layers = {}};
    for (std::size_t l = 0; l < kRatios.size(); ++l)
    {
        Owner::Layer layer;
        layer.layer = static_cast<int>(l);
        layer.ring = {b.ring[l].get(), deepseek4::DSV4_RAW_RING, 0};
        if (kRatios[l])
        {
            layer.compKV = {b.compKV[l].get(), deepseek4::DSV4_COMP_RING_KV, 0};
            layer.compScore = {b.compScore[l].get(), deepseek4::DSV4_COMP_RING_SCORE, 0};
            layer.compPool = {b.compPool[l].get(), deepseek4::DSV4_COMP_POOL, 0};
        }
        if (kRatios[l] == 4)
        {
            layer.idxKV = {b.idxKV[l].get(), deepseek4::DSV4_IDX_RING_KV, 0};
            layer.idxScore = {b.idxScore[l].get(), deepseek4::DSV4_IDX_RING_SCORE, 0};
            layer.idxPool = {b.idxPool[l].get(), deepseek4::DSV4_IDX_POOL, 0};
        }
        params.layers.push_back(layer);
    }
    return std::make_unique<Owner>(std::move(params));
}

std::unique_ptr<ICPUKVCache> frontierCache()
{
    static MPIContext mpi{0, 1, MPI_COMM_WORLD};
    return createCPURingKVCache(ActivationPrecision::FP32, mpi, 1, 1, kContext, 1, 128, DeviceId::cpu());
}
} // namespace

/** @test Archive extents follow the immutable frontier and block coordinates. */
TEST(DeepSeekV4PrefixArchive, GeometryNamesExactlyTheLiveRows)
{
    const Inputs in;
    const auto g = geometry(in);
    EXPECT_EQ(DeepSeekV4ArchiveGeometry::poolRows(4, 64, 64).begin, 16);
    EXPECT_EQ(DeepSeekV4ArchiveGeometry::poolRows(4, 64, 64).end, 32);
    EXPECT_EQ(DeepSeekV4ArchiveGeometry::poolRows(128, 64, 64).count(), 1); // block 0 completes at 127
    EXPECT_EQ(DeepSeekV4ArchiveGeometry::poolRows(128, 0, 64).count(), 0);
    EXPECT_EQ(DeepSeekV4ArchiveGeometry::poolRows(4, 128, 22).count(), 5);  // positions 128..149: rows 32..36
    EXPECT_EQ(g.ringPositions(150).begin, 150 - (kWindow - 1));
    EXPECT_EQ(g.ringPositions(3).count(), 3);
    EXPECT_EQ(DeepSeekV4ArchiveGeometry::carriedPositions(4, 150).begin, 144); // previous block 144..147 + 148, 149
    EXPECT_EQ(DeepSeekV4ArchiveGeometry::carriedPositions(4, 148).begin, 144);
    EXPECT_EQ(DeepSeekV4ArchiveGeometry::carriedPositions(4, 2).begin, 0);
    EXPECT_EQ(DeepSeekV4ArchiveGeometry::carriedPositions(128, 150).begin, 128);
    EXPECT_EQ(DeepSeekV4ArchiveGeometry::carriedPositions(128, 128).count(), 0);
    // Block payload: ratio 0 none, ratio 4 sixteen KV + key rows, ratio 128 at most one row.
    EXPECT_EQ(g.blockBytes(0, 64, 64), 0u);
    EXPECT_EQ(g.blockBytes(1, 64, 64), 16 * (g.kvEntryBytes + g.indexerEntryBytes));
    EXPECT_EQ(g.blockBytes(2, 64, 64), g.kvEntryBytes);
    EXPECT_EQ(g.maximumBlockBytes(kBlock), 16 * (g.kvEntryBytes + g.indexerEntryBytes) + g.kvEntryBytes);
    std::size_t maximum = 0;
    for (int frontier = 0; frontier <= kContext; ++frontier) maximum = std::max(maximum, g.endpointBytes(frontier));
    EXPECT_EQ(g.maximumEndpointBytes(), maximum);
    EXPECT_THROW((void)g.blockBytes(1, kContext, 1), std::invalid_argument);
}

/** @test A restored prefix continues exactly like uninterrupted inference, at every frontier class. */
TEST(DeepSeekV4PrefixArchive, RestoredBanksReproduceUninterruptedInference)
{
    const Inputs in;
    const auto kernels = createCPUDeepSeekV4Kernels();
    Banks reference(in);
    Outputs expected;
    run(*kernels, in, reference, 0, kTokens, expected);

    for (int frontier : {1, 7, 9, 64, 129, 150, 203, 256, 299})
    {
        SCOPED_TRACE(frontier);
        Banks banks(in);
        Outputs actual;
        run(*kernels, in, banks, 0, frontier, actual);

        auto cache = frontierCache();
        auto state = owner(*cache, in, banks);
        // Archive exactly as the prefix cache does: packed blocks per layer,
        // then the endpoint of the terminal block.
        std::vector<std::vector<std::uint8_t>> blocks;
        for (int first = 0; first < frontier; first += kBlock)
        {
            const int count = std::min(kBlock, frontier - first);
            std::vector<std::uint8_t> packed;
            for (int layer = 0; layer < static_cast<int>(kRatios.size()); ++layer)
            {
                const CacheAuxiliaryBlockRange range{layer, 0, first, count};
                std::vector<std::uint8_t> bytes(state->blockArchiveBytes(range));
                state->exportBlock(range, {bytes.data(), bytes.size(), CacheAuxiliaryMemoryDomain::Host}, nullptr);
                packed.insert(packed.end(), bytes.begin(), bytes.end());
            }
            blocks.push_back(std::move(packed));
        }
        std::vector<std::uint8_t> endpoint(state->endpointArchiveBytes(0, frontier));
        state->exportEndpoint(0, frontier, {endpoint.data(), endpoint.size(), CacheAuxiliaryMemoryDomain::Host}, nullptr);

        // Every bank word the archive does not restore must be unreachable.
        banks.fill(0xA5);
        for (std::size_t block = 0; block < blocks.size(); ++block)
        {
            const int first = static_cast<int>(block) * kBlock, count = std::min(kBlock, frontier - first);
            std::size_t offset = 0;
            for (int layer = 0; layer < static_cast<int>(kRatios.size()); ++layer)
            {
                const CacheAuxiliaryBlockRange range{layer, 0, first, count};
                const auto bytes = state->blockArchiveBytes(range);
                state->importBlock(range, {blocks[block].data() + offset, bytes, CacheAuxiliaryMemoryDomain::Host}, nullptr);
                offset += bytes;
            }
            ASSERT_EQ(offset, blocks[block].size());
        }
        state->importEndpoint(0, frontier, {endpoint.data(), endpoint.size(), CacheAuxiliaryMemoryDomain::Host}, nullptr);

        run(*kernels, in, banks, frontier, kTokens, actual);
        for (std::size_t layer = 0; layer < kRatios.size(); ++layer)
        {
            const std::size_t begin = static_cast<std::size_t>(frontier) * kHeads * kDim;
            ASSERT_EQ(0, std::memcmp(actual.attention[layer].data() + begin, expected.attention[layer].data() + begin,
                                     (expected.attention[layer].size() - begin) * sizeof(float)))
                << "attention layer " << layer;
            if (const int ratio = kRatios[layer])
            {
                const std::size_t rows = static_cast<std::size_t>(kTokens / ratio);
                ASSERT_EQ(0, std::memcmp(Banks::bytes(banks.compPool[layer]), Banks::bytes(reference.compPool[layer]),
                                         rows * in.kv.entryBytes())) << "compressed pool layer " << layer;
                if (ratio == 4)
                    ASSERT_EQ(0, std::memcmp(Banks::bytes(banks.idxPool[layer]), Banks::bytes(reference.idxPool[layer]),
                                             rows * in.idx.entryBytes())) << "indexer pool";
            }
        }
        const std::size_t begin = static_cast<std::size_t>(frontier) * kTopK;
        ASSERT_TRUE(std::equal(actual.selected.begin() + begin, actual.selected.end(), expected.selected.begin() + begin));
    }
}

/** @test Truncated archives, foreign request slots and rollback calls fail closed. */
TEST(DeepSeekV4PrefixArchive, InvalidArchiveUseFailsClosed)
{
    const Inputs in;
    Banks banks(in);
    auto cache = frontierCache();
    auto state = owner(*cache, in, banks);
    std::vector<std::uint8_t> small(state->endpointArchiveBytes(0, 150) - 1);
    EXPECT_THROW(state->exportEndpoint(0, 150, {small.data(), small.size(), CacheAuxiliaryMemoryDomain::Host}, nullptr),
                 std::invalid_argument);
    EXPECT_THROW((void)state->endpointArchiveBytes(1, 150), std::invalid_argument);
    EXPECT_THROW(state->exportEndpoint(0, 150, {small.data(), small.size() + 1, CacheAuxiliaryMemoryDomain::Device}, nullptr),
                 std::invalid_argument);
    EXPECT_EQ(state->checkpointCapacity(0), 0u);
    EXPECT_THROW(state->captureCheckpoint(0, {nullptr, 0, CacheAuxiliaryMemoryDomain::Host}, nullptr), std::logic_error);
    EXPECT_EQ(state->blockArchiveBytes({7, 0, 0, 64}), 0u) << "a layer the owner does not hold archives nothing";
}
} // namespace llaminar2

#include "execution/runner/OrchestrationRunner.h"

namespace llaminar2
{
/** @test Image positions key on their row content; equal images share keys, different images never do. */
TEST(DeepSeekV4PrefixArchive, MultimodalPrefixKeysBindImageRowContent)
{
    const std::vector<int32_t> tokens{1, 500, 500, 500, 2, 3};
    const auto rows = [](float value) {
        PromptEmbeddingRows r;
        r.width = 4;
        r.rows = {0.5f, 0.5f, 0.5f, 0.5f, value, 1.0f, 2.0f, 3.0f};
        r.position_rows = {0, 1, 2, 2, 0, 0};
        return r;
    };
    const auto a = promptEmbeddingPrefixKeyTokens(tokens, rows(7.0f));
    const auto again = promptEmbeddingPrefixKeyTokens(tokens, rows(7.0f));
    const auto other = promptEmbeddingPrefixKeyTokens(tokens, rows(7.5f));
    ASSERT_EQ(a.size(), tokens.size());
    EXPECT_EQ(a, again);
    // Text positions keep their ids; replaced positions become negative content keys.
    for (std::size_t p : {0u, 4u, 5u}) EXPECT_EQ(a[p], tokens[p]);
    for (std::size_t p : {1u, 2u, 3u}) EXPECT_LT(a[p], 0);
    EXPECT_EQ(a[2], a[3]) << "the same row at two positions keys identically";
    EXPECT_NE(a[1], a[2]) << "different rows key differently";
    // Only the positions that use the changed row differ.
    EXPECT_EQ(a[1], other[1]);
    EXPECT_NE(a[2], other[2]);
    EXPECT_NE(a[3], other[3]);
}

/** @test PP stage slicing yields exact sub-range bank extents, layer offsets, and archive geometry. */
TEST(DeepSeekV4PrefixArchive, PipelineStageSlicingMatchesSubRangeOffsetsAndArchiveGeometry)
{
    const auto dir = test::deepSeekV4MetadataFixture();
    const DeepSeekV4Config model(dir);
    ASSERT_GE(model.layers(), 3);
    const auto full = DeepSeekV4MemoryGeometry::fromConfig(model);
    ASSERT_EQ(full.compress_ratios.size(), full.layers);

    // Slice middle+tail stage [1, layers - 1].
    const int first = 1;
    const int last = model.layers() - 1;
    const int count = last - first + 1;
    const auto stage = full.slice(first, last);
    EXPECT_EQ(stage.layers, static_cast<uint32_t>(count));
    EXPECT_EQ(stage.image_bank_rows, 0u);
    EXPECT_EQ(stage.compress_ratios.size(), static_cast<std::size_t>(count));

    uint32_t expected_csa = 0, expected_hca = 0;
    for (int il = first; il <= last; ++il)
    {
        const uint32_t r = static_cast<uint32_t>(model.layer(il).ratio);
        EXPECT_EQ(stage.compress_ratios[static_cast<std::size_t>(il - first)], r);
        expected_csa += (r == 4u);
        expected_hca += (r == 128u);
    }
    EXPECT_EQ(stage.csa_layers, expected_csa);
    EXPECT_EQ(stage.hca_layers, expected_hca);

    const auto layout = deepSeekV4StateLayout(model, 1, 512, deepseek4::IndexerStorage::MXFP4, first);
    EXPECT_EQ(layout.firstLayer, first);
    EXPECT_EQ(layout.rawRingWordOffset(first), 0u);
    EXPECT_GT(layout.rawRingWordOffset(last), 0u);
    EXPECT_THROW((void)layout.rawRingWordOffset(first - 1), std::out_of_range);
    EXPECT_THROW((void)layout.compStateElementOffset(model, first - 1), std::out_of_range);
    EXPECT_THROW((void)layout.compPoolWordOffset(model, first - 1), std::out_of_range);
    EXPECT_THROW((void)layout.indexerStateElementOffset(model, first - 1), std::out_of_range);
    EXPECT_THROW((void)layout.indexerPoolWordOffset(model, first - 1), std::out_of_range);

    const auto from_config = deepSeekV4ArchiveGeometry(model, 512, deepseek4::IndexerStorage::MXFP4, first, count);
    const auto from_plan = deepSeekV4ArchiveGeometry(stage, 512);
    EXPECT_EQ(from_config.layers.size(), static_cast<std::size_t>(count));
    EXPECT_EQ(from_config.maximumBlockBytes(16), from_plan.maximumBlockBytes(16));
    EXPECT_EQ(from_config.maximumEndpointBytes(), from_plan.maximumEndpointBytes());
}
} // namespace llaminar2


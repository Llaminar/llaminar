/**
 * @file Test__DeepSeekV4CPUVerifierTargetArithmetic.cpp
 * @brief Compare grouped speculative target-bank readers and writers to literal CPU serial decode.
 *
 * Test-only serial writes publish each original packed key before the next row.
 * Production never runs these serial calls, and the grouped operation does not
 * write either bank. Deliberately distinguish the packed and current-key
 * representations so accidental reuse of the ordinary chunk reader is visible.
 */
#include "backends/BackendManager.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4CPUVerifierBankStage.h"
#include "execution/local_execution/graph/DeviceGraphExecutor.h"
#include "kernels/deepseek4/DeepSeekV4VerifierCompressor.h"
#include "memory/BufferArena.h"
#include "memory/CPUTensorStorageDeclaration.h"
#include "memory/GraphArenaStorageLayout.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "tensors/TensorFactory.h"
#include "tensors/Tensors.h"
#include "utils/MPIContext.h"
#include "kernels/deepseek4/DeepSeekV4VerifierIndexer.h"
#include "kernels/deepseek4/DeepSeekV4VerifierSparseAttention.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace llaminar2::test
{
namespace
{
using namespace deepseek4;
constexpr int kContext = 271;
constexpr int kWindow = 7;
constexpr int kHeads = 5; // Exercise uneven local task counts and native row/head ordering.
constexpr int kDim = 96;
constexpr PackedKVEntryFormat kFormat{kDim, 32};
constexpr std::array<float, kHeads> kSinks{-0.81f, 0.25f, 1.125f, -0.75f, 0.625f};
constexpr float kScale = 0.10206207f;

/** @brief Seed compact test Q/K values in original logical coordinates, not physical bank order. */
void fill(std::span<float> output, unsigned seed)
{
    for (auto &v : output)
    {
        seed = seed * 1664525u + 1013904223u;
        v = float(static_cast<int>((seed >> 17u) & 1023u) - 512) / 419.0f;
    }
}

/** @brief Publish one key through the ordinary store into its literal serial destination. */
void store(const IDeepSeekV4Kernels &kernels, int position, int slots, const float *key, std::uint8_t *base)
{
    const std::int32_t absolute = position;
    kernels.rawStore({.extent = {.rows = 1}, .format = kFormat, .window = slots,
        .positions = &absolute, .kv = key, .ring = base}, nullptr);
}

/** @brief Execute the independent chronological one-row oracle and verify the exact grouped view. */
void check(int frontier, int rows, int ratio)
{
    SCOPED_TRACE(::testing::Message{} << "frontier=" << frontier << " rows=" << rows << " ratio=" << ratio);
    const std::size_t entry = kFormat.entryBytes();
    const int base = ratio == 0 ? 0 : frontier / ratio;
    const int total = ratio == 0 ? 0 : (frontier + rows) / ratio;
    const int topK = ratio == 4 ? 3 : 0;
    const auto rope = RopePolicy::make(kFormat.ropeDim, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    const auto kernels = createCPUDeepSeekV4Kernels();
    std::vector<std::uint8_t> originalRaw(kWindow * entry, 0xa5), pendingGuarded(rows * entry + 2, 0xb6);
    const auto pendingRaw = std::span(pendingGuarded).subspan(1, rows * entry);
    const auto frame = DeepSeekV4VerifierFrame::fromFrontier(frontier, rows, kContext, kWindow);
    std::vector<std::uint8_t> originalPool(base * entry, 0xc7), pendingPool((total - base) * entry, 0xd8);
    std::vector<float> q(rows * kHeads * kDim), k(rows * kDim);
    std::array<float, kDim> scratch{};
    fill(q, 93871u + frontier); fill(k, 19477u + frontier);
    for (int p = 0; p < frontier; ++p)
    {
        fill(scratch, 731u + p);
        store(*kernels, p, kWindow, scratch.data(), originalRaw.data());
    }
    runCPUDeepSeekV4VerifierPackRaw(frame, kFormat, k, pendingRaw);
    EXPECT_EQ(pendingGuarded.front(), 0xb6); EXPECT_EQ(pendingGuarded.back(), 0xb6);
    auto serialPacked = std::vector<std::uint8_t>(pendingRaw.size(), 0);
    for (int r = 0; r < rows; ++r)
        store(*kernels, 0, 1, k.data() + r * kDim, serialPacked.data() + r * entry);
    EXPECT_TRUE(std::ranges::equal(pendingRaw, serialPacked));
    for (int b = 0; b < total; ++b)
    {
        fill(scratch, 72113u + b * 7u);
        auto *destination = b < base ? originalPool.data() + b * entry : pendingPool.data() + (b - base) * entry;
        store(*kernels, 0, 1, scratch.data(), destination);
    }
    std::vector<std::int32_t> selected(rows * topK, -1), positions(rows);
    for (int r = 0; r < rows; ++r)
    {
        const int position = frontier + r;
        positions[r] = position;
        if (ratio == 4)
        {
            // Deliberately noncontiguous selection in the larger CSA case.
            const int visible = (position + 1) / ratio;
            if (visible >= 1) selected[r * topK] = 0;
            if (visible >= 3) selected[r * topK + 1] = visible / 2;
            if (visible >= 2) selected[r * topK + (visible >= 3 ? 2 : 1)] = visible - 1;
        }
    }
    std::vector<float> expected(q.size(), 0.0f), guarded(q.size() + 2, 9182.0f);
    const auto output = std::span(guarded).subspan(1, q.size());
    const auto rawBefore = originalRaw, poolBefore = originalPool, newPoolBefore = pendingPool;
    const DeepSeekV4CPUVerifierSparseAttention grouped{
        .frame = frame, .heads = kHeads, .format = kFormat, .scale = kScale, .rope = rope, .ratio = ratio, .topK = topK,
        .queries = q, .currentKeys = k, .sinks = kSinks, .raw = {originalRaw, pendingRaw.first((rows - 1) * entry)},
        .pool = {originalPool, pendingPool}, .selected = selected, .output = output};
    runCPUDeepSeekV4VerifierSparseAttention(grouped);
    EXPECT_EQ(originalRaw, rawBefore); EXPECT_TRUE(std::ranges::equal(pendingRaw, serialPacked));
    EXPECT_EQ(originalPool, poolBefore); EXPECT_EQ(pendingPool, newPoolBefore);
    EXPECT_EQ(guarded.front(), 9182.0f); EXPECT_EQ(guarded.back(), 9182.0f);

    const auto access = ratio == 4 ? CompressedAccess::Selected : ratio == 128 ? CompressedAccess::All : CompressedAccess::None;
    auto serialRaw = originalRaw;
    // Ordinary CPU attention expects a non-null pool when compressed access
    // is enabled, even if this particular query sees no completed keys.
    std::vector<std::uint8_t> serialPool(std::max(total, 1) * entry, 0xe9);
    std::ranges::copy(originalPool, serialPool.begin());
    for (int r = 0; r < rows; ++r)
    {
        const int p = positions[r];
        if (ratio != 0 && (p + 1) % ratio == 0)
        {
            const int block = p / ratio;
            std::copy_n(pendingPool.data() + (block - base) * entry, entry, serialPool.data() + block * entry);
        }
        kernels->sparseAttention({.extent = {.rows = 1}, .heads = kHeads,
            .format = kFormat, .window = kWindow, .ratio = ratio, .topK = topK, .access = access, .scale = kScale,
            .rope = rope, .positions = positions.data() + r, .query = q.data() + r * kHeads * kDim,
            .chunkKV = k.data() + r * kDim, .rawRing = serialRaw.data(),
            .pool = ratio == 0 ? nullptr : serialPool.data(), .selected = topK == 0 ? nullptr : selected.data() + r * topK,
            .sinks = kSinks.data(), .output = expected.data() + r * kHeads * kDim}, nullptr);
        store(*kernels, p, kWindow, k.data() + r * kDim, serialRaw.data());
        EXPECT_EQ(std::memcmp(output.data() + r * kHeads * kDim, expected.data() + r * kHeads * kDim,
            kHeads * kDim * sizeof(float)), 0) << "position=" << p;
    }

    if (rows > 1)
    {
        // Negative control: ordinary grouped prefill reads its own prior
        // current-scratch values. It cannot certify grouped decode parity.
        std::vector<float> ordinary(q.size());
        kernels->sparseAttention({.extent = {.rows = rows}, .heads = kHeads,
            .format = kFormat, .window = kWindow, .ratio = ratio, .topK = topK, .access = access, .scale = kScale,
            .rope = rope, .positions = positions.data(), .query = q.data(), .chunkKV = k.data(),
            .rawRing = originalRaw.data(), .pool = ratio == 0 ? nullptr : serialPool.data(),
            .selected = topK == 0 ? nullptr : selected.data(), .sinks = kSinks.data(), .output = ordinary.data()}, nullptr);
        EXPECT_NE(std::memcmp(ordinary.data(), expected.data(), output.size_bytes()), 0);
        auto invalid = grouped;
        invalid.raw.pending = invalid.raw.pending.first(invalid.raw.pending.size() - 1);
        EXPECT_THROW(runCPUDeepSeekV4VerifierSparseAttention(invalid), std::invalid_argument);
    }
    if (topK != 0 && !selected.empty())
    {
        selected.front() = (frontier + 1) / ratio; // Earliest future ID for this row.
        EXPECT_THROW(runCPUDeepSeekV4VerifierSparseAttention(grouped), std::invalid_argument);
        EXPECT_EQ(std::memcmp(output.data(), expected.data(), output.size_bytes()), 0);
    }
}

/** @brief Compare native pending compressor state and records to the original CPU one-row operators. */
void checkCompressor(int frontier, int rows, int ratio, CompressedStream stream)
{
    SCOPED_TRACE(::testing::Message{} << "frontier=" << frontier << " rows=" << rows << " ratio=" << ratio
        << " stream=" << static_cast<int>(stream));
    const bool indexer = stream == CompressedStream::Indexer;
    const CompressorGeometry g{.ratio = ratio, .headDim = indexer ? 64 : kDim,
        .poolRows = kContext / ratio, .stream = stream, .ropeDim = 32};
    const int width = g.projectionWidth();
    const std::size_t entry = g.entryBytes();
    const int first = frontier / ratio, end = (frontier + rows) / ratio;
    const auto rope = RopePolicy::make(g.ropeDim, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    const auto kernels = createCPUDeepSeekV4Kernels();
    std::vector<float> ape(ratio * width), gain(g.headDim);
    std::vector<float> serialKV(g.stateRows() * width, 8192.0f), serialScore(serialKV.size(), 8192.0f);
    std::vector<std::uint8_t> serialPool(g.poolRows * entry, 0xa5);
    std::vector<float> k((frontier + rows) * width), s(k.size());
    fill(k, 17681u); fill(s, 83883u); fill(ape, 61u); fill(gain, 17817u);
    // These are literal chronological one-row pool/store operations. Neither
    // original address translation nor source arithmetic uses the verifier.
    const auto single = [&](std::int32_t p) {
        const auto i = static_cast<std::size_t>(p) * width;
        kernels->compressorPool({.extent = {.rows = 1}, .geometry = g, .positions = &p,
            .kv = k.data() + i, .score = s.data() + i, .ape = ape.data(), .stateKV = serialKV.data(),
            .stateScore = serialScore.data(), .gain = gain.data(), .eps = 1e-6f, .rope = rope, .pool = serialPool.data()}, nullptr);
        kernels->compressorStore({.extent = {.rows = 1}, .geometry = g, .positions = &p,
            .kv = k.data() + i, .score = s.data() + i, .ape = ape.data(), .stateKV = serialKV.data(),
            .stateScore = serialScore.data()}, nullptr);
    };
    for (int p = 0; p < frontier; ++p) single(p);
    const auto priorKV = serialKV, priorScore = serialScore;
    const auto pendingKV = std::span(k).subspan(static_cast<std::size_t>(frontier) * width);
    const auto inputScore = std::span(s).subspan(static_cast<std::size_t>(frontier) * width);
    const std::vector<float> sameKV(pendingKV.begin(), pendingKV.end());
    std::vector<float> stagedScore(rows * width);
    std::vector<std::uint8_t> guarded((end - first) * entry + 2, 0xb9);
    const auto out = std::span(guarded).subspan(1, (end - first) * entry);
    const DeepSeekV4CPUVerifierCompressor batch{.frame = DeepSeekV4VerifierFrame::fromFrontier(frontier, rows, kContext, kWindow),
        .geometry = g, .rope = rope, .eps = 1e-6f, .pendingKV = pendingKV, .pendingScore = stagedScore,
        .ape = ape, .gain = gain, .committedKV = priorKV, .committedScore = priorScore, .pendingPool = out};
    std::vector<float> expectedScore(rows * width);
    for (int r = 0; r < rows; ++r)
    {
        const int position = frontier + r;
        single(position);
        std::copy_n(serialScore.data() + (position % g.stateRows()) * width, width, expectedScore.data() + r * width);
    }
    for (int repeat = 0; repeat < 3; ++repeat)
    {
        SCOPED_TRACE(repeat);
        std::ranges::copy(inputScore, stagedScore.begin());
        std::ranges::fill(out, std::uint8_t{0xff});
        runCPUDeepSeekV4VerifierCompressor(batch);
        EXPECT_EQ(guarded.front(), 0xb9); EXPECT_EQ(guarded.back(), 0xb9);
        EXPECT_TRUE(std::ranges::equal(out, std::span(serialPool).subspan(first * entry, out.size())));
        EXPECT_EQ(std::memcmp(stagedScore.data(), expectedScore.data(), stagedScore.size() * sizeof(float)), 0);
        EXPECT_TRUE(std::ranges::equal(pendingKV, sameKV));
    }
    auto foreign = batch;
    foreign.pendingScore = foreign.pendingScore.first(foreign.pendingScore.size() - 1);
    EXPECT_THROW(runCPUDeepSeekV4VerifierCompressor(foreign), std::invalid_argument);
}

/** @brief Compare a bounded grouped indexer with ordinary serial per-row scoring and sorting. */
void checkIndexer(int frontier, int rows, int topK)
{
    SCOPED_TRACE(::testing::Message{} << "frontier=" << frontier << " rows=" << rows << " topK=" << topK);
    constexpr int ratio = 4, dim = 64;
    constexpr PackedIndexerKeyFormat format{dim};
    const std::size_t entryBytes = format.entryBytes();
    const int first = frontier / ratio, end = (frontier + rows) / ratio;
    std::vector<std::uint8_t> records(std::max(end, 1) * entryBytes, 0x7d);
    for (int b = 0; b < end; ++b)
    {
        std::array<float, dim> key{};
        fill(key, 17411u + b * 73u);
        qat::packIndexerKey(format, key.data(), records.data() + b * entryBytes);
    }
    const auto original = records;
    std::vector<float> q(rows * kHeads * dim), weights(rows * kHeads), scores(rows * topK + 2, 8182.0f);
    std::vector<std::int32_t> ids(rows * topK + 2, -17), serial(rows * topK, -29);
    fill(q, 17681u); fill(weights, 62031u);
    // Force exact ties on a late row, including when both pending and original
    // banks are visible. Earlier rows still exercise actual heap replacements.
    std::fill_n(q.end() - kHeads * dim, kHeads * dim, 0.0f);
    const DeepSeekV4CPUVerifierIndexer group{.frame = DeepSeekV4VerifierFrame::fromFrontier(frontier, rows, kContext, kWindow),
        .heads = kHeads, .format = format, .topK = topK, .weightScale = 0.07f, .queries = q, .weights = weights,
        .pool = {std::span(records).first(first * entryBytes), std::span(records).subspan(first * entryBytes, (end - first) * entryBytes)},
        .topScores = std::span(scores).subspan(1, rows * topK), .selected = std::span(ids).subspan(1, rows * topK)};
    const auto kernels = createCPUDeepSeekV4Kernels();
    for (int r = 0; r < rows; ++r)
    {
        const std::int32_t position = frontier + r;
        kernels->indexerTopK({.extent = {.rows = 1}, .heads = kHeads, .format = format, .ratio = ratio,
            .topK = topK, .poolRows = end, .positions = &position, .query = q.data() + r * kHeads * dim,
            .weights = weights.data() + r * kHeads, .weightScale = 0.07f, .pool = records.data(),
            .selected = serial.data() + r * topK}, nullptr);
    }
    runCPUDeepSeekV4VerifierIndexer(group);
    EXPECT_TRUE(std::ranges::equal(serial, group.selected));
    const auto last = group.selected.last(topK);
    for (int j = 0; j < topK; ++j) EXPECT_EQ(last[j], j < end ? j : -1);
    EXPECT_EQ(scores.front(), 8182.0f); EXPECT_EQ(scores.back(), 8182.0f);
    EXPECT_EQ(ids.front(), -17); EXPECT_EQ(ids.back(), -17);
    EXPECT_EQ(records, original);
    if (end > first)
    {
        auto invalid = group;
        invalid.pool.pending = invalid.pool.pending.first(invalid.pool.pending.size() - 1);
        EXPECT_THROW(runCPUDeepSeekV4VerifierIndexer(invalid), std::invalid_argument);
    }
}
} // namespace

/** @test Native raw-only, selected CSA and all-visible HCA serial-byte identity. */
TEST(DeepSeekV4CPUVerifierSparseAttention, ExactSerialRowsBeforeAndAfterRingAndPoolBoundaries)
{
    check(0, 4, 0);   check(6, 13, 0);   check(270, 1, 0);
    check(2, 1, 4);   check(3, 5, 4);    check(21, 13, 4);
    check(35, 3, 128); check(126, 4, 128); check(253, 7, 128);
}

/** @test Pending FP32 carry plus packed CSA/HCA records exactly equal ordinary sequential publication. */
TEST(DeepSeekV4CPUVerifierCompressor, NativePoolAndCarryMatchSerialAtEveryBoundary)
{
    for (const auto stream : {CompressedStream::Attention, CompressedStream::Indexer})
    {
        checkCompressor(0, 3, 4, stream);  // No completed block.
        checkCompressor(3, 13, 4, stream); // First CSA block and within-leaf overlap.
        checkCompressor(15, 13, 4, stream); // Already wrapped carry and several completions.
    }
    checkCompressor(35, 1, 128, CompressedStream::Attention);
    checkCompressor(126, 4, 128, CompressedStream::Attention);
    checkCompressor(253, 7, 128, CompressedStream::Attention);
}

/** @test Exact selected IDs with empty, short, tied, wrapping and pending key banks. */
TEST(DeepSeekV4CPUVerifierIndexer, StableVisibleTopKMatchesSerial)
{
    checkIndexer(0, 3, 5);
    checkIndexer(3, 5, 5);
    checkIndexer(17, 7, 1);
    checkIndexer(39, 13, 3);
    checkIndexer(245, 9, 7);
}

TEST(DeepSeekV4CPUVerifierBankStageContract, ExactChildWritesOnlyTentativeRowsAndReusesOriginalFrontier)
{
    using B = BufferId;
    using Stage = DeepSeekV4CPUVerifierBankStage;
    constexpr int maxRows = 4;
    const auto device = DeviceId::cpu();
    const auto entry = static_cast<std::size_t>(kFormat.entryBytes());
    const auto spec = [&](B id, std::size_t rows, std::size_t width, BufferTensorType type) -> GraphArenaStorageEntry {
        return {id, {.name = bufferIdName(id), .role = BufferRole::INOUT, .shape = {rows, width}, .tensor_type = type, .device = device}};
    };
    using T = BufferTensorType;
    const std::array entries{spec(B::DSV4_Q, maxRows, kHeads * kDim, T::FP32), spec(B::K_PROJ, maxRows, kDim, T::FP32),
        spec(B::LOGITS, 1, kHeads, T::FP32), spec(B::DSV4_ATTN, maxRows, kHeads * kDim, T::FP32),
        spec(B::DSV4_RAW_RING, kWindow, entry / sizeof(std::int32_t), T::INT32),
        spec(B::DSPARK_VERIFY_PENDING_RAW, maxRows, entry / sizeof(std::int32_t), T::INT32)};
    const PhysicalMemoryResource resource{.world_rank = 0, .device = device,
        .total_bytes = 16u << 20, .admission_available_bytes = 16u << 20};
    PhysicalMemoryPlanBuilder plan;
    constexpr auto owner = PhysicalMemoryOwner::ActivationArena;
    for (const auto &root : entries)
        plan.add(resource, owner, CPUTensorStorageDeclaration::fromDescriptor(root.descriptor, owner).physicalBytes());
    auto memory = std::make_shared<PhysicalMemoryAuthority>(std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    initCPUBackend(-1);
    MPIContext mpi(0, 1);
    TensorFactory factory(mpi);
    BufferArena arena({.factory = &factory, .physical_memory_authority = memory});
    for (const auto &root : entries) ASSERT_TRUE(arena.registerBuffer(root.id, root.descriptor));
    ASSERT_TRUE(arena.allocate());
    const auto tensor = [&](B id) -> TensorBase & { return dynamic_cast<TensorBase &>(*arena.getTensor(id)); };
    const auto upload = [&](B id, std::span<const std::byte> bytes) {
        ASSERT_EQ(bytes.size(), tensor(id).size_bytes());
        std::memcpy(tensor(id).raw_mutable_data(), bytes.data(), bytes.size());
        arena.markWritten(id, device, nullptr);
    };
    upload(B::LOGITS, std::as_bytes(std::span(kSinks)));
    const auto f = [&](B id) { return Qwen4ExpFloatBinding(tensor(id), id); };
    const auto i = [&](B id) { return Qwen4ExpIntBinding(tensor(id), id); };
    const auto q = f(B::DSV4_Q), kv = f(B::K_PROJ), out = f(B::DSV4_ATTN);
    const auto raw = i(B::DSV4_RAW_RING), pending = i(B::DSPARK_VERIFY_PENDING_RAW);
    const auto rope = RopePolicy::make(kFormat.ropeDim, 10000.f, 0, 1.f, 32.f, 1.f);
    const auto kernels = createCPUDeepSeekV4Kernels();
    DeviceGraphExecutor executor;
    executor.setArena(&arena);
    const auto context = IDeviceContext::create(device, 1);
    ASSERT_NE(context, nullptr);
    std::int32_t frontier = 0;
    for (const int rows : {maxRows, 1})
    {
        const Stage::Frame frame{rows, kContext, kWindow, {device, &frontier, 1}};
        ComputeGraph graph;
        EXPECT_THROW((void)Stage(device, arena, frame, Stage::PackRaw{kFormat, kv, {tensor(B::DSV4_RAW_RING), B::DSPARK_VERIFY_PENDING_RAW}}),
            std::invalid_argument);
        EXPECT_THROW((void)Stage(device, arena, frame, Stage::PackRaw{kFormat, kv, raw}), std::invalid_argument);
        graph.addNode("pack", std::make_unique<Stage>(device, arena, frame, Stage::PackRaw{kFormat, kv, pending}), device);
        auto attend = std::make_unique<Stage>(device, arena, frame, Stage::Attend{kHeads, 0, 0, kFormat, kScale, rope,
            q, kv, Qwen4ExpImmutableWeightBinding(tensor(B::LOGITS)), raw, rows > 1 ? std::optional(pending) : std::nullopt,
            std::nullopt, std::nullopt, out});
        EXPECT_EQ(std::ranges::any_of(attend->bufferContract().inputs, [](const auto &input) { return input.id == B::DSPARK_VERIFY_PENDING_RAW; }),
            rows > 1);
        const auto key = attend->graphCaptureVariantSignature();
        auto *observed = attend.get();
        graph.addNode("attention", std::move(attend), device);
        graph.addDependency("attention", "pack");
        graph.setTerminalNode("attention");
        std::vector<std::uint8_t> ring(kWindow * entry), packed(maxRows * entry, 0xa5);
        std::vector<float> qValues(maxRows * kHeads * kDim), kValues(maxRows * kDim), expected(qValues.size(), 197.f);
        std::array<float, kDim> scratch{};
        for (const int start : {13, 0, 13})
        {
            SCOPED_TRACE(start);
            frontier = start;
            std::ranges::fill(ring, 0x7f);
            std::ranges::fill(packed, 0xa5);
            std::ranges::fill(expected, 197.f);
            fill(qValues, 51975u + start);
            fill(kValues, 10175u + start);
            for (int p = 0; p < start; ++p)
            {
                fill(scratch, 1031u + p);
                store(*kernels, p, kWindow, scratch.data(), ring.data());
            }
            upload(B::DSV4_Q, std::as_bytes(std::span(qValues)));
            upload(B::K_PROJ, std::as_bytes(std::span(kValues)));
            upload(B::DSV4_RAW_RING, std::as_bytes(std::span(ring)));
            upload(B::DSPARK_VERIFY_PENDING_RAW, std::as_bytes(std::span(packed)));
            upload(B::DSV4_ATTN, std::as_bytes(std::span(expected)));
            ASSERT_TRUE(executor.execute(graph, context.get()));
            EXPECT_EQ(frontier, start);
            EXPECT_EQ(observed->graphCaptureVariantSignature(), key);
            EXPECT_EQ(std::memcmp(tensor(B::DSV4_RAW_RING).raw_data(), ring.data(), ring.size()), 0);
            for (int r = 0; r < rows; ++r)
            {
                const std::int32_t position = start + r;
                const auto *kvRow = kValues.data() + r * kDim;
                kernels->sparseAttention({.extent = {.rows = 1}, .heads = kHeads, .format = kFormat, .window = kWindow,
                    .ratio = 0, .topK = 0, .access = CompressedAccess::None, .scale = kScale, .rope = rope, .positions = &position,
                    .query = qValues.data() + r * kHeads * kDim, .chunkKV = kvRow, .rawRing = ring.data(), .pool = nullptr,
                    .selected = nullptr, .sinks = kSinks.data(), .output = expected.data() + r * kHeads * kDim}, nullptr);
                store(*kernels, position, kWindow, kvRow, ring.data());
                store(*kernels, 0, 1, kvRow, packed.data() + r * entry);
            }
            EXPECT_EQ(std::memcmp(tensor(B::DSPARK_VERIFY_PENDING_RAW).raw_data(), packed.data(), packed.size()), 0);
            EXPECT_EQ(std::memcmp(tensor(B::DSV4_ATTN).raw_data(), expected.data(), expected.size() * sizeof(float)), 0);
        }
    }
}
} // namespace llaminar2::test

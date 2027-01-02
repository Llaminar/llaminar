/**
 * @file Test__DeepSeekV4SpeculativeBankPublication.cpp
 * @brief Verify target pending-bank ownership, visibility, and CPU accepted-prefix publication.
 *
 * The byte fixtures are executable storage contracts, not recorded model
 * traces. An independent literal one-input-at-a-time writer establishes the
 * expected final backing for every prefix, including invisible/rejected rows.
 */
#include "models/deepseek4/DeepSeekV4SpeculativeBankPublicationCPU.h"
#include "models/deepseek4/DeepSeekV4VerifierWorkspace.h"

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <limits>
#include <set>
#include <vector>
#include "models/deepseek4/DeepSeekV4BufferId.h"

namespace llaminar2::test
{
namespace
{
using namespace deepseek4;
using Bank = DeepSeekV4PendingBank;
using Source = DeepSeekV4VerifierBank;
using Publish = DeepSeekV4SpeculativeBankPublicationCPU;
constexpr auto count = Publish::kBankCount;
constexpr std::byte poison{0xa5};

/** @return Record strides independent of pending storage layout. */
std::size_t rowBytes(const DeepSeekV4ArchiveGeometry &g, const DeepSeekV4LayerArchive &l, Bank bank)
{
    switch (bank)
    {
    case Bank::Raw: return g.kvEntryBytes;
    case Bank::AttentionPool: return l.ratio > 0 ? g.kvEntryBytes : 0;
    case Bank::IndexerPool: return l.ratio == 4 ? g.indexerEntryBytes : 0;
    case Bank::AttentionKV: case Bank::AttentionScoreWithAPE: return sizeof(float) * l.compressorWidth;
    case Bank::IndexerKV: case Bank::IndexerScoreWithAPE: return sizeof(float) * l.indexerWidth;
    case Bank::Count: break;
    }
    throw std::invalid_argument("invalid fixture bank");
}

/** @return Original serial target backing slots for the requested populated bank. */
int originalRows(const DeepSeekV4ArchiveGeometry &g, const DeepSeekV4LayerArchive &l, Bank bank)
{
    if (!rowBytes(g, l, bank)) return 0;
    if (bank == Bank::Raw) return g.window;
    if (bank == Bank::AttentionPool || bank == Bank::IndexerPool) return g.contextTokens / l.ratio;
    return 2 * l.ratio;
}

/** @return A durable address for a serial input position, or -1 when no pool row completes. */
int serialStoreSlot(const DeepSeekV4ArchiveGeometry &g, const DeepSeekV4LayerArchive &l, Bank bank, int position)
{
    if (!rowBytes(g, l, bank)) return -1;
    if (bank == Bank::Raw) return position % g.window;
    if (bank == Bank::AttentionPool || bank == Bank::IndexerPool)
        return (position + 1) % l.ratio == 0 ? position / l.ratio : -1;
    return position % (2 * l.ratio);
}

/** @brief Make different layers, banks, serial positions and padding individually distinguishable. */
void record(std::span<std::byte> destination, std::size_t layer, std::size_t bank, int position)
{
    for (std::size_t n = 0; n < destination.size(); ++n)
        destination[n] = static_cast<std::byte>((layer * 37 + bank * 53 + position * 251u + n * 79) & 255u);
    // Distinguish rows separated by exactly 256, the HCA state-ring period.
    destination[0] = static_cast<std::byte>(position & 255);
    destination[1] = static_cast<std::byte>((position >> 8) & 255);
}

/** @return Mixed original compression policies, including noncontiguous CSA layers. */
DeepSeekV4ArchiveGeometry fixtureGeometry(int context = 271)
{
    return {.window = 7, .contextTokens = context, .kvEntryBytes = 20, .indexerEntryBytes = 12,
            .layers = {{0, 0, 0}, {4, 3, 5}, {128, 9, 0}, {0, 0, 0}, {4, 2, 7}}};
}
} // namespace

/** @test Independent serial visibility across causal raw wrap and each compressed-block boundary. */
TEST(DeepSeekV4SpeculativeBankContract, SelectsExactlyOneAuthorityForEveryVisibleRow)
{
    const auto model = fixtureGeometry();
    const DeepSeekV4SpeculativeBankLayout layout(model, 13);
    EXPECT_FALSE(layout.frame(-1, 1).valid());
    EXPECT_FALSE(layout.frame(0, 0).valid());
    EXPECT_FALSE(layout.frame(0, 14).valid());
    EXPECT_FALSE(layout.frame(model.contextTokens, 1).valid());
    EXPECT_FALSE(layout.frame(std::numeric_limits<int>::max(), 1).valid());
    for (int frontier = 0; frontier < model.contextTokens; ++frontier)
    {
        const int rows = std::min(13, model.contextTokens - frontier);
        const auto frame = layout.frame(frontier, rows);
        ASSERT_TRUE(frame.valid());
        EXPECT_EQ(frame.inputs().begin, frontier); EXPECT_EQ(frame.inputs().end, frontier + rows);
        EXPECT_FALSE(frame.admitsCommit(rows + 1));
        EXPECT_FALSE(frame.admitsCommit(-1));
        for (int q = frontier; q < frontier + rows; ++q)
        {
            for (int p = q - model.window; p <= q + 1; ++p)
            {
                const auto a = frame.raw(q, p);
                if (p < 0 || p == q + 1 || p == q - model.window)
                    EXPECT_EQ(a.bank, Source::Invisible);
                else
                {
                    EXPECT_EQ(a.bank, p < frontier ? Source::Committed : Source::Pending);
                    EXPECT_EQ(a.row, p < frontier ? p % model.window : p - frontier);
                }
            }
            for (const int ratio : {4, 128})
            {
                const int finished = (q + 1) / ratio;
                for (int b = 0; b <= finished; ++b)
                {
                    const auto a = frame.pool(ratio, q, b);
                    if (b == finished)
                        EXPECT_EQ(a.bank, Source::Invisible);
                    else if ((b + 1) * ratio <= frontier)
                    {
                        EXPECT_EQ(a.bank, Source::Committed); EXPECT_EQ(a.row, b);
                    }
                    else
                    {
                        EXPECT_EQ(a.bank, Source::Pending); EXPECT_EQ(a.row, b - frontier / ratio);
                    }
                }
                // The completion row itself and all compressor projections it
                // reads, including the previous CSA block, use original positions.
                if ((q + 1) % ratio == 0)
                {
                    const int row = q / ratio;
                    for (int p = std::max(-1, q - 2 * ratio); p <= q + 1; ++p)
                    {
                        const auto a = frame.compressorInput(ratio, row, p);
                        const int first = std::max(0, q + 1 - (ratio == 4 ? 8 : ratio));
                        if (p < first || p > q)
                            EXPECT_EQ(a.bank, Source::Invisible);
                        else
                        {
                            EXPECT_EQ(a.bank, p < frontier ? Source::Committed : Source::Pending);
                            EXPECT_EQ(a.row, p < frontier ? p % (2 * ratio) : p - frontier);
                        }
                    }
                }
            }
        }
        EXPECT_EQ(frame.raw(frontier + rows, frontier).bank, Source::Invisible);
        EXPECT_EQ(frame.pool(0, frontier, 0).bank, Source::Invisible);
    }
}

/** @test Shared capacity fits all frame origins; only accepted surviving physical writes are published. */
TEST(DeepSeekV4SpeculativeBankPublicationContract, EveryAcceptedPrefixMatchesLiteralSerialStorage)
{
    const auto model = fixtureGeometry();
    constexpr int maxRows = 13;
    const DeepSeekV4SpeculativeBankLayout layout(model, maxRows);
    const auto bank = [](std::size_t b) { return static_cast<Bank>(b); };
    using Buffers = std::array<std::vector<std::byte>, count>;
    Buffers pending;
    Publish::PendingRoots roots;
    std::vector<Buffers> actual(model.layers.size()), before(model.layers.size());
    std::vector<Publish::OriginalLayer> original(model.layers.size());
    std::size_t accounted = 0;
    for (std::size_t b = 0; b < count; ++b)
    {
        const auto capacity = layout.rootBytes(bank(b));
        pending[b].resize(capacity);
        roots[b] = pending[b];
        std::size_t expectedOffset = 0;
        for (std::size_t l = 0; l < model.layers.size(); ++l)
        {
            const auto view = layout.view(l, bank(b));
            const auto stride = rowBytes(model, model.layers[l], bank(b));
            const int slots = originalRows(model, model.layers[l], bank(b));
            actual[l][b].resize(slots * stride);
            before[l][b].resize(slots * stride);
            original[l][b] = actual[l][b];
            if (view.allocationBytes())
            {
                EXPECT_EQ(view.rowBytes, stride);
                EXPECT_EQ(view.offsetBytes, expectedOffset);
                expectedOffset += view.allocationBytes();
            }
            else EXPECT_EQ(slots, 0);
        }
        EXPECT_EQ(expectedOffset, capacity);
        accounted += capacity;
    }
    EXPECT_EQ(accounted, layout.totalPendingBytes());
    const Publish publisher(layout, roots, original);
    for (const int frontier : {0, 1, 3, 4, 6, 7, 11, 12, 21, 125, 126, 127, 128, 129, 253, 255, 263, 270})
    {
        SCOPED_TRACE(frontier);
        const int live = std::min(maxRows, model.contextTokens - frontier);
        for (auto &root : pending) std::fill(root.begin(), root.end(), poison);
        for (std::size_t l = 0; l < model.layers.size(); ++l)
            for (std::size_t b = 0; b < count; ++b)
            {
                const auto &layer = model.layers[l];
                const auto stride = rowBytes(model, layer, bank(b));
                const auto view = layout.view(l, bank(b));
                std::fill(before[l][b].begin(), before[l][b].end(), poison);
                for (int p = 0; p < frontier; ++p)
                    if (const int slot = serialStoreSlot(model, layer, bank(b), p); slot >= 0)
                        record(std::span(before[l][b]).subspan(slot * stride, stride), l, b, p);
                int nextPool = 0;
                for (int p = frontier; p < frontier + live; ++p)
                {
                    if (serialStoreSlot(model, layer, bank(b), p) < 0) continue;
                    const int offset = bank(b) == Bank::AttentionPool || bank(b) == Bank::IndexerPool ? nextPool++ : p - frontier;
                    ASSERT_LT(offset, view.capacityRows);
                    record(std::span(pending[b]).subspan(view.offsetBytes + offset * stride, stride), l, b, p);
                }
            }
        const auto immutable = pending;
        // Reverse the accepted count to detect accumulation from a previous
        // wider leaf. A discard has no durable writes, even after wrap.
        for (int accepted = live; accepted >= 0; --accepted)
        {
            SCOPED_TRACE(accepted);
            auto reference = before;
            std::size_t liveBytes = 0;
            for (std::size_t l = 0; l < model.layers.size(); ++l)
                for (std::size_t b = 0; b < count; ++b)
                {
                    std::ranges::copy(before[l][b], actual[l][b].begin());
                    const auto stride = rowBytes(model, model.layers[l], bank(b));
                    std::set<int> unique;
                    for (int p = frontier; p < frontier + accepted; ++p)
                        if (const int slot = serialStoreSlot(model, model.layers[l], bank(b), p); slot >= 0)
                        {
                            unique.insert(slot);
                            record(std::span(reference[l][b]).subspan(slot * stride, stride), l, b, p);
                        }
                    liveBytes += unique.size() * stride;
                }
            EXPECT_THROW((void)publisher.publish(frontier, live, live + 1), std::invalid_argument);
            EXPECT_EQ(actual, before);
            EXPECT_EQ(publisher.publish(frontier, live, accepted), liveBytes);
            EXPECT_EQ(actual, reference);
            EXPECT_EQ(pending, immutable);
        }
    }
    auto alias = original;
    alias[3][0] = alias[0][0];
    EXPECT_THROW((Publish(layout, roots, alias)), std::invalid_argument);
}

/** @test Malformed capacity, nonexistent pool, and overflow fail before allocation. */
TEST(DeepSeekV4SpeculativeBankPublicationContract, RejectsInvalidGeometry)
{
    auto model = fixtureGeometry();
    EXPECT_THROW((DeepSeekV4SpeculativeBankLayout(model, 0)), std::invalid_argument);
    EXPECT_THROW((DeepSeekV4SpeculativeBankLayout(model, model.contextTokens + 1)), std::invalid_argument);
    auto unaligned = model;
    ++unaligned.kvEntryBytes;
    EXPECT_THROW((DeepSeekV4SpeculativeBankLayout(unaligned, 6)), std::invalid_argument);
    const DeepSeekV4SpeculativeBankLayout shortContext(fixtureGeometry(18), 6);
    EXPECT_EQ(shortContext.view(2, Bank::AttentionPool).allocationBytes(), 0u);
    EXPECT_EQ(shortContext.committedRows(2, Bank::AttentionPool), 0);
    model.kvEntryBytes = std::numeric_limits<std::size_t>::max() & ~std::size_t{3};
    EXPECT_THROW((DeepSeekV4SpeculativeBankLayout(model, 2)), std::overflow_error);
}
/** @test Verifier state survives across layers; exact scratch roots are shared only inside one participant. */
TEST(DeepSeekV4VerifierWorkspaceContract, QuotesDistinctPendingRootsAndOneSerialScratchSet)
{
    using namespace deepseek4;
    constexpr int rows = 13, heads = 17, depth = 128, topK = 7;
    const auto target = fixtureGeometry();
    for (const auto device : {DeviceId::cpu(), DeviceId::cuda(5)})
    {
        const DeepSeekV4VerifierWorkspace workspace(target, {device, rows, heads, depth, topK});
        ASSERT_EQ(workspace.entries().size(), device.is_cpu() ? 9u : 10u);
        std::set<BufferId> registered;
        const auto find = [&](BufferId id) -> const GraphArenaStorageEntry & {
            const auto entries = workspace.entries();
            const auto it = std::ranges::find(entries, id, &GraphArenaStorageEntry::id);
            if (it == entries.end()) throw std::invalid_argument("missing expected verifier root");
            return *it;
        };
        for (const auto &entry : workspace.entries())
        {
            EXPECT_TRUE(registered.insert(entry.id).second);
            EXPECT_EQ(entry.descriptor.device, device);
            EXPECT_EQ(entry.descriptor.name, deepseek4::bufferIdName(entry.id));
        }
        for (std::size_t k = 0; k < count; ++k)
        {
            const auto bank = static_cast<DeepSeekV4PendingBank>(k);
            const auto root = workspace.pending(0, bank).root;
            std::size_t previousEnd = 0;
            for (std::size_t layer = 0; layer < target.layers.size(); ++layer)
            {
                const auto next = workspace.pending(layer, bank);
                EXPECT_EQ(next.root, root);
                if (next.view.capacityRows)
                {
                    EXPECT_EQ(next.view.offsetBytes, previousEnd);
                    EXPECT_EQ(next.view.rowBytes, rowBytes(target, target.layers[layer], bank));
                    previousEnd += next.view.allocationBytes();
                }
            }
            const auto &description = find(root).descriptor;
            EXPECT_EQ(description.role, BufferRole::INOUT);
            EXPECT_EQ(description.sizeBytes(), previousEnd);
        }
        EXPECT_EQ(find(deepseek4::DSPARK_VERIFY_IDX_SELECTED).descriptor.sizeBytes(), rows * topK * sizeof(std::int32_t));
        EXPECT_EQ(find(deepseek4::DSPARK_VERIFY_IDX_SCORES).descriptor.sizeBytes(),
            rows * (target.contextTokens / 4) * sizeof(float));
        if (device.is_cuda())
        {
            EXPECT_EQ(find(deepseek4::DSPARK_VERIFY_ATTN_PARTIALS).descriptor.sizeBytes(),
                rows * 2 * 4 * 16 * (depth + 2) * sizeof(float));
        }
        else
        {
            EXPECT_FALSE(registered.contains(deepseek4::DSPARK_VERIFY_ATTN_PARTIALS));
        }
    }
}

/** @test No registerable pool/score or indexer scratch is invented for absent layer streams. */
TEST(DeepSeekV4VerifierWorkspaceContract, EmptyPhysicalBanksAreNotRegistered)
{
    using namespace deepseek4;
    auto none = fixtureGeometry(1);
    none.layers = {{0, 0, 0}};
    const DeepSeekV4VerifierWorkspace rawOnly(none, {DeviceId::cpu(), 1, 257, 128, 0});
    ASSERT_EQ(rawOnly.entries().size(), 1u);
    EXPECT_EQ(rawOnly.entries().front().id, deepseek4::DSPARK_VERIFY_PENDING_RAW);

    auto incomplete = fixtureGeometry(3);
    const DeepSeekV4VerifierWorkspace noPool(incomplete, {DeviceId::cuda(0), 3, 5, 128, 11});
    EXPECT_EQ(noPool.pending(1, DeepSeekV4PendingBank::AttentionPool).view.capacityRows, 0);
    EXPECT_FALSE(std::ranges::any_of(noPool.entries(), [](const auto &e) {
        return e.id == deepseek4::DSPARK_VERIFY_PENDING_ATTN_POOL || e.id == deepseek4::DSPARK_VERIFY_PENDING_IDX_POOL ||
               e.id == deepseek4::DSPARK_VERIFY_IDX_SCORES;
    }));
    EXPECT_FALSE(noPool.bankLayout().frame(2, 2).valid());
    EXPECT_THROW((DeepSeekV4VerifierWorkspace(incomplete, {DeviceId::cpu(), 1, 2, 128, 0})), std::invalid_argument);
    EXPECT_THROW((DeepSeekV4VerifierWorkspace(incomplete, {DeviceId::rocm(0), 1, 2, 128, 11})), std::invalid_argument);
}

/** @test The first grid lays out its rows with PreAttentionRowStorage. The admitted bank holds the last byte of the last row wherever the root lies. */
TEST(DeepSeekV4VerifierWorkspaceContract, PreAttentionRowsStayInTheirBank)
{
    using namespace deepseek4;
    for (const int rows : {1, 2, 6, 8, 40})
    {
        SCOPED_TRACE(rows);
        const DeepSeekV4VerifierWorkspace workspace(fixtureGeometry(), {DeviceId::cuda(0), rows, 5, 128, 11, true});
        const auto bank = workspace.preBank();
        const auto last = [&] {
            const auto storage = decode_flow::PreAttentionRowStorage::at(reinterpret_cast<void *>(std::uintptr_t{4096}), static_cast<std::size_t>(rows));
            return reinterpret_cast<std::uintptr_t>(storage.rows.scratch + rows) - 4096u;
        }();
        EXPECT_GE(bank.bytes, last + 255u); // The stage aligns the first bank to 256 bytes.
        const auto root = std::ranges::find(workspace.entries(), deepseek4::DSPARK_VERIFY_DECODE_ROWS, &GraphArenaStorageEntry::id);
        ASSERT_NE(root, workspace.entries().end());
        EXPECT_GE(root->descriptor.shape[1] * sizeof(std::uint32_t), bank.byteOffset + bank.bytes);
    }
}
} // namespace llaminar2::test

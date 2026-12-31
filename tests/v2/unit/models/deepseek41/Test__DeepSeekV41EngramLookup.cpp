/**
 * @file Test__DeepSeekV41EngramLookup.cpp
 * @brief Device-free Engram lookup: reference rows for every chunk split, and values from a real file in RAM or mapped.
 */
#include "loaders/HostImmutableRowProvider.h"
#include "loaders/ModelLoader.h"
#include "models/deepseek41/DeepSeekV41EngramLookup.h"
#include "utils/HostPageSize.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <unistd.h>
#include <vector>

using namespace llaminar2;

namespace
{
#include "fixtures/deepseek41_reference_golden.inc"

constexpr std::size_t kElements = 32, kHeads = 24;

/** @brief Release hash constants over buckets small enough for a file; the token map is the identity. */
DeepSeekV41EngramGeometry smallGeometry()
{
    DeepSeekV41EngramGeometry g;
    g.layers = {1, 14};
    g.maximumOrder = 4;
    g.headsPerOrder = 8;
    g.rowElements = kElements;
    g.compressedPad = 2;
    g.tokenMap.resize(100);
    std::iota(g.tokenMap.begin(), g.tokenMap.end(), 0);
    g.multipliers = kReleaseMultipliers;
    for (std::size_t i = 0; i < 2 * kHeads; ++i)
    {
        g.offsets.push_back(static_cast<std::int64_t>(g.rows));
        g.primes.push_back(101 + static_cast<std::int64_t>(2 * i));
        g.rows += static_cast<std::uint64_t>(g.primes.back());
    }
    return g;
}

/** @brief A Q8_0 table in a real file: one block of an FP16 scale and 32 codes per row. */
struct TableFile
{
    std::filesystem::path path = std::filesystem::temp_directory_path() / ("dsv41-engram-" + std::to_string(::getpid()));
    ImmutableRowTableSource source;
    explicit TableFile(std::uint64_t rows)
    {
        path += "-" + std::to_string(rows) + ".bin";
        std::ofstream out(path, std::ios::binary);
        out.write("0123456789012345678901234567890", 32);
        for (std::uint64_t row = 0; row < rows; ++row)
        {
            const std::uint16_t half = 0x3800; // 0.5
            out.write(reinterpret_cast<const char *>(&half), 2);
            for (std::size_t c = 0; c < kElements; ++c) out.put(static_cast<char>(code(row, c)));
        }
        source = {.path = path.string(), .tensor_name = "per_layer_token_embd.weight", .file_offset = 32, .rows = rows,
                  .row_elements = kElements, .format = GGUFTensorType::Q8_0};
    }
    ~TableFile() { std::filesystem::remove(path); }
    static std::int8_t code(std::uint64_t row, std::size_t c) { return static_cast<std::int8_t>((row * 31 + c * 7) % 255 - 127); }
    static float value(std::int64_t row, std::size_t c) { return 0.5f * code(static_cast<std::uint64_t>(row), c); }
};

std::shared_ptr<HostImmutableRowProvider> open(const TableFile &file, ImmutableRowStorage storage)
{
    const auto policy = ImmutableRowTableStoragePolicy::forStorage(storage, hostPageBytes(), 2);
    PhysicalMemoryPlanBuilder plan;
    plan.add({0, DeviceId::cpu(), 1ull << 34, 1ull << 34}, PhysicalMemoryOwner::ImmutableTableStorage, ImmutableRowTable::physicalBytes(file.source, policy));
    auto memory = std::make_shared<PhysicalMemoryAuthority>(std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    return HostImmutableRowProvider::fromWholeTable(std::make_unique<ImmutableRowTable>(file.source, policy, DeviceId::cpu(), memory,
                                                                                       ImmutableRowTableHostPlacement::taskPolicy()));
}
} // namespace

TEST(DeepSeekV41EngramLookup, RowsAndValuesDoNotDependOnTheChunkSplit)
{
    const auto geometry = smallGeometry();
    const TableFile file(geometry.rows);
    std::vector<std::int32_t> tokens(23);
    for (std::size_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<std::int32_t>((i * 37 + 5) % 100);
    // The definition: hash the last four ids of every position directly.
    std::vector<std::int64_t> expected(tokens.size() * 2 * kHeads);
    for (std::size_t p = 0; p < tokens.size(); ++p)
        for (int layer = 0; layer < 2; ++layer)
        {
            std::int32_t ngram[4];
            for (std::size_t b = 0; b < 4; ++b) ngram[b] = b > p ? geometry.compressedPad : tokens[p - b];
            geometry.hash(layer, ngram, std::span(expected).subspan((p * 2 + layer) * kHeads, kHeads));
        }
    for (const auto storage : {ImmutableRowStorage::RAM, ImmutableRowStorage::MemoryMapped})
    {
        const DeepSeekV41EngramLookup lookup(geometry, open(file, storage));
        EXPECT_EQ(lookup.rowBytes(), 34u);
        for (const std::size_t chunk : {1u, 2u, 3u, 4u, 9u, 23u})
        {
            // A previous request leaves its ids behind; positions must hide them.
            std::vector<std::int32_t> history(lookup.historySlots(), 99);
            for (std::size_t first = 0; first < tokens.size(); first += chunk)
            {
                const auto part = std::span<const std::int32_t>(tokens).subspan(first, std::min(chunk, tokens.size() - first));
                for (int layer = 0; layer < 2; ++layer)
                {
                    std::vector<std::int64_t> ids(part.size() * kHeads);
                    lookup.rowIds(layer, part, static_cast<int>(first), history, ids);
                    std::vector<std::byte> native(ids.size() * lookup.rowBytes());
                    std::vector<float> values(ids.size() * kElements);
                    lookup.gather(ids, native, values);
                    for (std::size_t i = 0; i < ids.size(); ++i)
                    {
                        ASSERT_EQ(ids[i], expected[((first + i / kHeads) * 2 + layer) * kHeads + i % kHeads]) << "chunk " << chunk << " token " << first + i / kHeads;
                        for (std::size_t c = 0; c < kElements; ++c) ASSERT_EQ(values[i * kElements + c], TableFile::value(ids[i], c));
                    }
                }
                lookup.storeHistory(part, static_cast<int>(first), history);
            }
        }
    }
}

TEST(DeepSeekV41EngramLookup, RefusesForeignTablesTokensAndExtents)
{
    const auto geometry = smallGeometry();
    const TableFile file(geometry.rows), foreign(geometry.rows - 1);
    EXPECT_THROW(DeepSeekV41EngramLookup(geometry, nullptr), std::invalid_argument);
    EXPECT_THROW(DeepSeekV41EngramLookup(geometry, open(foreign, ImmutableRowStorage::RAM)), std::invalid_argument);
    const DeepSeekV41EngramLookup lookup(geometry, open(file, ImmutableRowStorage::RAM));
    std::vector<std::int32_t> history(3);
    std::vector<std::int64_t> ids(kHeads);
    const std::int32_t outside = 100, inside = 7;
    EXPECT_THROW(lookup.rowIds(0, std::span(&outside, 1), 0, history, ids), std::invalid_argument);
    EXPECT_THROW(lookup.rowIds(0, std::span(&inside, 1), 0, std::span(history).first(2), ids), std::invalid_argument);
    EXPECT_THROW(lookup.rowIds(2, std::span(&inside, 1), 0, history, ids), std::invalid_argument);
    std::vector<std::byte> native(1);
    std::vector<float> values(kHeads * kElements);
    EXPECT_THROW(lookup.gather(ids, native, values), std::invalid_argument);
}

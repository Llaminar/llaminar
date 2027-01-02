/**
 * @file Test__ImmutableRowFileReader.cpp
 * @brief Rows read from a file equal its bytes, for every pattern and number of rows, cold and cached; a bad file fails the call only.
 */
#include "loaders/ImmutableRowFileReader.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace llaminar2;

namespace
{
/** @brief Rows of 272 bytes behind an odd offset: many of them lie across a page border, and the last one ends the file. */
struct RowFile
{
    static constexpr std::size_t kRowBytes = 272, kFirstByte = 37, kRows = 40'000;
    std::string path = std::string(std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp") + "/llaminar-row-reader-XXXXXX";
    int fd = ::mkstemp(path.data());
    std::vector<std::byte> bytes = std::vector<std::byte>(kFirstByte + kRows * kRowBytes);

    RowFile()
    {
        std::mt19937_64 random(7);
        for (auto &b : bytes) b = static_cast<std::byte>(random());
        if (fd < 0 || ::write(fd, bytes.data(), bytes.size()) != static_cast<ssize_t>(bytes.size()) || ::fdatasync(fd) != 0) throw std::runtime_error("row file");
    }
    ~RowFile()
    {
        ::close(fd);
        ::unlink(path.c_str());
    }
    void dropFromPageCache() const { (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); }
    const std::byte *row(std::int64_t id) const { return bytes.data() + kFirstByte + static_cast<std::size_t>(id) * kRowBytes; }
    void expectRows(std::span<const std::int64_t> ids, const std::vector<std::byte> &out) const
    {
        for (std::size_t i = 0; i < ids.size(); ++i) ASSERT_EQ(std::memcmp(out.data() + i * kRowBytes, row(ids[i]), kRowBytes), 0) << "row " << ids[i] << " at " << i;
    }
};

std::vector<std::int64_t> randomRows(std::size_t count, unsigned seed)
{
    std::mt19937_64 random(seed);
    std::vector<std::int64_t> ids(count);
    for (auto &id : ids) id = static_cast<std::int64_t>(random() % RowFile::kRows);
    return ids;
}
} // namespace

TEST(ImmutableRowFileReader, EveryPatternAndCountGivesTheBytesOfTheFile)
{
    const RowFile file;
    ImmutableRowFileReader reader(file.fd, file.path, RowFile::kFirstByte, RowFile::kRowBytes);
    std::vector<std::vector<std::int64_t>> batches{{}, {0}, {RowFile::kRows - 1}, std::vector<std::int64_t>(3000, 15), std::vector<std::int64_t>(3000, RowFile::kRows - 1)};
    // Around the number of reads in flight, the block that one thread takes, and the batch that wakes the helpers.
    for (const std::size_t count : {48, 63, 64, 65, 511, 512, 513, 1024, 1025, 1536, 1537, 20'000}) batches.push_back(randomRows(count, static_cast<unsigned>(count)));
    std::vector<std::int64_t> all(RowFile::kRows); // Neighbours, upwards and downwards; the number exceeds every buffer of the reader.
    std::iota(all.begin(), all.end(), 0);
    batches.push_back(all);
    std::ranges::reverse(all);
    batches.push_back(all);
    for (const auto &ids : batches)
        for (const bool cold : {true, false})
        {
            SCOPED_TRACE(std::to_string(ids.size()) + (cold ? " rows, cold" : " rows, cached"));
            if (cold) file.dropFromPageCache();
            std::vector<std::byte> out(ids.size() * RowFile::kRowBytes);
            const auto seen = reader.read(ids, out.data());
            EXPECT_EQ(seen.readyRows + seen.waitedRows, ids.size());
            file.expectRows(ids, out);
        }
}

TEST(ImmutableRowFileReader, ScatteredRowsLeaveTheOtherPositionsAlone)
{
    const RowFile file;
    ImmutableRowFileReader reader(file.fd, file.path, RowFile::kFirstByte, RowFile::kRowBytes);
    for (const std::size_t count : {5, 5000})
    {
        const auto ids = randomRows(count, 3);
        std::vector<ImmutableRowTableScatterRow> rows;
        for (std::size_t i = 0; i < count; ++i) rows.push_back({ids[i], 3 * i + 1});
        std::vector<std::byte> out(3 * count * RowFile::kRowBytes, std::byte{0x5a});
        file.dropFromPageCache();
        (void)reader.read(rows, out.data());
        for (std::size_t at = 0; at < 3 * count; ++at)
        {
            const auto *got = out.data() + at * RowFile::kRowBytes;
            if (at % 3 == 1) ASSERT_EQ(std::memcmp(got, file.row(ids[at / 3]), RowFile::kRowBytes), 0) << at;
            else ASSERT_TRUE(std::all_of(got, got + RowFile::kRowBytes, [](std::byte b) { return b == std::byte{0x5a}; })) << at;
        }
    }
}

TEST(ImmutableRowFileReader, SeveralCallersReadAtTheSameTime)
{
    const RowFile file;
    ImmutableRowFileReader reader(file.fd, file.path, RowFile::kFirstByte, RowFile::kRowBytes);
    file.dropFromPageCache();
    std::vector<std::vector<std::byte>> out(6);
    std::vector<std::thread> callers;
    const auto idsOf = [](std::size_t caller, std::size_t turn) { return randomRows(turn % 2 ? 48 : 6000, static_cast<unsigned>(turn * 10 + caller / 2)); }; // Two and two ask for the same.
    std::atomic<std::size_t> wrong{0};
    for (std::size_t caller = 0; caller < out.size(); ++caller)
        callers.emplace_back([&, caller] {
            for (std::size_t turn = 0; turn < 20; ++turn)
            {
                const auto ids = idsOf(caller, turn);
                out[caller].assign(ids.size() * RowFile::kRowBytes, std::byte{});
                (void)reader.read(ids, out[caller].data());
                for (std::size_t i = 0; i < ids.size(); ++i) wrong += std::memcmp(out[caller].data() + i * RowFile::kRowBytes, file.row(ids[i]), RowFile::kRowBytes) != 0;
            }
        });
    for (auto &caller : callers) caller.join();
    EXPECT_EQ(wrong, 0u);
}

TEST(ImmutableRowFileReader, AShortFileAndAFailedReadEndTheCallWithAReasonAndNothingElse)
{
    for (const std::size_t count : {48, 9000})
    {
        const RowFile file;
        std::vector<std::byte> out(count * RowFile::kRowBytes);
        const auto messageOf = [&](ImmutableRowFileReader &reader, const std::vector<std::int64_t> &ids) -> std::string {
            try { (void)reader.read(ids, out.data()); }
            catch (const std::runtime_error &error) { return error.what(); }
            return {};
        };
        ImmutableRowFileReader reader(file.fd, file.path, RowFile::kFirstByte, RowFile::kRowBytes);
        auto ids = randomRows(count, 11);
        for (auto &id : ids) id /= 2;
        ids[count / 3] = RowFile::kRows - 1; // Only this row is cut, in its middle.
        ASSERT_EQ(::ftruncate(file.fd, static_cast<off_t>(file.bytes.size() - 100)), 0);
        const auto cut = messageOf(reader, ids);
        EXPECT_NE(cut.find(file.path), std::string::npos) << cut;
        EXPECT_NE(cut.find("ends inside the row"), std::string::npos) << cut;
        ids[count / 3] = 5; // The reader serves the next batch.
        EXPECT_EQ(messageOf(reader, ids), "");
        file.expectRows(ids, out);

        const int write_only = ::open(file.path.c_str(), O_WRONLY);
        ASSERT_GE(write_only, 0);
        {
            ImmutableRowFileReader refused(write_only, file.path, RowFile::kFirstByte, RowFile::kRowBytes);
            const auto failed = messageOf(refused, ids);
            EXPECT_NE(failed.find(std::strerror(EBADF)), std::string::npos) << failed;
        }
        ::close(write_only);
    }
}

TEST(ImmutableRowFileReader, StartsAndStopsWithAndWithoutWork)
{
    const RowFile file;
    const auto ids = randomRows(3000, 5);
    for (int turn = 0; turn < 50; ++turn)
    {
        ImmutableRowFileReader reader(file.fd, file.path, RowFile::kFirstByte, RowFile::kRowBytes);
        if (turn % 2) continue;
        std::vector<std::byte> out(ids.size() * RowFile::kRowBytes);
        (void)reader.read(ids, out.data());
        file.expectRows(ids, out);
    }
}

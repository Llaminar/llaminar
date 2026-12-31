/**
 * @file Test__PhysicalPagePoolReplay.cpp
 * @brief Replay recorded unpublished page-authority inputs and ownership results.
 *
 * Traces explicitly start with an empty, zero-generation CPU pool. Expected
 * decisions/frame generations are captured from real authority executions, not
 * regenerated during ordinary replay. Pool incarnation is rebound once to the
 * new process instance; physical frame and request transitions are unchanged.
 * This does not replay native KV kernels, published views or GPU accesses.
 */
#include "planning/PhysicalPagePool.h"
#include "kernels/cpu/attention/CPUFP32PagedKVTable.h"
#include "PhysicalPagePoolTraceData.h"
#include "../../utils/PagedKVTestPools.h"
#include <gtest/gtest.h>
#include <cstdlib>
#include <bit>
#include <limits>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace llaminar2;
namespace
{
/** @brief One replay instance, using actual PMA materialization and private grant operations. */
class PrivatePageReplay
{
public:
    /** @brief Bind the trace's exact empty initial pool through the production factory. */
    explicit PrivatePageReplay(PhysicalPagePoolGeometry geometry,
        std::optional<CPUFP32PagedKVTableGeometry> table_geometry = std::nullopt)
    {
        const auto device = DeviceId::cpu();
        const auto page_bytes = PhysicalPagePool::physicalBytes(geometry, device);
        const auto table_bytes = table_geometry ? CPUFP32PagedKVTable::physicalBytes(*table_geometry, device) : 0u;
        if (table_bytes > std::numeric_limits<size_t>::max() - page_bytes)
            throw std::overflow_error("Recorded page/table BOM overflows");
        const auto bytes = page_bytes + table_bytes;
        PhysicalMemoryPlanBuilder plan;
        plan.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
            PhysicalMemoryOwner::KVCache, bytes);
        authority_ = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
        pool_ = authority_->createCPUPagePool(device, geometry, CPUStoragePlacement::local());
        if (table_geometry) table_ = CPUFP32PagedKVTable::create(authority_, device, *table_geometry);
    }
    /** @brief Execute a recorded command, returning only actual observed results. */
    std::string execute(const std::string &command)
    {
        std::istringstream input(command);
        std::string kind, name;
        input >> kind;
        std::string outcome;
        if (kind == "admit")
        {
            size_t pages;
            if (!(input >> name >> pages) || requests_.contains(name)) fail();
            auto grant = pool_->tryAdmit(pages);
            outcome = grant ? "accepted" : "refused";
            if (grant) requests_.emplace(name, std::move(*grant));
        }
        else if (kind == "assign")
        {
            if (!(input >> name) || !requests_.contains(name)) fail();
            const auto frame = requests_.at(name).assignFrame();
            outcome = std::to_string(frame.index) + ":" + std::to_string(frame.generation);
        }
        else if (kind == "pin")
        {
            std::string request;
            size_t ordinal;
            if (!(input >> name >> request >> ordinal) || pins_.contains(name) || !requests_.contains(request)) fail();
            auto &grant = requests_.at(request);
            const auto frames = grant.assignedFrames();
            if (ordinal >= frames.size()) fail();
            pins_.emplace(name, grant.pinFrame(frames[ordinal]));
            outcome = "pinned";
        }
        else if (kind == "drop-request")
        {
            if (!(input >> name) || requests_.erase(name) != 1) fail();
            outcome = "retired";
        }
        else if (kind == "drop-pin")
        {
            if (!(input >> name) || pins_.erase(name) != 1) fail();
            outcome = "released";
        }
        else if (kind == "plan")
        {
            std::string request;
            size_t ordinal, bytes; // Of the first and only section.
            if (!(input >> name >> request >> ordinal >> bytes) || plans_.contains(name) || !requests_.contains(request)) fail();
            auto &grant = requests_.at(request);
            if (ordinal >= grant.assignedFrames().size()) fail();
            auto plan = grant.prepareAppend(grant.assignedFrames()[ordinal],
                bytes / pool_->geometry().page.sections.front().row_bytes);
            outcome = plan ? "ready" : "busy";
            if (plan) plans_.emplace(name, std::move(*plan));
        }
        else if (kind == "copy")
        {
            std::string hex;
            if (!(input >> name >> hex) || !plans_.contains(name) || hex.size() % 2) fail();
            std::vector<std::byte> bytes;
            for (size_t i = 0; i < hex.size(); i += 2)
            {
                const auto digit = [](char c) -> int {
                    if (c >= '0' && c <= '9') return c - '0';
                    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                    throw std::invalid_argument("Noncanonical recorded page byte");
                };
                bytes.push_back(static_cast<std::byte>(16 * digit(hex[i]) + digit(hex[i + 1])));
            }
            plans_.at(name).copyFrom(bytes);
            outcome = "copied";
        }
        else if (kind == "commit")
        {
            std::string page;
            if (!(input >> name >> page) || !plans_.contains(name) || pages_.contains(page)) fail();
            pages_.emplace(page, plans_.at(name).commit());
            plans_.erase(name);
            outcome = "published";
        }
        else if (kind == "read")
        {
            if (!(input >> name) || !pages_.contains(name)) fail();
            const auto &page = pages_.at(name);
            std::ostringstream result;
            result << page.version() << ':';
            for (const auto byte : page.read()) result << std::hex << std::setw(2) << std::setfill('0') << std::to_integer<unsigned>(byte);
            outcome = result.str();
        }
        else if (kind == "drop-plan")
        {
            if (!(input >> name) || plans_.erase(name) != 1) fail();
            outcome = "aborted";
        }
        else if (kind == "drop-page")
        {
            if (!(input >> name) || pages_.erase(name) != 1) fail();
            outcome = "released";
        }
        else if (kind == "discard")
        {
            size_t ordinal;
            if (!(input >> name >> ordinal) || !requests_.contains(name)) fail();
            auto &grant = requests_.at(name);
            if (ordinal >= grant.assignedFrames().size()) fail();
            grant.discardFrame(grant.assignedFrames()[ordinal]);
            outcome = std::to_string(grant.remainingCommitment());
        }
        else if (kind == "remaining")
        {
            if (!(input >> name) || !requests_.contains(name)) fail();
            outcome = std::to_string(requests_.at(name).remainingCommitment());
        }
        else if (kind == "table-begin")
        {
            if (!(input >> name) || !table_ || updates_.contains(name)) fail();
            auto update = table_->tryBeginUpdate();
            outcome = update ? "ready" : "busy";
            if (update) updates_.emplace(name, std::move(*update));
        }
        else if (kind == "table-append")
        {
            std::string page; int heads, dimension;
            if (!(input >> name >> page >> heads >> dimension) || !updates_.contains(name) || !pages_.contains(page)) fail();
            updates_.at(name).append(CPUFP32KVPage(std::move(pages_.at(page)), heads, dimension));
            pages_.erase(page);
            outcome = "attached";
        }
        else if (kind == "table-commit")
        {
            std::string snapshot;
            if (!(input >> name >> snapshot) || snapshots_.contains(snapshot)) fail();
            if (updates_.contains(name))
            {
                snapshots_.emplace(snapshot, updates_.at(name).commit());
                updates_.erase(name);
            }
            else fail();
            outcome = std::to_string(snapshots_.at(snapshot).version());
        }
        else if (kind == "table-borrow")
        {
            std::string source;
            if (!(input >> name >> source) || snapshots_.contains(name) || !snapshots_.contains(source)) fail();
            auto borrow = snapshots_.at(source).tryBorrow();
            outcome = borrow ? "accepted" : "refused";
            if (borrow) snapshots_.emplace(name, std::move(*borrow));
        }
        else if (kind == "table-close")
        {
            if (!(input >> name) || !table_ || !snapshots_.contains(name)) fail();
            table_->closeBorrowers(snapshots_.at(name));
            outcome = "closed";
        }
        else if (kind == "table-read")
        {
            if (!(input >> name) || !snapshots_.contains(name)) fail();
            const auto &snapshot = snapshots_.at(name);
            const auto view = snapshot.view();
            outcome = std::to_string(snapshot.version()) + ":" + std::to_string(view.rows()) + ":" +
                std::to_string(view.key(0, 0)[0]) + ":" + std::to_string(view.value(0, 0)[0]);
        }
        else if (kind == "table-drop")
        {
            if (!(input >> name) || snapshots_.erase(name) != 1) fail();
            outcome = "retired";
        }
        else if (kind == "table-abort")
        {
            if (!(input >> name) || updates_.erase(name) != 1) fail();
            outcome = "aborted";
        }
        else if (kind == "share")
        {
            std::string page;
            if (!(input >> name >> page) || shareds_.contains(name) || !pages_.contains(page)) fail();
            // Sharing converts the private publication into one immutable shared
            // reference; the original publication remains a pin until dropped.
            shareds_.emplace(name, pages_.at(page).share());
            outcome = std::to_string(shareds_.at(name).version()) + ":" + std::to_string(shareds_.at(name).tokens());
        }
        else if (kind == "drop-shared")
        {
            if (!(input >> name) || shareds_.erase(name) != 1) fail();
            outcome = "released";
        }
        else if (kind == "borrow")
        {
            std::string source;
            if (!(input >> name >> source) || shareds_.contains(name) || !shareds_.contains(source)) fail();
            shareds_.emplace(name, shareds_.at(source).cloneForBorrow());
            outcome = std::to_string(shareds_.at(name).version()) + ":" + std::to_string(shareds_.at(name).tokens());
        }
        else if (kind == "end")
        {
            if (!requests_.empty() || !pins_.empty() || !plans_.empty() || !pages_.empty() ||
                !updates_.empty() || !snapshots_.empty() || !shareds_.empty()) fail();
            outcome = "idle";
        }
        else fail();
        std::string extra;
        if (input >> extra) fail();
        return outcome;
    }
private:
    /** @brief Reject incompatible or incomplete command grammar rather than invent state. */
    [[noreturn]] static void fail() { throw std::invalid_argument("Invalid private-page replay command/state"); }
    std::shared_ptr<PhysicalMemoryAuthority> authority_;
    std::shared_ptr<PhysicalPagePool> pool_;
    std::shared_ptr<CPUFP32PagedKVTable> table_;
    std::map<std::string, PhysicalPagePool::Grant> requests_;
    std::map<std::string, PhysicalPagePool::FramePin> pins_;
    std::map<std::string, PhysicalPagePool::AppendPlan> plans_;
    std::map<std::string, PhysicalPagePool::CommittedPage> pages_;
    std::map<std::string, CPUFP32PagedKVTable::Update> updates_;
    std::map<std::string, CPUFP32PagedKVTable::Snapshot> snapshots_;
    std::map<std::string, PhysicalPagePool::SharedPage> shareds_;
};

/** @brief Parse an explicitly versioned complete trace and compare the production authority's observations. */
void replay(std::istream &input)
{
    std::string header;
    if (!std::getline(input, header)) throw std::invalid_argument("Missing private-page trace header");
    std::istringstream geometry_line(header);
    std::string version, initial, extra;
    PhysicalPagePoolGeometry geometry;
    std::size_t frame_bytes = 0;
    if (!(geometry_line >> version >> geometry.frames >> frame_bytes >> geometry.request_records >>
        geometry.max_pages_per_request >> initial) ||
        (version != "pma-private-pages-v1" && version != "pma-private-pages-v2") || initial != "empty-zero-generations")
        throw std::invalid_argument("Incompatible private-page trace initial state");
    std::optional<CPUFP32PagedKVTableGeometry> table;
    if (version == "pma-private-pages-v2")
    {
        CPUFP32PagedKVTableGeometry parsed;
        std::string tag, state, codec;
        // The v3 header records the D4 frame descriptor capacity; a legacy
        // header without it is not compatible.
        if (!(geometry_line >> tag >> parsed.page_capacity >> parsed.bank_count >> parsed.readers_per_bank >>
            parsed.page_tokens >> parsed.frame_capacity >>
            state >> codec) || tag != "table" || state != "empty-zero-versions" ||
            codec != "fp32-le" || std::endian::native != std::endian::little)
            throw std::invalid_argument("Incompatible native table initial state or byte order");
        parsed.validate();
        table = parsed;
    }
    if (geometry_line >> extra) throw std::invalid_argument("Trailing page/table geometry");
    // The pages of a table hold K and V of one head with two FP32 coordinates, other pages single bytes.
    geometry.page = table ? test::kvPage(static_cast<int>(frame_bytes / (4 * sizeof(float))), 1, 2) : test::bytePage(frame_bytes);
    PrivatePageReplay runner(geometry, table);
    std::string line;
    bool ended = false;
    while (std::getline(input, line))
    {
        if (ended || line.empty()) throw std::invalid_argument("Trailing/empty private-page trace row");
        const auto separator = line.find(" | ");
        if (separator == std::string::npos) throw std::invalid_argument("Missing private-page trace observation");
        const auto command = line.substr(0, separator);
        const auto expected = line.substr(separator + 3);
        const auto observed = runner.execute(command);
        if (observed != expected)
            throw std::runtime_error("Private-page replay mismatch: " + command + ": expected " + expected + ", got " + observed);
        ended = command == "end";
    }
    if (!ended) throw std::invalid_argument("Incomplete private-page trace");
}
}

/** @test Recorded private growth/refusal/pin/retirement/frame-reuse outcomes replay through PMA. */
TEST(PhysicalMemoryAuthority, PagePoolRecordedUnpublishedOwnershipReplay)
{
    // Explicit diagnostic capture only. Ordinary replay never rewrites expected results.
    if (const char *record = std::getenv("LLAMINAR_RECORD_PRIVATE_PAGE_TRACE"))
    {
        std::ofstream output(record);
        ASSERT_TRUE(output.good());
        output << "pma-private-pages-v1 3 128 4 3 empty-zero-generations\n";
        PrivatePageReplay runner(test::testPool(3, test::bytePage(128), 4, 3));
        for (const std::string command : {"admit A 2", "assign A", "pin P A 0", "admit B 1", "assign B",
            "admit C 1", "drop-request A", "admit C 1", "assign C", "admit D 1", "drop-pin P",
            "admit D 1", "assign D", "drop-request B", "drop-request C", "drop-request D",
            "admit E 1", "assign E", "plan W E 0 4", "copy W 01020304", "commit W V", "read V",
            "plan busy E 0 1", "drop-page V", "plan abort E 0 4", "copy abort ffffffff", "drop-plan abort",
            "plan correct E 0 2", "copy correct 0506", "commit correct V2", "read V2", "drop-request E",
            "read V2", "drop-page V2", "admit F 1", "assign F", "plan W2 F 0 4", "copy W2 0708090a",
            "commit W2 V3", "drop-page V3", "drop-request F", "end"})
            output << command << " | " << runner.execute(command) << '\n';
        output.close();
        ASSERT_TRUE(output.good());
        std::ifstream captured(record);
        EXPECT_NO_THROW(replay(captured));
        return;
    }
    std::istringstream input(llaminar2::test::privatePageOwnershipTrace);
    EXPECT_NO_THROW(replay(input));
    std::istringstream appended(llaminar2::test::privatePageAppendTrace);
    EXPECT_NO_THROW(replay(appended));
}

/** @test Recorded sharing, borrowing and last-reference transitions replay through real owners. */
TEST(PhysicalMemoryAuthority, PagePoolRecordedSharingReplaysExactly)
{
    if (const char *record = std::getenv("LLAMINAR_RECORD_PRIVATE_SHARE_TRACE"))
    {
        std::ofstream output(record);
        ASSERT_TRUE(output.good());
        output << "pma-private-pages-v1 3 128 4 3 empty-zero-generations\n";
        PrivatePageReplay runner(test::testPool(3, test::bytePage(128), 4, 3));
        for (const std::string command : {"admit Exporter 1", "assign Exporter",
            "plan W Exporter 0 9", "copy W 010203040506070809", "commit W P0",
            "share SH0 P0", "read P0", "borrow SH1 SH0", "borrow SH2 SH1", "drop-shared SH0",
            "drop-request Exporter", "read P0", "admit Full 3", "admit Writer 2", "assign Writer", "assign Writer",
            "admit Late 1", "share SH3 P0", "drop-shared SH1", "drop-shared SH2", "drop-page P0", "admit Late 1",
            "drop-shared SH3", "admit Late 1", "assign Late", "drop-request Late", "drop-request Writer", "end"})
            output << command << " | " << runner.execute(command) << '\n';
        output.close();
        ASSERT_TRUE(output.good());
        std::ifstream captured(record);
        EXPECT_NO_THROW(replay(captured));
        return;
    }
    std::istringstream input(llaminar2::test::privatePageShareTrace);
    EXPECT_NO_THROW(replay(input));
}

/** @test Sharing replay rejects invented observations and missing terminal state. */
TEST(PhysicalMemoryAuthority, PagePoolSharingReplayRejectsAlteredObservations)
{
    for (const auto &[original, changed] : std::vector<std::pair<std::string, std::string>>{
        {"admit Full 3 | refused", "admit Full 3 | accepted"},
        {"share SH0 P0 | 1:9", "share SH0 P0 | 2:9"},
        {"borrow SH1 SH0 | 1:9", "borrow SH1 SH0 | 1:8"},
        {"end | idle\n", ""}})
    {
        std::string corrupt(llaminar2::test::privatePageShareTrace);
        const auto position = corrupt.find(original);
        ASSERT_NE(position, std::string::npos);
        corrupt.replace(position, original.size(), changed);
        std::istringstream input(corrupt);
        EXPECT_THROW(replay(input), std::exception);
    }
}

/** @test Recorded immutable table banks, late borrowers and private-frame return replay through real owners. */
TEST(PhysicalMemoryAuthority, PagePoolRecordedTableBanksReplayExactly)
{
    if (const char *record = std::getenv("LLAMINAR_RECORD_PRIVATE_TABLE_TRACE"))
    {
        std::ofstream output(record);
        ASSERT_TRUE(output.good());
        output << "pma-private-pages-v2 3 128 4 3 empty-zero-generations table 1 2 2 2 64 0 empty-zero-versions fp32-le\n";
        PrivatePageReplay runner(test::testPool(3, test::kvPage(8, 1, 2), 4, 3), CPUFP32PagedKVTableGeometry{1, 2, 2, 2, 2});
        for (const std::string command : {"admit A 2", "assign A", "plan W A 0 32",
            "copy W 0000803f00000040000030410000404100004040000080400000504100006041", "commit W P",
            "table-begin U", "table-append U P 1 2", "table-commit U S", "table-borrow B S",
            "table-begin U2", "assign A", "plan W2 A 1 32",
            "copy W2 0000a0400000c04000007041000080410000e040000000410000884100009041", "commit W2 P2",
            "table-append U2 P2 1 2", "table-commit U2 T", "table-begin Busy", "table-close S", "table-drop S",
            "table-borrow C B", "table-read B", "table-drop B", "table-begin Abort", "table-abort Abort",
            "table-begin U3", "discard A 0", "remaining A", "assign A", "plan W3 A 1 32",
            "copy W3 0000803f00000040000030410000404100004040000080400000504100006041", "commit W3 P3",
            "table-append U3 P3 1 2", "table-commit U3 New", "table-read New", "table-read T",
            "table-drop T", "table-drop New", "drop-request A", "admit Hold 1", "assign Hold",
            "pin H Hold 0", "discard Hold 0", "remaining Hold", "drop-request Hold", "admit Replace 1",
            "remaining Replace", "drop-pin H", "remaining Replace", "assign Replace", "drop-request Replace", "end"})
            output << command << " | " << runner.execute(command) << '\n';
        output.close(); ASSERT_TRUE(output.good());
        std::ifstream captured(record);
        EXPECT_NO_THROW(replay(captured));
        return;
    }
    std::istringstream input(llaminar2::test::privatePageTableTrace);
    EXPECT_NO_THROW(replay(input));
}

/** @test Table replay rejects invented version/credit observations and absent initial/terminal state. */
TEST(PhysicalMemoryAuthority, PagePoolTableReplayRejectsAlteredStateAndObservations)
{
    for (const auto &[original, changed] : std::vector<std::pair<std::string, std::string>>{
        {"table-commit U3 New | 4", "table-commit U3 New | 3"},
        {"table-borrow C B | refused", "table-borrow C B | accepted"},
        {"remaining Replace | 1", "remaining Replace | 2"},
        {"empty-zero-versions", "missing-table-state"},
        {"end | idle\n", ""}})
    {
        std::string corrupt(llaminar2::test::privatePageTableTrace);
        const auto position = corrupt.find(original);
        ASSERT_NE(position, std::string::npos);
        corrupt.replace(position, original.size(), changed);
        std::istringstream input(corrupt);
        EXPECT_THROW(replay(input), std::exception);
    }
}

/** @test Incomplete and incompatible recordings are rejected before inventing observations. */
TEST(PhysicalMemoryAuthority, PagePoolReplayRejectsIncompleteInitialState)
{
    for (const std::string trace : {"", "pma-private-pages-v2 3 128 4 3 empty-zero-generations\nend | idle\n",
        "pma-private-pages-v1 3 128 4 3 unspecified\nend | idle\n",
        "pma-private-pages-v1 3 128 4 3 empty-zero-generations\nadmit A 1 | accepted\n",
        "pma-private-pages-v1 3 128 4 3 empty-zero-generations\nend | idle\nextra\n"})
    {
        std::istringstream input(trace);
        EXPECT_THROW(replay(input), std::exception);
    }
}

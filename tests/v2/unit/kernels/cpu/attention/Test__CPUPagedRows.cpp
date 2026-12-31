/**
 * @file Test__CPUPagedRows.cpp
 * @brief Serving pages that hold rows of a model's own besides K and V.
 *
 * Every row carries a value made of its section, its number and the request
 * that wrote it. After any sequence of appends, divergences, truncations and
 * withdrawn speculations a request must read exactly the rows that a plain
 * array would hold.
 */
#include "execution/compute_stages/stages/PooledKVBlockForward.h"
#include "planning/PagedKVInstance.h"
#include "utils/PagedKVTestPools.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <random>
#include <vector>

using namespace llaminar2;

namespace
{
using Section = PhysicalPagePool::FrameSection;
constexpr int kPage = 16, kHeads = 2, kDim = 4, kWidth = kHeads * kDim, kChunk = 40;

/** @brief Two layers: K and V, one row per 4 tokens, one per 16 and one per token. */
PageFrameLayout mixedPage(bool with_kv)
{
    PageFrameLayout page{.tokens = kPage, .sections = {}};
    const auto kv = test::kvPage(kPage, kHeads, kDim).sections.front();
    for (int layer = 0; layer < 2; ++layer)
    {
        if (with_kv) page.sections.push_back(kv);
        page.sections.push_back({.row_bytes = 12, .row_tokens = 4});
        page.sections.push_back({.row_bytes = 20, .row_tokens = 16});
        page.sections.push_back({.row_bytes = 8});
    }
    return page;
}

struct Pool
{
    const DeviceId cpu = DeviceId::cpu();
    std::shared_ptr<PhysicalMemoryAuthority> authority;
    std::optional<PagedKVInstance> instance;

    explicit Pool(bool with_kv, int seats = 3, std::size_t frames = 48)
    {
        const auto count = static_cast<std::size_t>(seats);
        const PagedKVPoolBudget budget{.remaining_budget_bytes = 1u << 20, .page = mixedPage(with_kv),
            .request_records = 4 * count, .max_pages_per_request = 12};
        const PagedKVInstancePolicy policy{kPage, 8 * count, 4, 4 * count,
            PagedKVForwardWorkspacePlan{count, kChunk, with_kv ? kHeads : 0, with_kv ? kDim : 0}};
        auto plan = planPagedKVInstance({}, budget, policy, cpu);
        if (!plan) throw std::runtime_error("no plan");
        plan->pool_geometry.frames = frames;
        plan->table_geometry.frame_capacity = 2 * frames + 4;
        plan->total_bytes = PhysicalPagePool::physicalBytes(plan->pool_geometry, cpu) +
            CPUFP32PagedKVTable::physicalBytes(plan->table_geometry, cpu) +
            plan->forward_workspaces->physicalBytes(plan->pool_geometry.page, plan->table_geometry, cpu, CPUStoragePlacement::local());
        PhysicalMemoryPlanBuilder memory;
        memory.add({.world_rank = 0, .device = cpu, .total_bytes = plan->total_bytes, .admission_available_bytes = plan->total_bytes},
            PhysicalMemoryOwner::KVCache, plan->total_bytes);
        authority = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(memory.build()), 0);
        instance = PagedKVInstance::create(authority, *plan, cpu);
        if (!instance) throw std::runtime_error("no instance");
    }
    PooledKVBlockForward &seat(int index) { return instance->forwardSeat(static_cast<std::size_t>(index)); }
};

/** @brief The rows of one request as a plain array would hold them. */
struct Reference
{
    std::vector<int> tokens; ///< Every token carries the number of the write that made it.
};

/** @return What row @p row of a section holds: a value of its last token. */
std::uint32_t valueOf(const Reference &request, std::size_t section, const KVPageSection &layout, int row)
{
    const int last = row * layout.row_tokens + layout.row_tokens - 1;
    return static_cast<std::uint32_t>(request.tokens.at(static_cast<std::size_t>(last)) * 1000003 + last * 101 + static_cast<int>(section));
}

void fill(std::byte *target, std::size_t bytes, std::uint32_t value)
{
    for (std::size_t at = 0; at < bytes; at += sizeof value) std::memcpy(target + at, &value, sizeof value);
}

void expectRow(const std::byte *data, std::size_t bytes, std::uint32_t value, std::size_t section, int row)
{
    for (std::size_t at = 0; at < bytes; at += sizeof value)
    {
        std::uint32_t got;
        std::memcpy(&got, data + at, sizeof got);
        ASSERT_EQ(got, value) << "section " << section << " row " << row << " byte " << at;
    }
}

/** @brief Append rows to every section and read all rows back before they are published. */
void append(PooledKVBlockForward &seat, Reference &request, int rows, int author)
{
    ASSERT_TRUE(seat.prepare(rows));
    const int first = seat.position();
    ASSERT_EQ(static_cast<std::size_t>(first), request.tokens.size());
    request.tokens.insert(request.tokens.end(), static_cast<std::size_t>(rows), author);
    const auto &sections = seat.pageLayout().sections;
    const auto kv = test::kvPage(kPage, kHeads, kDim).sections.front();
    for (std::size_t index = 0; index < sections.size(); ++index)
    {
        const Section section{index};
        if (sections[index] == kv)
        {
            std::vector<float> keys, values;
            for (int row = 0; row < rows; ++row)
                for (int i = 0; i < kWidth; ++i)
                {
                    keys.push_back(static_cast<float>(first + row + 1000 * author + i));
                    values.push_back(-keys.back());
                }
            EXPECT_THROW(seat.openRows(section), std::logic_error) << "K and V belong to their codec";
            seat.writeLayer(section, keys, values);
            ASSERT_TRUE(seat.consumeLayer(section, [&](const CPUNativePagedKVView &view) {
                EXPECT_EQ(view.rows(), first + rows);
                for (int row = 0; row < view.rows(); ++row)
                {
                    const auto want = static_cast<float>(row + 1000 * request.tokens[static_cast<std::size_t>(row)]);
                    EXPECT_EQ(view.key(row, 0)[0], want);
                    EXPECT_EQ(view.value(row, 1)[kDim - 1], -(want + kWidth - 1));
                }
                return true;
            }));
            continue;
        }
        const auto store = seat.openRows(section);
        ASSERT_EQ(store.rows(), (first + rows) / sections[index].row_tokens);
        ASSERT_EQ(store.firstFresh(), first / sections[index].row_tokens);
        if (store.firstFresh()) EXPECT_THROW(store.fresh(store.firstFresh() - 1), std::out_of_range);
        EXPECT_THROW(store.fresh(store.rows()), std::out_of_range);
        for (int row = store.firstFresh(); row < store.rows(); ++row)
            fill(store.fresh(row), store.rowBytes(), valueOf(request, index, sections[index], row));
        for (int row = 0; row < store.rows(); ++row)
            expectRow(store(row), store.rowBytes(), valueOf(request, index, sections[index], row), index, row);
        for (int row = 0; row < store.rows(); row += store.run(row))
        {
            ASSERT_GT(store.run(row), 0);
            ASSERT_EQ(store(row) + (store.run(row) - 1) * store.rowBytes(), store(row + store.run(row) - 1));
        }
        seat.completeRows(section);
        EXPECT_THROW(seat.completeRows(section), std::logic_error);
    }
    ASSERT_TRUE(seat.ready());
}

/** @brief Every published row of a seat, read from its pages. */
void expectPublished(const PooledKVBlockForward &seat, const Reference &request)
{
    ASSERT_EQ(static_cast<std::size_t>(seat.position()), request.tokens.size());
    if (!seat.position()) return;
    const auto &sections = seat.pageLayout().sections;
    const auto kv = test::kvPage(kPage, kHeads, kDim).sections.front();
    const auto &snapshot = seat.publication().snapshot;
    for (std::size_t index = 0; index < sections.size(); ++index)
    {
        if (sections[index] == kv) continue;
        for (int row = 0; row < seat.position() / sections[index].row_tokens; ++row)
        {
            const int per_page = kPage / sections[index].row_tokens;
            const auto bytes = snapshot.pageAt(static_cast<std::size_t>(row / per_page))->storage(Section{index});
            const auto at = sections[index].offset(row % per_page);
            ASSERT_LE(at + sections[index].row_bytes, bytes.size());
            expectRow(bytes.data() + at, sections[index].row_bytes, valueOf(request, index, sections[index], row), index, row);
        }
    }
}
} // namespace

/** @test Any split of a history into steps stores the same rows, and a kernel sees them all before the commit. */
TEST(CPUPagedRows, EverySplitStoresTheSameRows)
{
    for (const bool with_kv : {true, false})
        for (const int step : {1, 3, 4, 7, 16, 17, 33, 40})
        {
            SCOPED_TRACE(::testing::Message() << with_kv << " step " << step);
            Pool pool(with_kv);
            auto &seat = pool.seat(0);
            seat.open(1);
            Reference request;
            for (int position = 0; position < 130; position += step)
            {
                ASSERT_NO_FATAL_FAILURE(append(seat, request, std::min(step, 130 - position), 1));
                seat.commit();
                ASSERT_NO_FATAL_FAILURE(expectPublished(seat, request));
            }
        }
}

/** @test Sections complete once and in order. An unfinished step publishes nothing. */
TEST(CPUPagedRows, SectionsCompleteInOrder)
{
    Pool pool(false);
    auto &seat = pool.seat(0);
    seat.open(1);
    ASSERT_TRUE(seat.prepare(5));
    const auto later = seat.openRows(Section{1});
    EXPECT_EQ(later.rows(), 0) << "five tokens complete no row of 16";
    const auto first = seat.openRows(Section{0});
    EXPECT_EQ(first.rows(), 1);
    EXPECT_THROW(seat.completeRows(Section{1}), std::logic_error);
    seat.completeRows(Section{0});
    EXPECT_THROW(seat.openRows(Section{0}), std::logic_error);
    seat.completeRows(Section{1});
    EXPECT_FALSE(seat.ready());
    EXPECT_THROW(seat.commit(), std::logic_error);
    EXPECT_THROW(seat.openRows(Section{6}), std::logic_error);
    seat.cancel();
    EXPECT_EQ(seat.position(), 0);
    EXPECT_EQ(pool.instance->pool().unprotectedFrames(), pool.instance->pool().geometry().frames);
}

/** @test Random appends, partial commits, divergences, truncations and withdrawn speculations of three
 * requests that share pages leave each of them with exactly its own rows. */
TEST(CPUPagedRows, SharedAndWithdrawnRowsNeverMix)
{
    for (const bool with_kv : {true, false})
        for (unsigned seed = 0; seed < 40; ++seed)
        {
            SCOPED_TRACE(::testing::Message() << with_kv << " seed " << seed);
            std::mt19937 random(seed);
            const auto pick = [&](int low, int high) { return std::uniform_int_distribution<int>(low, high)(random); };
            Pool pool(with_kv, 3, 40);
            std::map<int, Reference> requests;
            std::uint64_t id = 1;
            int author = 1;
            for (int event = 0; event < 60; ++event)
            {
                const int slot = pick(0, 2);
                auto &seat = pool.seat(slot);
                if (!requests.contains(slot))
                {
                    seat.open(id++);
                    requests[slot] = {};
                    const int source = pick(0, 2);
                    if (source == slot || !requests.contains(source) || requests[source].tokens.empty()) continue;
                    const int rows = pick(1, static_cast<int>(requests[source].tokens.size()));
                    ASSERT_TRUE(seat.attachPrefix(pool.seat(source), rows));
                    requests[slot].tokens.assign(requests[source].tokens.begin(), requests[source].tokens.begin() + rows);
                }
                else if (const int action = pick(0, 9); action == 0 || requests[slot].tokens.size() > 130)
                {
                    seat.clear();
                    requests.erase(slot);
                    continue;
                }
                else if (action == 1)
                {
                    const int rows = pick(0, seat.position());
                    ASSERT_TRUE(seat.truncate(rows));
                    requests[slot].tokens.resize(static_cast<std::size_t>(rows));
                }
                else if (action == 2)
                {
                    auto kept = requests[slot];
                    auto scope = seat.speculate();
                    ASSERT_TRUE(scope);
                    for (int step = pick(1, 3); step-- > 0;)
                    {
                        ASSERT_NO_FATAL_FAILURE(append(seat, requests[slot], pick(1, 9), author++));
                        seat.commit();
                    }
                    scope->close();
                    requests[slot] = std::move(kept);
                }
                else
                {
                    const int rows = pick(1, action < 6 ? 5 : kChunk), before = seat.position();
                    ASSERT_NO_FATAL_FAILURE(append(seat, requests[slot], rows, author++));
                    const int visible = action % 2 ? rows : pick(0, rows);
                    seat.commit(visible);
                    requests[slot].tokens.resize(static_cast<std::size_t>(before + visible));
                }
                for (const auto &[other, request] : requests)
                    ASSERT_NO_FATAL_FAILURE(expectPublished(pool.seat(other), request)) << "slot " << other;
            }
            for (int slot = 0; slot < 3; ++slot) pool.seat(slot).clear();
            EXPECT_EQ(pool.instance->pool().unprotectedFrames(), 40u);
        }
}

/** @test The bytes of a kept prefix restore every section, whole pages and a partly used last one. */
TEST(CPUPagedRows, ExportedPagesRestoreEverySection)
{
    for (const int rows : {3, 16, 37, 48, 63, 64})
    {
        SCOPED_TRACE(rows);
        Pool pool(true);
        auto &source = pool.seat(0);
        source.open(1);
        Reference request;
        for (int left = rows; left > 0; left -= kChunk)
        {
            ASSERT_NO_FATAL_FAILURE(append(source, request, std::min(left, kChunk), 3));
            source.commit();
        }
        auto kept = source.retainResidentPrefix(rows);
        ASSERT_TRUE(kept);
        std::vector<std::vector<std::byte>> stored;
        for (std::size_t page = 0; page < kept->framePages(); ++page)
        {
            const int live = std::min(kPage, rows - static_cast<int>(page) * kPage);
            auto &bytes = stored.emplace_back();
            const auto pieces = kept->pageBytes(page, live);
            if (live == kPage) EXPECT_EQ(pieces.size(), 1u) << "a full page is one span";
            for (const auto piece : pieces)
            {
                EXPECT_FALSE(piece.empty()) << "a section without complete rows has no piece";
                bytes.insert(bytes.end(), piece.begin(), piece.end());
            }
            EXPECT_EQ(bytes.size(), source.pageBytes(live));
        }
        kept.reset();
        source.clear();

        auto import = pool.seat(1).importResident(nullptr, rows);
        ASSERT_TRUE(import);
        for (std::size_t page = 0; page < stored.size(); ++page)
        {
            auto from = std::span<const std::byte>(stored[page]);
            for (const auto target : import->pageTarget(page))
            {
                EXPECT_FALSE(target.empty());
                std::copy_n(from.begin(), target.size(), target.begin());
                from = from.subspan(target.size());
            }
            EXPECT_TRUE(from.empty());
        }
        const auto restored = import->commit();
        ASSERT_TRUE(restored);
        auto &seat = pool.seat(1);
        seat.open(2);
        ASSERT_TRUE(seat.attachPrefix(*restored, rows));
        ASSERT_NO_FATAL_FAILURE(expectPublished(seat, request));
        ASSERT_NO_FATAL_FAILURE(append(seat, request, 21, 4));
        seat.commit();
        ASSERT_NO_FATAL_FAILURE(expectPublished(seat, request));
    }
}

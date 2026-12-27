/**
 * @file Test__PooledPrefixStore.cpp
 * @brief The slot file of the pooled prefix cache: sharing, quota, restart, crashes and I/O failures.
 *
 * The test binary replaces the disk calls of the worker. That lets a test record
 * the exact order in which bytes become durable, fail any single call, or hold
 * the worker at a known point.
 */
#include <gtest/gtest.h>

#include "execution/prefix_cache/PooledPrefixStore.h"
#include "utils/PrefixDiskHooks.h"

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace llaminar2;
using namespace llaminar2::test;

namespace
{
constexpr std::size_t kPage = 6000; ///< Occupies one slot of 8192 bytes.
constexpr std::size_t kSlot = 8192;
constexpr std::size_t kFixed = 4096 + 1024 * 512; ///< Header and entry table.

struct TempDir
{
    std::string path;
    TempDir()
    {
        char pattern[] = "/tmp/llaminar-prefix-store-XXXXXX";
        path = ::mkdtemp(pattern);
    }
    ~TempDir()
    {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

std::vector<std::byte> content(std::size_t bytes, int seed)
{
    std::vector<std::byte> out(bytes);
    for (std::size_t i = 0; i < bytes; ++i) out[i] = static_cast<std::byte>((i * 31 + static_cast<std::size_t>(seed) * 97 + i / 251) & 255);
    return out;
}

/** @brief One prompt with its bytes in memory, written and read through the real store. */
struct Prompt
{
    std::vector<std::int32_t> tokens;
    std::vector<std::vector<std::byte>> pages;
    std::vector<std::byte> terminal;
    std::vector<std::pair<int, std::vector<std::byte>>> states;
    RetentionIntent intent;
    std::uint64_t used = 0;
};

Prompt makePrompt(int seed, int pages, bool rich = true)
{
    Prompt prompt;
    for (int i = 0; i < pages * 4 - 1; ++i) prompt.tokens.push_back(1000 * seed + i);
    for (int page = 0; page < pages; ++page) prompt.pages.push_back(content(page + 1 < pages ? kPage : 777, 10 * seed + page));
    if (rich)
    {
        prompt.terminal = content(130, seed + 500);
        prompt.states = {{2, content(3 * kSlot - 5, seed + 700)}, {pages * 4 - 1, content(3 * kSlot - 5, seed + 800)}};
    }
    prompt.used = static_cast<std::uint64_t>(seed);
    return prompt;
}

struct Store
{
    std::unique_ptr<PooledPrefixStore> store;
    std::atomic<int> wakeups{0};

    explicit Store(const std::string &directory, std::size_t slots = 40, std::uint64_t producer = 7, std::uint64_t layout = 9)
    {
        store = std::make_unique<PooledPrefixStore>(PooledPrefixStore::Config{
            .directory = directory, .quota = kFixed + slots * kSlot, .page_bytes = kPage,
            .producer = producer, .layout = layout, .wakeup = [this] { ++wakeups; }, .look_interval = {}});
    }
    PooledPrefixStore *operator->() const { return store.get(); }

    /** @brief Queue a write. @p shared is a visible prompt that already has the leading pages. */
    std::optional<std::uint32_t> save(const Prompt &prompt, std::string *error, std::optional<std::uint32_t> shared = {},
        int shared_pages = 0)
    {
        auto memory = std::make_shared<Prompt>(prompt);
        std::vector<PooledPrefixStore::Write> writes;
        const auto put = [&](const std::vector<std::byte> &bytes) -> StoredExtentRef {
            auto extent = store->allocate(bytes.size());
            if (!extent) return {};
            // Three pieces, one of them across a slot boundary, as real pages arrive.
            const std::span<const std::byte> all(bytes);
            const auto a = bytes.size() / 5, b = bytes.size() / 2;
            writes.push_back({extent, {all.first(a), all.subspan(a, b - a), all.subspan(b)}});
            return extent;
        };
        StoredPrompt parts;
        parts.tokens = memory->tokens;
        parts.intent = memory->intent;
        parts.used_seconds = memory->used;
        for (int page = 0; page < static_cast<int>(memory->pages.size()); ++page)
            parts.pages.push_back(page < shared_pages ? store->prompt(*shared).pages[page] : put(memory->pages[page]));
        if (!memory->terminal.empty()) parts.terminal = put(memory->terminal);
        for (const auto &[tokens, state] : memory->states) parts.checkpoints.push_back({tokens, put(state)});
        return store->write(std::move(writes), std::move(parts), [memory, error](const PooledPrefixStore::Outcome &outcome) { if (error) *error = outcome.error; });
    }
    void finish()
    {
        while (store->busy())
        {
            store->wait();
            (void)store->poll();
        }
    }
    /** @brief Look at the other files and wait for the result. */
    void look()
    {
        store->lookAround();
        while (store->looking())
        {
            (void)store->poll();
            std::this_thread::yield();
        }
    }
    std::uint32_t saveNow(const Prompt &prompt, std::optional<std::uint32_t> shared = {}, int shared_pages = 0)
    {
        std::string error = "not finished";
        const auto entry = save(prompt, &error, shared, shared_pages);
        EXPECT_TRUE(entry) << "no room";
        finish();
        EXPECT_EQ(error, "");
        return entry.value_or(0);
    }
    /** @brief Read every part back. @return Empty when each byte equals the original. */
    std::string verify(const Prompt &prompt, std::uint32_t entry)
    {
        return verify(prompt, store->prompt(entry), nullptr);
    }
    /** @return As above; "gone" when the server that owns @p shared removed it. */
    std::string verify(const Prompt &prompt, const StoredPrompt &parts, const SharedPromptRef &shared)
    {
        std::vector<std::pair<StoredExtentRef, std::vector<std::byte>>> all;
        for (std::size_t page = 0; page < prompt.pages.size(); ++page) all.emplace_back(parts.pages.at(page), prompt.pages[page]);
        if (!prompt.terminal.empty()) all.emplace_back(parts.terminal, prompt.terminal);
        for (std::size_t i = 0; i < prompt.states.size(); ++i)
        {
            if (parts.checkpoints.at(i).tokens != prompt.states[i].first) return "boundary differs";
            all.emplace_back(parts.checkpoints[i].state, prompt.states[i].second);
        }
        for (const auto &[extent, expected] : all)
        {
            if (!extent || extent->bytes != expected.size()) return "extent size differs";
            auto got = std::make_shared<std::vector<std::byte>>(expected.size());
            std::string error = "not finished";
            const std::span<std::byte> whole(*got);
            const auto cut = std::min<std::size_t>(1, whole.size());
            store->read({{extent, {whole.first(cut), whole.subspan(cut)}}}, shared,
                [got, &error](const auto &outcome) { error = outcome.gone ? "gone" : outcome.error; });
            finish();
            if (!error.empty()) return error;
            if (*got != expected) return "bytes differ";
        }
        return {};
    }
};

void flip(const std::string &path, std::uint64_t offset)
{
    std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
    file.seekg(static_cast<std::streamoff>(offset));
    const char old = static_cast<char>(file.get());
    file.seekp(static_cast<std::streamoff>(offset));
    file.put(static_cast<char>(old ^ 16));
    ASSERT_TRUE(file.good());
}
} // namespace

/** @test Bytes survive the trip through the file, prompts share the slots of a
 * common page, and removing one prompt frees exactly what no other one reads. */
TEST(PooledPrefixStore, RoundTripsAndSharesPages)
{
    TempDir dir;
    Store store(dir.path);
    ASSERT_EQ(store->slots(), 40u);
    const auto first = makePrompt(1, 3);
    const auto a = store.saveNow(first);
    EXPECT_GT(store.wakeups, 0);
    // Three pages, the logits, two states of three slots and the manifest.
    EXPECT_EQ(store->freeSlots(), 40u - 11u);
    EXPECT_EQ(store.verify(first, a), "");

    auto second = makePrompt(1, 4, /*rich=*/false);
    second.pages[0] = first.pages[0];
    second.pages[1] = first.pages[1];
    const auto b = store.saveNow(second, a, 2);
    EXPECT_EQ(store->freeSlots(), 40u - 11u - 3u) << "two new pages and a manifest";
    EXPECT_EQ(store.verify(second, b), "");

    const std::uint32_t both[] = {a, b};
    EXPECT_EQ(store->slotsFreedBy(std::span(both).first(1)), 9u);
    EXPECT_EQ(store->slotsFreedBy(std::span(both).last(1)), 3u);
    EXPECT_EQ(store->slotsFreedBy(both), 14u);
    store->erase(a);
    EXPECT_EQ(store->freeSlots(), 40u - 5u) << "the second prompt keeps the two shared pages";
    EXPECT_EQ(store.verify(second, b), "");
    store->erase(b);
    EXPECT_EQ(store->freeSlots(), 40u);
}

/** @test The digest is XXH64, whatever pieces the bytes arrive in. */
TEST(PooledPrefixStore, DigestIsXXH64)
{
    TempDir dir;
    Store store(dir.path);
    for (const auto &[text, digest] : std::map<std::string, std::uint64_t>{
             {"a", 0xD24EC4F1A98C6E5BULL}, {"abc", 0x44BC2CF5AD770999ULL},
             {"Nobody inspects the spammish repetition", 0xFBCEA83C8A378BF1ULL}})
    {
        auto prompt = makePrompt(3, 1, false);
        prompt.pages[0].assign(reinterpret_cast<const std::byte *>(text.data()), reinterpret_cast<const std::byte *>(text.data()) + text.size());
        EXPECT_EQ(store->prompt(store.saveNow(prompt)).pages[0]->digest, digest) << text;
    }
}

/** @test The file can never outgrow the quota. Content that does not fit is
 * refused before anything is written, and a budget too small for one page is
 * refused at startup. */
TEST(PooledPrefixStore, QuotaIsExact)
{
    TempDir dir;
    {
        Store store(dir.path, /*slots=*/5);
        EXPECT_FALSE(store->allocate(5 * kSlot + 1));
        const auto four = makePrompt(1, 4, false), three = makePrompt(2, 3, false);
        {
            // Five pages leave no slot for the manifest. Nothing is accepted.
            auto five = makePrompt(3, 5, false);
            EXPECT_FALSE(store.save(five, nullptr));
            EXPECT_FALSE(store->busy());
            EXPECT_EQ(store->freeSlots(), 5u);
        }
        const auto a = store.saveNow(four); // Four pages and a manifest fill it.
        EXPECT_EQ(store->freeSlots(), 0u);
        EXPECT_FALSE(store->allocate(1));
        store->erase(a);
        const auto b = store.saveNow(three);
        EXPECT_EQ(store.verify(three, b), "");
        store->erase(b);
        EXPECT_EQ(store.verify(four, store.saveNow(four)), "");
        EXPECT_LE(std::filesystem::file_size(store->path()), kFixed + 5 * kSlot);
        EXPECT_EQ(store->usedBytes(), 5 * kSlot);
    }
    EXPECT_EQ(PooledPrefixStore::slotCount(kFixed + 2 * kSlot, kPage), 2u);
    EXPECT_EQ(PooledPrefixStore::slotCount(kFixed + 2 * kSlot - 1, kPage), 0u);
    EXPECT_THROW(Store(dir.path, 1), std::invalid_argument);
    EXPECT_THROW(Store("/proc/no-such-place"), std::invalid_argument);
    EXPECT_THROW(Store(""), std::invalid_argument);
}

/** @test A restarted server finds its prompts again, least recently used first,
 * with their priority and the use that renewed it. */
TEST(PooledPrefixStore, RestartFindsPrompts)
{
    TempDir dir;
    auto old = makePrompt(1, 3), young = makePrompt(2, 2);
    old.intent = {RetentionClass::HalfHour, 30 * 60};
    old.used = 100;
    young.used = 50;
    std::string path;
    {
        Store store(dir.path);
        path = store->path();
        const auto a = store.saveNow(old), b = store.saveNow(young);
        auto shared = makePrompt(1, 3);
        shared.tokens.back() += 1;
        shared.used = 70;
        (void)store.saveNow(shared, a, 2);
        store->touch(b, {RetentionClass::TieredDay, 24 * 60 * 60}, 300);
    }
    const auto size = std::filesystem::file_size(path);
    {
        Store store(dir.path);
        auto found = store->takeFound();
        ASSERT_EQ(found.size(), 3u);
        const auto &first = store->prompt(found[0].entry), &second = store->prompt(found[1].entry),
                   &third = store->prompt(found[2].entry);
        EXPECT_EQ(first.used_seconds, 70u);
        EXPECT_EQ(second.used_seconds, 100u);
        EXPECT_EQ(second.intent.cls, RetentionClass::HalfHour);
        EXPECT_EQ(third.used_seconds, 300u);
        EXPECT_EQ(third.intent.cls, RetentionClass::TieredDay);
        EXPECT_EQ(first.pages[1], second.pages[1]) << "the shared page is one extent again";
        EXPECT_EQ(found[1].tokens, old.tokens);
        EXPECT_EQ(found[2].tokens, young.tokens);
        EXPECT_EQ(store.verify(old, found[1].entry), "");
        EXPECT_EQ(store.verify(young, found[2].entry), "");
        const auto free = store->freeSlots();
        store->erase(found[2].entry);
        EXPECT_EQ(store->freeSlots(), free + 10);
        EXPECT_EQ(std::filesystem::file_size(path), size);
    }
    {
        Store store(dir.path);
        EXPECT_EQ(store->takeFound().size(), 2u) << "a removal is durable";
    }
    {
        // Bytes of another program or layout are never read. The file starts empty.
        Store store(dir.path, 40, /*producer=*/8);
        EXPECT_TRUE(store->takeFound().empty());
        EXPECT_EQ(store->freeSlots(), 40u);
        (void)store.saveNow(young);
    }
    EXPECT_TRUE(Store(dir.path, 40, 8, /*layout=*/10)->takeFound().empty());
}

/** @test A last page that ends before its first complete row has no bytes. A restarted server and a neighbour still find its prompt. */
TEST(PooledPrefixStore, APromptWhoseLastPageHasNoBytesIsFoundAgain)
{
    TempDir dir;
    auto prompt = makePrompt(1, 3);
    prompt.pages.back().clear();
    {
        Store store(dir.path);
        EXPECT_EQ(store.verify(prompt, store.saveNow(prompt)), "");
        Store neighbour(dir.path);
        const auto shared = neighbour->shared();
        ASSERT_EQ(shared.size(), 1u);
        EXPECT_EQ(neighbour.verify(prompt, shared[0]->parts, shared[0]), "");
    }
    Store store(dir.path);
    const auto found = store->takeFound();
    ASSERT_EQ(found.size(), 1u);
    EXPECT_EQ(store.verify(prompt, found[0].entry), "");
    store->erase(found[0].entry);
    EXPECT_EQ(store->freeSlots(), 40u);
}

/** @test A program without an identity is refused with both remedies, before it touches the directory or the files in it. */
TEST(PooledPrefixStore, AProgramWithoutIdentityIsRefusedAndLeavesEveryFile)
{
    TempDir dir;
    const auto prompt = makePrompt(1, 3);
    std::string path;
    {
        Store store(dir.path);
        path = store->path();
        (void)store.saveNow(prompt);
    }
    const auto unused = dir.path + "/unused";
    for (const auto &directory : {dir.path, unused})
        try
        {
            Store store(directory, 40, /*producer=*/0);
            ADD_FAILURE() << "accepted";
        }
        catch (const std::invalid_argument &refusal)
        {
            const std::string why = refusal.what();
            EXPECT_NE(why.find("--build-id"), std::string::npos) << why;
            EXPECT_NE(why.find("--prefix-cache-storage ram"), std::string::npos) << why;
        }
    EXPECT_FALSE(std::filesystem::exists(unused));
    ASSERT_TRUE(std::filesystem::exists(path));
    Store store(dir.path);
    const auto found = store->takeFound();
    ASSERT_EQ(found.size(), 1u);
    EXPECT_EQ(store.verify(prompt, found[0].entry), "");
}

/** @test The file of another program goes when nobody uses it, and stays while its server runs. */
TEST(PooledPrefixStore, TheFileOfAnotherProgramGoesOnlyWhenNobodyUsesIt)
{
    TempDir dir;
    std::string path;
    {
        Store other(dir.path, 40, /*producer=*/8);
        path = other->path();
        (void)other.saveNow(makePrompt(1, 3));
        Store store(dir.path);
        EXPECT_NE(store->path(), path);
        EXPECT_TRUE(store->takeFound().empty());
        EXPECT_TRUE(std::filesystem::exists(path)) << "in use";
    }
    EXPECT_EQ(Store(dir.path, 40, /*producer=*/9)->takeFound().size(), 0u);
    EXPECT_TRUE(Store(dir.path, 40, /*producer=*/8)->takeFound().empty()) << "removed by the program before";
}

/** @test The installed core has an identity, it is stable, and the arithmetic of a GPU is part of it. */
TEST(PooledPrefixStore, TheInstalledProgramHasAnIdentity)
{
    const auto identity = prefixProducerIdentity();
    EXPECT_NE(identity, 0u) << "the linker wrote no build ID into the module of the core";
    EXPECT_EQ(prefixProducerIdentity(), identity);
    EXPECT_NE(prefixProducerIdentity(1), identity);
    EXPECT_NE(prefixProducerIdentity(1), prefixProducerIdentity(2));
    TempDir dir;
    const auto prompt = makePrompt(1, 3);
    { Store store(dir.path, 40, identity); (void)store.saveNow(prompt); }
    EXPECT_EQ(Store(dir.path, 40, identity)->takeFound().size(), 1u) << "a second start finds the prompt of the first";
}

/** @test A changed budget keeps every prompt that still fits in the file. */
TEST(PooledPrefixStore, RestartWithAnotherQuota)
{
    TempDir dir;
    const auto low = makePrompt(1, 2, false), high = makePrompt(2, 2, false);
    std::string path;
    {
        Store store(dir.path, 12);
        path = store->path();
        (void)store.saveNow(low);  // Slots 0 to 2.
        (void)store.saveNow(high); // Slots 3 to 5.
    }
    {
        Store store(dir.path, 5);
        auto found = store->takeFound();
        ASSERT_EQ(found.size(), 1u);
        EXPECT_EQ(found[0].tokens, low.tokens);
        EXPECT_EQ(store.verify(low, found[0].entry), "");
        EXPECT_EQ(store->freeSlots(), 2u);
        EXPECT_LE(std::filesystem::file_size(path), kFixed + 5 * kSlot);
    }
    Store store(dir.path, 100);
    EXPECT_EQ(store->takeFound().size(), 1u);
    EXPECT_EQ(store->freeSlots(), 97u);
}

/** @test Damage is reported by the read that meets it, or hides the prompt at
 * the next start. It is never returned as content. */
TEST(PooledPrefixStore, DamageIsNeverReturnedAsContent)
{
    TempDir dir;
    const auto prompt = makePrompt(1, 2), other = makePrompt(2, 1);
    {
        Store store(dir.path);
        const auto saved = store.saveNow(prompt);
        (void)store.saveNow(other);
        const auto page = store->offsetOf(store->prompt(saved).pages[1]->slots[0]) + 700;
        flip(store->path(), page);
        const auto error = store.verify(prompt, saved);
        EXPECT_NE(error.find("does not match its digest"), std::string::npos) << error;
        flip(store->path(), page);
        EXPECT_EQ(store.verify(prompt, saved), "");
        // The manifest follows the content of the first prompt.
        flip(store->path(), store->offsetOf(9) + 40);
    }
    {
        Store store(dir.path);
        auto found = store->takeFound();
        ASSERT_EQ(found.size(), 1u);
        EXPECT_EQ(found[0].tokens, other.tokens);
        EXPECT_EQ(store.verify(other, found[0].entry), "");
        EXPECT_EQ(store->freeSlots(), 40u - 9u) << "the slots of the damaged prompt are free, once";
        flip(store->path(), 4096 + found[0].entry * 512 + 100);
    }
    {
        Store store(dir.path);
        EXPECT_TRUE(store->takeFound().empty());
        EXPECT_EQ(store->freeSlots(), 40u);
        (void)store.saveNow(other);
    }
    std::filesystem::resize_file(dir.path + "/prefixes.kv", kFixed + 1); // Lost tail.
    EXPECT_TRUE(Store(dir.path)->takeFound().empty());
}

/** @test Running servers write their own files and read each other's prompts. The
 * owner alone decides how long a prompt exists: when it removes one that another
 * server still wants to read, that is not an error, and damage still is. */
TEST(PooledPrefixStore, ServersReadEachOthersPrompts)
{
    TempDir dir;
    Store first(dir.path);
    const auto early = makePrompt(1, 2);
    const auto entry = first.saveNow(early);
    Store second(dir.path);
    EXPECT_NE(second->path(), first->path());
    EXPECT_TRUE(second->takeFound().empty());
    ASSERT_EQ(second->shared().size(), 1u) << "known from the start";
    const auto late = makePrompt(3, 3);
    (void)first.saveNow(late);
    (void)second.saveNow(makePrompt(2, 2));
    const auto revision = second->sharedRevision();
    second.look();
    EXPECT_NE(second->sharedRevision(), revision);
    ASSERT_EQ(second->shared().size(), 2u);
    EXPECT_EQ(second->shared()[0]->tokens, late.tokens) << "most recently used first";
    EXPECT_EQ(second->shared()[1]->tokens, early.tokens);
    const auto seen = second->shared()[1];
    EXPECT_EQ(second.verify(early, seen->parts, seen), "");
    EXPECT_EQ(second.verify(late, second->shared()[0]->parts, second->shared()[0]), "");
    second.look();
    EXPECT_EQ(second->shared()[1], seen) << "nothing changed, nothing was read again";

    const auto page = first->offsetOf(first->prompt(entry).pages[0]->slots[0]) + 5;
    flip(first->path(), page);
    EXPECT_NE(second.verify(early, seen->parts, seen).find("damaged"), std::string::npos);
    flip(first->path(), page);
    // The owner removes the prompt and uses its slots for another one.
    first->erase(entry);
    (void)first.saveNow(makePrompt(4, 2));
    EXPECT_EQ(second.verify(early, seen->parts, seen), "gone");
    second.look();
    ASSERT_EQ(second->shared().size(), 2u);
    EXPECT_EQ(second->shared()[0]->tokens, makePrompt(4, 2).tokens);
    // Its own file never lists anything of the neighbour.
    EXPECT_EQ(second->freeSlots(), 40u - 10u);
}

/** @test The next server of the same kind continues a stopped server's file, the last
 * used one first. Until then the running servers read it, it counts against their
 * quota, and it goes before any prompt of theirs when they need its space. */
TEST(PooledPrefixStore, AbandonedFilesAreContinuedOrGivenUp)
{
    TempDir dir;
    const auto older = makePrompt(1, 2, false), newer = makePrompt(2, 2, false);
    std::string first_path, second_path;
    {
        Store first(dir.path, 100), second(dir.path, 100);
        first_path = first->path();
        second_path = second->path();
        (void)first.saveNow(older);
        (void)second.saveNow(newer);
        first.look();
        EXPECT_FALSE(first->dropAbandonedFile()) << "its server is running";
        EXPECT_EQ(first->freeSlots(), 97u);
    }
    Store store(dir.path, 100);
    EXPECT_EQ(store->path(), second_path);
    const auto found = store->takeFound();
    ASSERT_EQ(found.size(), 1u);
    EXPECT_EQ(found[0].tokens, newer.tokens);
    ASSERT_EQ(store->shared().size(), 1u);
    EXPECT_EQ(store.verify(older, store->shared()[0]->parts, store->shared()[0]), "");
    const auto slots = [&](const std::string &path) { return (std::filesystem::file_size(path) + kSlot - 1) / kSlot; };
    const auto abandoned = slots(first_path);
    EXPECT_EQ(store->freeSlots(), 97u - abandoned);
    {
        // The other server has looked at the file and reads it. It is free all the same.
        Store next(dir.path, 100);
        EXPECT_EQ(next->path(), first_path);
        ASSERT_EQ(next->takeFound().size(), 1u);
        store.look();
        EXPECT_EQ(store->shared().size(), 1u);
        EXPECT_FALSE(store->dropAbandonedFile());
        EXPECT_EQ(store->freeSlots(), 97u) << "the file has a server that pays for it";
    }
    store.look();
    const auto reading = store->shared().at(0);
    EXPECT_EQ(store->freeSlots(), 97u - abandoned);
    EXPECT_FALSE(store->allocate((97 - abandoned) * kSlot + 1));
    ASSERT_TRUE(store->dropAbandonedFile());
    EXPECT_TRUE(store->shared().empty());
    EXPECT_EQ(store->freeSlots(), 97u);
    const auto large = makePrompt(3, 60, false);
    EXPECT_EQ(store.verify(large, store.saveNow(large)), "");
    EXPECT_FALSE(std::filesystem::exists(first_path));
    EXPECT_EQ(store.verify(older, reading->parts, reading), "gone") << "no descriptor may keep the space";
    EXPECT_FALSE(store->dropAbandonedFile());

    // The file of another program is never read, but its space counts as well.
    std::string foreign;
    const auto free = store->freeSlots();
    {
        Store neighbour(dir.path, 100, /*producer=*/8);
        foreign = neighbour->path();
        EXPECT_TRUE(neighbour->takeFound().empty());
        EXPECT_TRUE(neighbour->shared().empty());
        (void)neighbour.saveNow(older);
        store.look();
        EXPECT_TRUE(store->shared().empty());
        EXPECT_EQ(store->freeSlots(), free);
    }
    store.look();
    EXPECT_TRUE(store->shared().empty());
    EXPECT_EQ(store->freeSlots(), free - std::min(free, slots(foreign)));
    ASSERT_TRUE(store->dropAbandonedFile());
    (void)store.saveNow(makePrompt(4, 2, false));
    EXPECT_FALSE(std::filesystem::exists(foreign));
}

/** @test Only the most recent prompts of another file are listed. The next ones follow
 * when those leave. */
TEST(PooledPrefixStore, ListsTheMostRecentPromptsOfAnotherFile)
{
    TempDir dir;
    Store first(dir.path, 900), second(dir.path, 900);
    std::vector<std::uint32_t> entries;
    for (int i = 0; i < 260; ++i) entries.push_back(first.saveNow(makePrompt(i, 1, false)));
    second.look();
    ASSERT_EQ(second->shared().size(), 256u);
    EXPECT_EQ(second->shared().front()->parts.used_seconds, 259u);
    EXPECT_EQ(second->shared().back()->parts.used_seconds, 4u);
    first->erase(entries[100]);
    first->erase(entries[200]);
    (void)first.saveNow(makePrompt(1000, 1, false)); // Runs after the removals.
    second.look();
    ASSERT_EQ(second->shared().size(), 256u);
    EXPECT_EQ(second->shared().back()->parts.used_seconds, 3u);
}

/** @test Space that is set aside for running requests is not free for prompts. What a
 * request writes there needs no entry, returns with its last reference, and means
 * nothing to the next server. */
TEST(PooledPrefixStore, ReservedSlotsAreForRunningRequests)
{
    TempDir dir;
    {
        Store store(dir.path, 6);
        EXPECT_FALSE(store->reserve(7));
        ASSERT_TRUE(store->reserve(4));
        EXPECT_EQ(store->freeSlots(), 2u);
        EXPECT_FALSE(store->allocate(3 * kSlot));
        EXPECT_FALSE(store->allocate(5 * kSlot, /*reserved=*/true));
        const auto page = content(kPage, 5);
        auto extent = store->allocate(kPage, /*reserved=*/true);
        ASSERT_TRUE(extent);
        EXPECT_EQ(store->reserved(), 3u);
        EXPECT_EQ(store->freeSlots(), 2u);
        std::string error = "not finished";
        store->write({{extent, {std::span(page).first(100), std::span(page).subspan(100)}}},
            [&](const auto &outcome) { error = outcome.error; });
        store.finish();
        EXPECT_EQ(error, "");
        Prompt whole;
        whole.pages.push_back(page);
        StoredPrompt parts;
        parts.pages.push_back(extent);
        EXPECT_EQ(store.verify(whole, parts, nullptr), "");
        flip(store->path(), store->offsetOf(extent->slots[0]) + 99);
        EXPECT_NE(store.verify(whole, parts, nullptr).find("damaged"), std::string::npos);
        parts.pages.clear();
        extent.reset();
        EXPECT_EQ(store->freeSlots(), 3u);
        const auto prompt = store.saveNow(makePrompt(1, 2, false)); // Three slots with its manifest.
        EXPECT_EQ(store->reservable({}), 3u);
        EXPECT_EQ(store->reservable(std::span(&prompt, 1)), 6u);
        EXPECT_FALSE(store->reserve(4)) << "nothing leaves by itself";
        store->erase(prompt);
        EXPECT_TRUE(store->reserve(6));
        // This one is still there when the server stops.
        auto left = store->allocate(kPage, /*reserved=*/true);
        store->write({{left, {std::span(page)}}}, [](const auto &) {});
        store.finish();
    }
    Store next(dir.path, 6);
    EXPECT_TRUE(next->takeFound().empty());
    EXPECT_EQ(next->freeSlots(), 6u);
}

/**
 * @test A crash at any point leaves complete prompts only.
 *
 * Records every write and sync of a sequence that adds, removes, replaces and
 * touches prompts in a file with no spare slots. Then, for every point in that
 * sequence, builds file images a crash can leave: everything synced so far plus
 * none, all, any one, or all but any one of the writes after the last sync. Each
 * prompt a new server finds in any image must read back exactly as it was written.
 */
TEST(PooledPrefixStore, CrashAtAnyPointLeavesCompletePromptsOnly)
{
    struct Operation
    {
        std::vector<std::byte> bytes; ///< Empty for a sync.
        std::uint64_t offset = 0;
    };
    TempDir dir;
    std::vector<Operation> log;
    const auto a = makePrompt(1, 2, false), b = makePrompt(2, 2), c = makePrompt(3, 3, false), d = makePrompt(4, 2);
    std::vector<std::byte> start;
    const std::size_t slots = 3 + 10 + 4; // Exactly a, b and c.
    {
        Store store(dir.path, slots);
        std::ifstream file(store->path(), std::ios::binary);
        std::vector<char> initial((std::istreambuf_iterator<char>(file)), {});
        start.assign(reinterpret_cast<std::byte *>(initial.data()), reinterpret_cast<std::byte *>(initial.data()) + initial.size());
        std::mutex mutex;
        const ScopedPrefixDiskHooks hooks(
            [&](std::span<const std::byte> bytes, std::uint64_t offset) {
                std::lock_guard lock(mutex);
                log.push_back({{bytes.begin(), bytes.end()}, offset});
                return 0;
            },
            {},
            [&] {
                std::lock_guard lock(mutex);
                log.push_back({});
                return 0;
            });
        const auto first = store.saveNow(a), second = store.saveNow(b), third = store.saveNow(c);
        ASSERT_EQ(store->freeSlots(), 0u);
        store->touch(third, {RetentionClass::HalfDay, 12 * 60 * 60}, 900);
        store->erase(second);
        const auto fourth = store.saveNow(d); // Reuses the slots of b.
        ASSERT_EQ(store->freeSlots(), 0u);
        store->erase(first);
        store->erase(fourth);
        (void)store.saveNow(b);
        (void)store.saveNow(a);
    }
    const std::map<std::int32_t, const Prompt *> written{{a.tokens[0], &a}, {b.tokens[0], &b}, {c.tokens[0], &c}, {d.tokens[0], &d}};
    ASSERT_GT(log.size(), 40u);
    const auto apply = [](std::vector<std::byte> &image, const Operation &operation) {
        if (image.size() < operation.offset + operation.bytes.size()) image.resize(operation.offset + operation.bytes.size());
        std::copy(operation.bytes.begin(), operation.bytes.end(), image.begin() + static_cast<std::ptrdiff_t>(operation.offset));
    };
    TempDir crash;
    std::size_t images = 0, complete = 0;
    const auto check = [&](const std::vector<std::byte> &image, std::size_t point) {
        ++images;
        {
            std::ofstream file(crash.path + "/prefixes.kv", std::ios::binary | std::ios::trunc);
            file.write(reinterpret_cast<const char *>(image.data()), static_cast<std::streamsize>(image.size()));
        }
        Store store(crash.path, slots);
        for (const auto &[entry, tokens] : store->takeFound())
        {
            ASSERT_TRUE(written.contains(tokens.at(0))) << "operation " << point;
            const auto &original = *written.at(tokens[0]);
            ASSERT_EQ(tokens, original.tokens) << "operation " << point;
            ASSERT_EQ(store.verify(original, entry), "") << "operation " << point;
            ++complete;
        }
    };
    auto durable = start;
    std::vector<std::size_t> pending;
    for (std::size_t point = 0; point < log.size(); ++point)
    {
        if (!log[point].bytes.empty())
        {
            // The writes since the last sync have arrived in order, up to here.
            pending.push_back(point);
            auto image = durable;
            for (const auto index : pending) apply(image, log[index]);
            ASSERT_NO_FATAL_FAILURE(check(image, point));
            continue;
        }
        // Without a sync between them, they arrive in any order.
        for (const auto index : pending)
        {
            auto one = durable, others = durable;
            apply(one, log[index]);
            for (const auto other : pending)
                if (other != index) apply(others, log[other]);
            ASSERT_NO_FATAL_FAILURE(check(one, point));
            ASSERT_NO_FATAL_FAILURE(check(others, point));
        }
        for (const auto index : pending) apply(durable, log[index]);
        pending.clear();
        ASSERT_NO_FATAL_FAILURE(check(durable, point));
    }
    EXPECT_GT(images, 200u);
    EXPECT_GT(complete, images / 2) << "the images must contain prompts for the check to mean anything";
}

/** @test Whichever write or sync fails, the prompt is not published, its space
 * returns, and the store keeps working. */
TEST(PooledPrefixStore, FailedWriteLeavesNothingBehind)
{
    const auto kept = makePrompt(1, 2), lost = makePrompt(2, 3);
    std::size_t calls = 0;
    for (std::size_t fail = 0; fail <= calls; ++fail)
    {
        SCOPED_TRACE(fail);
        TempDir dir;
        {
            Store store(dir.path);
            const auto first = store.saveNow(kept);
            const auto free = store->freeSlots();
            std::atomic<std::size_t> call{0};
            const auto inject = [&](int error) { return ++call == fail ? error : 0; };
            const ScopedPrefixDiskHooks hooks([&](auto, auto) { return inject(ENOSPC); }, {}, [&] { return inject(EIO); });
            std::string error = "not finished";
            ASSERT_TRUE(store.save(lost, &error));
            store.finish();
            if (!fail)
            {
                calls = call; // The first round counts the calls of a write that succeeds.
                EXPECT_EQ(error, "");
                continue;
            }
            EXPECT_NE(error.find(store->path()), std::string::npos) << error;
            EXPECT_EQ(store->freeSlots(), free);
            ScopedPrefixDiskHooks::clear();
            EXPECT_EQ(store.verify(kept, first), "");
            EXPECT_EQ(store.verify(makePrompt(3, 2), store.saveNow(makePrompt(3, 2))), "");
        }
        Store store(dir.path);
        auto found = store->takeFound();
        ASSERT_EQ(found.size(), 2u);
        EXPECT_EQ(found[0].tokens, kept.tokens);
        EXPECT_EQ(found[1].tokens, makePrompt(3, 2).tokens);
    }
    EXPECT_GT(calls, 10u);
}

/** @test A request that waits for its prompt does not wait for the writes that
 * other prompts have queued. poll() never blocks while the disk is busy. */
TEST(PooledPrefixStore, ReadsOvertakeQueuedWrites)
{
    TempDir dir;
    Store store(dir.path, 60);
    const auto prompt = makePrompt(1, 2);
    const auto saved = store.saveNow(prompt);
    DiskGate gate;
    const ScopedPrefixDiskHooks hooks([&](auto, auto) { return gate.pass(); }, {}, {});
    std::string first = "queued", second = "queued";
    std::vector<int> order;
    ASSERT_TRUE(store.save(makePrompt(2, 2), &first));
    gate.reached();
    ASSERT_TRUE(store.save(makePrompt(3, 2), &second));
    auto page = std::make_shared<std::vector<std::byte>>(kPage);
    store->read({{store->prompt(saved).pages[0], {std::span<std::byte>(*page)}}}, nullptr, [&, page](const auto &outcome) {
        EXPECT_TRUE(outcome.ok()) << outcome.error;
        EXPECT_EQ(*page, prompt.pages[0]);
        EXPECT_EQ(first, "");
        order.push_back(second == "queued" ? 1 : 2);
    });
    EXPECT_EQ(store->poll(), 0u);
    EXPECT_FALSE(store->ready());
    EXPECT_TRUE(store->busy());
    gate.open();
    store.finish();
    EXPECT_EQ(second, "");
    EXPECT_EQ(order, std::vector<int>{1}) << "the read ran before the second write";
}

/** @test Erasing a prompt while it is being read neither reuses its slots nor
 * loses its bytes. */
TEST(PooledPrefixStore, ErasedPromptKeepsItsSlotsWhileARequestReadsIt)
{
    TempDir dir;
    Store store(dir.path, 12);
    const auto prompt = makePrompt(1, 2, false);
    const auto entry = store.saveNow(prompt);
    auto page = std::make_shared<std::vector<std::byte>>(kPage);
    std::string error = "not finished";
    store->read({{store->prompt(entry).pages[0], {std::span<std::byte>(*page)}}}, nullptr,
        [&error, page](const auto &outcome) { error = outcome.error; });
    store->erase(entry);
    EXPECT_EQ(store->freeSlots(), 11u);
    (void)store.saveNow(makePrompt(2, 8, false));
    EXPECT_EQ(error, "");
    EXPECT_EQ(*page, prompt.pages[0]);
    EXPECT_EQ(store->freeSlots(), 3u);
}

/** @test Work accepted before the store closes is durable afterwards. */
TEST(PooledPrefixStore, ClosingFinishesAcceptedWork)
{
    TempDir dir;
    const auto prompt = makePrompt(1, 3);
    bool handled = false;
    {
        Store store(dir.path);
        ASSERT_TRUE(store.save(prompt, nullptr));
        store->read({}, nullptr, [&](const auto &) { handled = true; });
    }
    EXPECT_FALSE(handled) << "a handler runs only in poll()";
    Store store(dir.path);
    auto found = store->takeFound();
    ASSERT_EQ(found.size(), 1u);
    EXPECT_EQ(found[0].tokens, prompt.tokens);
    EXPECT_EQ(store.verify(prompt, found[0].entry), "");
}

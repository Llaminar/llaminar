/**
 * @file GPUServingPooledTier.cpp
 * @brief Pages of a GPU in the prefix cache of a CPU pool.
 */
#include "execution/serving/GPUServingPooledTier.h"

#include "execution/prefix_cache/RetentionOwner.h"
#include "execution/serving/GPUServingSession.h"
#include "execution/serving/ServingBatch.h"
#include "planning/PagedKVInstance.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace llaminar2
{
namespace
{
using Room = PooledPrefixCache::Room;

/**
 * @brief Walk the sections of a device page together with the pieces of the same page in RAM.
 * @param copy Gets a place in the device page, one in a piece, and a number of bytes.
 */
template <class Pieces, class Copy> void eachSection(const GPUServingPages &layout, std::uint32_t rows, const Pieces &pieces, Copy copy)
{
    auto piece = pieces.begin();
    std::size_t used = 0;
    for (const auto &section : layout.sections)
        for (std::size_t done = 0, bytes = section.lead_bytes + std::size_t(rows / section.row_tokens) * section.row_bytes; done < bytes;)
        {
            if (piece == pieces.end()) throw std::logic_error("A page in RAM is smaller than the same page of the device");
            const std::size_t part = std::min(bytes - done, piece->size() - used);
            copy(section.offset + done, piece->data() + used, part);
            done += part;
            if ((used += part) == piece->size()) { ++piece; used = 0; }
        }
    if (piece != pieces.end()) throw std::logic_error("A page in RAM is larger than the same page of the device");
}
} // namespace

bool CollectedSeatState::copySeat(int seat, std::span<float> image) const noexcept
{
    if (seat < 0 || seat >= seats_ || image.size() != floats_ || collected.size() != image.size_bytes()) return false;
    std::memcpy(image.data(), collected.data(), collected.size());
    return true;
}

GPUServingPooledTier::GPUServingPooledTier(PagedKVInstance &instance, GPUServingPages pages, std::uint32_t page_rows, int seats, std::size_t prompts, PooledPrefixCache::Clock clock)
    : histories_(instance, nullptr), layout_(std::move(pages)), page_rows_(page_rows),
      cache_(histories_, prompts, std::move(clock)), slots_(static_cast<std::size_t>(seats))
{
}
GPUServingPooledTier::~GPUServingPooledTier()
{
    for (auto &slot : slots_) unpin(slot);
}
void GPUServingPooledTier::bindRecurrent(std::size_t bytes, std::vector<std::uint64_t> identity, std::size_t images, std::shared_ptr<PhysicalMemoryAuthority> authority)
{
    // A slot can have the state it started with and the one it leaves with.
    if (images < 2 * slots_.size()) throw std::invalid_argument("the lower tier needs two recurrent states for each seat");
    state_ = std::make_unique<CollectedSeatState>(static_cast<int>(slots_.size()), bytes, std::move(identity));
    cache_.bindRecurrent(*state_, images, DeviceId::cpu(), std::move(authority));
}

void GPUServingPooledTier::unpin(Slot &slot)
{
    if (slot.source) cache_.unpin(std::exchange(slot.source, 0u));
}

IServingLowerTier::Opening GPUServingPooledTier::open(int seat, const ServingBatchRequest &request, Found &found, std::string &error)
{
    close(seat);
    auto &slot = slots_.at(static_cast<std::size_t>(seat));
    const auto intent = RetentionClassMap::forValue(request.prompt_cache_retention, &error);
    if (!intent) return Opening::Refused;
    slot.content.tokens = request.prefixKey();
    slot.content.intent = *intent;
    slot.content.used_seconds = cache_.now();
    return resume(seat, found, error);
}

IServingLowerTier::Opening GPUServingPooledTier::resume(int seat, Found &found, std::string &error)
{
    auto &slot = slots_.at(static_cast<std::size_t>(seat));
    found = {};
    cache_.lookAround();
    if (slot.load)
    {
        if (!slot.load->finished) return Opening::Waiting;
        const auto load = std::exchange(slot.load, nullptr);
        slot.from_disk |= !load->gone;
        if (!load->error.empty())
        {
            error = load->error;
            unpin(slot);
            return Opening::Refused;
        }
    }
    const std::span<const std::int32_t> prompt(slot.content.tokens);
    PrefixMatch best;
    PooledPrefixCache::Entry *entry = nullptr;
    for (bool resident_only = false;; resident_only = true)
    {
        entry = cache_.find(prompt, best, resident_only);
        if (!best.rows || cache_.resident(*entry, best)) break;
        // At least a part of the best prefix is on disk.
        const auto previous = std::exchange(slot.source, entry->id);
        cache_.pin(*entry);
        if (previous) cache_.unpin(previous);
        auto room = Room::Ready;
        if (!entry->load)
        {
            room = cache_.makeRoom(cache_.missingPages(*entry, best));
            if (room == Room::Ready) room = cache_.imageRoom(*entry, best);
        }
        if (room == Room::Ready && (slot.load = cache_.load(*entry, best))) return Opening::Waiting;
        unpin(slot);
        if (room != Room::None) return Opening::Waiting;
        // RAM is full of what running requests need. Use what is there and compute the rest.
    }
    if (best.rows)
    {
        slot.pages = entry->ram;
        slot.rows = static_cast<std::uint32_t>(best.rows);
        // Only the state that the request starts with: every other one would be kept from the prompts that need room.
        for (const auto &checkpoint : entry->content.checkpoints)
            if (checkpoint.tokens == static_cast<int>(slot.rows) && checkpoint.image)
                slot.content.checkpoints.push_back({checkpoint.tokens, slot.image = checkpoint.image, false});
        if (best.exact) slot.content.terminal = entry->content.terminal;
        cache_.use(*entry, slot.content.used_seconds, slot.content.intent);
        found = {slot.rows, best.exact, slot.from_disk ? "disk" : "ram"};
    }
    unpin(slot);
    cache_.publishOccupancy();
    return Opening::Ready;
}

bool GPUServingPooledTier::read(int seat, std::uint32_t first, std::uint32_t rows, ServingPageBuffer &to, bool image, bool logits, std::string &error)
{
    const auto &slot = slots_.at(static_cast<std::size_t>(seat));
    if (!slot.pages || first % page_rows_ || first + rows > slot.rows || (image && !slot.image) || (logits && !slot.content.terminal))
    {
        error = "the lower tier has lost rows of a request";
        return false;
    }
    for (std::uint32_t page = 0; page * page_rows_ < rows; ++page)
    {
        const std::uint32_t in_page = std::min(page_rows_, rows - page * page_rows_), end = first + page * page_rows_ + in_page;
        auto device = to.page(page);
        eachSection(layout_, in_page, slot.pages->pageBytes(first / page_rows_ + page, histories_.prefixRows(static_cast<int>(end))),
            [&](std::size_t at, const std::byte *from, std::size_t bytes) { std::memcpy(device.data() + at, from, bytes); });
    }
    if (image)
    {
        const auto bytes = cache_.recurrent()->bytes(slot.image);
        std::memcpy(to.image.data(), bytes.data(), std::min(bytes.size(), to.image.size()));
    }
    if (logits) std::ranges::copy(cache_.terminalRow(slot.content.terminal).logits, to.logits.begin());
    return true;
}

bool GPUServingPooledTier::write(int seat, std::uint32_t first, std::uint32_t rows, const ServingPageBuffer &from, std::string &error)
{
    auto &slot = slots_.at(static_cast<std::size_t>(seat));
    if (first % page_rows_ || first > slot.rows) throw std::logic_error("Rows of a request reach the lower tier in order");
    std::shared_ptr<const PooledPages> head;
    if (first)
        if (auto whole = slot.pages->firstPages(first / page_rows_)) head = std::make_shared<const PooledPages>(std::move(*whole));
    if (first && !head) { error = "the lower tier has lost rows of a request"; return false; }
    // The page behind them is written anew, so its old copy can go.
    slot.pages = head;
    slot.rows = first;
    slot.image.reset();
    const std::size_t frames = (rows + page_rows_ - 1u) / page_rows_;
    Room room;
    while ((room = cache_.makeRoom(frames)) == Room::Waiting)
    {
        cache_.wait();
        (void)cache_.poll();
    }
    auto import = room == Room::Ready ? histories_.import(head, histories_.prefixRows(static_cast<int>(first + rows))) : std::nullopt;
    if (!import) { error = "the RAM of the prefix cache has no room for " + std::to_string(frames) + " pages of a running request"; return false; }
    for (std::uint32_t page = 0; page * page_rows_ < rows; ++page)
    {
        const auto device = from.page(page);
        eachSection(layout_, std::min(page_rows_, rows - page * page_rows_), import->pageTarget(first / page_rows_ + page),
            [&](std::size_t at, std::byte *to, std::size_t bytes) { std::memcpy(to, device.data() + at, bytes); });
    }
    auto pages = import->commit();
    if (!pages) { error = "pages of a request could not be stored in RAM"; return false; }
    slot.pages = std::make_shared<const PooledPages>(std::move(*pages));
    slot.rows = first + rows;
    return true;
}

void GPUServingPooledTier::writeState(int seat, std::span<const std::uint8_t> image)
{
    auto &slot = slots_.at(static_cast<std::size_t>(seat));
    slot.image.reset();
    if (slot.rows > slot.content.tokens.size()) slot.content.checkpoints.clear();
    PrefixContent own; // Any idle prompt gives up its image for a request that runs.
    own.tokens.resize(slot.rows + 1u);
    state_->collected = image;
    while (!cache_.capture(own, static_cast<int>(slot.rows), seat))
    {
        // Prompts that are being written hold their states until then.
        if (cache_.busy())
        {
            cache_.wait();
            (void)cache_.poll();
            continue;
        }
        // When every image belongs to running seats, drop this seat's own earlier prompt
        // boundary (optional cache content) so the seat's latest committed state fits.
        auto &known = slot.content.checkpoints;
        if (!known.empty() && known.front().tokens < static_cast<int>(slot.rows))
        {
            known.erase(known.begin());
            continue;
        }
        throw std::runtime_error("the lower tier has no room for the recurrent state of a request");
    }
    slot.image = own.checkpoints.front().image;
    if (slot.rows > slot.content.tokens.size()) return;
    auto &known = slot.content.checkpoints;
    const auto at = std::ranges::lower_bound(known, static_cast<int>(slot.rows), {}, &PrefixContent::Checkpoint::tokens);
    if (at != known.end() && at->tokens == static_cast<int>(slot.rows)) at->image = slot.image;
    else known.insert(at, {static_cast<int>(slot.rows), slot.image, false});
}
void GPUServingPooledTier::writeLogits(int seat, std::span<const float> logits)
{
    auto &slot = slots_.at(static_cast<std::size_t>(seat));
    if (cache_.terminalEnabled() && slot.rows == slot.content.tokens.size() && !slot.content.terminal) slot.content.terminal = cache_.keepTerminal({logits, {}});
}
void GPUServingPooledTier::publish(int seat)
{
    auto &slot = slots_.at(static_cast<std::size_t>(seat));
    // Rows behind the prompt belong to a request that was suspended; the cache keeps prompts only.
    const auto prompt = static_cast<std::uint32_t>(slot.content.tokens.size());
    if (slot.pages && slot.rows <= prompt && cache_.reserve(slots_.size())) cache_.retain(slot.content, slot.pages);
    // The device has these rows. While it does, the cache alone decides how long they stay in RAM.
    slot.pages.reset();
    slot.image.reset();
    slot.content.checkpoints.clear();
    slot.rows = 0u;
    cache_.publishOccupancy();
}
void GPUServingPooledTier::close(int seat)
{
    auto &slot = slots_.at(static_cast<std::size_t>(seat));
    unpin(slot);
    slot = {};
    cache_.publishOccupancy();
}
} // namespace llaminar2

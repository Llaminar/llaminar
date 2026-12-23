/**
 * @file PhysicalPagePool.cpp
 * @brief Materialize exact PMA page roots and convert fungible growth into private frames.
 *
 * Refusal precedes mutation. All arrays are bounded and materialized at setup;
 * assignment and rollback allocate nothing. No frame is published to a native
 * consumer in this initial slice, so rollback cannot race a submitted reader.
 */
#include "PhysicalPagePool.h"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace llaminar2
{
namespace
{
/** @brief Issue immutable setup identity; failed construction never recycles an incarnation. */
std::uint64_t issuePoolIdentity()
{
    static std::atomic<std::uint64_t> next{1};
    auto value = next.load(std::memory_order_relaxed);
    for (;;)
    {
        if (value == std::numeric_limits<std::uint64_t>::max())
            throw std::overflow_error("Physical page pool identity exhausted");
        if (next.compare_exchange_weak(value, value + 1, std::memory_order_relaxed))
            return value;
    }
}
}

void PageFrameLayout::validate() const
{
    if (tokens <= 0 || sections.empty())
        throw std::invalid_argument("A page frame requires tokens and at least one section");
    std::size_t left = std::numeric_limits<std::size_t>::max();
    for (const auto &section : sections)
    {
        if (!section.row_bytes || section.row_tokens <= 0 || tokens % section.row_tokens)
            throw std::invalid_argument("A page frame requires whole rows in every section");
        if (section.lead_bytes > left ||
            section.row_bytes > (left - section.lead_bytes) / static_cast<std::size_t>(section.rows(tokens)))
            throw std::overflow_error("Page frame size overflows");
        left -= section.bytes(tokens);
    }
}

void PhysicalPagePoolGeometry::validate() const
{
    if (!frames || !request_records || !max_pages_per_request || max_pages_per_request > frames)
        throw std::invalid_argument("Page pool requires positive exact geometry within frame capacity");
    page.validate();
    if (frames > std::numeric_limits<std::size_t>::max() / page.bytes() ||
        request_records > std::numeric_limits<std::size_t>::max() / max_pages_per_request)
        throw std::overflow_error("Page pool physical or table geometry overflows");
}

namespace
{
/** @return Offset of every section in a frame of this layout. */
std::vector<std::size_t> sectionOffsets(const PageFrameLayout &page)
{
    std::vector<std::size_t> offsets;
    std::size_t at = 0;
    for (const auto &section : page.sections)
    {
        offsets.push_back(at);
        at += section.bytes(page.tokens);
    }
    return offsets;
}
}

std::size_t PhysicalPagePool::physicalBytes(PhysicalPagePoolGeometry g, DeviceId device, CPUStoragePlacement p)
{
    g.validate();
    std::size_t result = 0;
    const auto add = [&](std::size_t bytes) {
        if (bytes > std::numeric_limits<std::size_t>::max() - result)
            throw std::overflow_error("Page pool physical BOM overflows");
        result += bytes;
    };
    add(CPUStorageRoot<std::byte>(g.frames * g.page.bytes(), PhysicalMemoryOwner::KVCache, device, p).physicalBytes());
    add(CPUStorageRoot<Frame>(g.frames, PhysicalMemoryOwner::KVCache, device, p).physicalBytes());
    add(CPUStorageRoot<Request>(g.request_records, PhysicalMemoryOwner::KVCache, device, p).physicalBytes());
    add(CPUStorageRoot<FrameHandle>(g.request_records * g.max_pages_per_request, PhysicalMemoryOwner::KVCache, device, p).physicalBytes());
    return result;
}

PhysicalPagePool::PhysicalPagePool(std::shared_ptr<PhysicalMemoryAuthority> authority, DeviceId device,
    PhysicalPagePoolGeometry geometry, CPUStoragePlacement placement, std::uint64_t pool_identity)
    : authority_(authority), pool_identity_(pool_identity), geometry_(std::move(geometry)),
      frame_bytes_(geometry_.page.bytes()), section_offsets_(sectionOffsets(geometry_.page))
{
    (void)physicalBytes(geometry_, device, placement);
    backing_ = CPUStorageRoot<std::byte>(geometry_.frames * frame_bytes_,
        PhysicalMemoryOwner::KVCache, device, placement).allocate(authority);
    frames_ = CPUStorageRoot<Frame>(geometry_.frames, PhysicalMemoryOwner::KVCache, device, placement).allocate(authority);
    requests_ = CPUStorageRoot<Request>(geometry_.request_records, PhysicalMemoryOwner::KVCache, device, placement).allocate(authority);
    request_frames_ = CPUStorageRoot<FrameHandle>(geometry_.request_records * geometry_.max_pages_per_request,
        PhysicalMemoryOwner::KVCache, device, placement).allocate(authority);
}

std::shared_ptr<PhysicalPagePool> PhysicalMemoryAuthority::createCPUPagePool(DeviceId device,
    PhysicalPagePoolGeometry geometry, const CPUStoragePlacement &placement)
{
    if (!device.is_cpu() || !contains(device))
        throw std::invalid_argument("CPU page pool requires an original admitted local CPU allocator");
    return std::shared_ptr<PhysicalPagePool>(new PhysicalPagePool(shared_from_this(), device, geometry, placement, issuePoolIdentity()));
}

std::optional<PhysicalPagePool::Grant> PhysicalPagePool::tryAdmit(std::size_t pages)
{
    if (!pages || pages > geometry_.max_pages_per_request)
        throw std::invalid_argument("Page commitment is outside the declared per-request bound");
    if (pages > geometry_.frames - protected_pages_)
        return std::nullopt;
    for (std::size_t i = 0; i < requests_.size(); ++i)
    {
        auto &request = requests_[i];
        if (request.live) continue;
        if (request.generation == std::numeric_limits<std::uint64_t>::max())
            throw std::overflow_error("Page grant generation exhausted");
        // Acquire retained ownership before mutating the request record.
        auto self = shared_from_this();
        ++request.generation;
        request.remaining = pages;
        request.assigned = 0;
        request.live = true;
        protected_pages_ += pages;
        return Grant(std::move(self), i, request.generation);
    }
    return std::nullopt;
}

const PhysicalPagePool::Request &PhysicalPagePool::require(const Grant &grant) const
{
    if (grant.pool_.get() != this || grant.record_ >= requests_.size())
        throw std::logic_error("Page grant belongs to another authority");
    const auto &request = requests_[grant.record_];
    if (!request.live || request.generation != grant.generation_)
        throw std::logic_error("Page grant is stale or retired");
    return request;
}

PhysicalPagePool::FrameHandle PhysicalPagePool::assign(const Grant &grant)
{
    const auto &original = require(grant);
    if (!original.remaining)
        throw std::logic_error("Page assignment exceeds the protected completion commitment");
    for (std::size_t i = 0; i < frames_.size(); ++i)
    {
        auto &frame = frames_[i];
        if (!assignable(frame)) continue;
        if (frame.generation == std::numeric_limits<std::uint64_t>::max())
            throw std::overflow_error("Physical page incarnation exhausted");
        auto &request = requests_[grant.record_];
        ++frame.generation;
        frame.record = grant.record_;
        frame.request_generation = grant.generation_;
        frame.return_commitment = false;
        frame.valid_tokens = 0;
        frame.committed_version = 0;
        frame.readers_closed = false;
        frame.owned = true;
        frame.shared = false;
        frame.shared_references = 0;
        const FrameHandle handle{pool_identity_, i, frame.generation};
        request_frames_[grant.record_ * geometry_.max_pages_per_request + request.assigned] = handle;
        ++request.assigned;
        --request.remaining;
        return handle;
    }
    throw std::logic_error("Protected page growth has no free physical frame");
}

void PhysicalPagePool::release(const Grant &grant) noexcept
{
    try
    {
        const auto &request = require(grant);
        for (const auto &handle : grant.assignedFrames())
        {
            auto &frame = frames_[handle.index];
            if (handle.pool_identity != pool_identity_ || (!frame.owned && !frame.shared) ||
                frame.record != grant.record_ || frame.request_generation != grant.generation_ || frame.generation != handle.generation)
                std::terminate();
            if (frame.shared) continue; // Shared frames retire only with their last shared reference.
            if (frame.pins)
                frame.retiring = true;
            else
            {
                frame.owned = false;
                --protected_pages_;
            }
        }
        protected_pages_ -= request.remaining;
        requests_[grant.record_].live = false;
    }
    catch (...) { std::terminate(); }
}

PhysicalPagePool::FramePin PhysicalPagePool::pin(const Grant &grant, FrameHandle handle)
{
    (void)require(grant);
    if (handle.pool_identity != pool_identity_ || handle.index >= frames_.size())
        throw std::logic_error("Private frame pin belongs to a foreign pool");
    auto &frame = frames_[handle.index];
    if (!frame.owned || frame.retiring || frame.writer || frame.record != grant.record_ ||
        frame.request_generation != grant.generation_ || frame.generation != handle.generation)
        throw std::logic_error("Private frame pin is stale, retiring or owned by another request");
    if (frame.pins == std::numeric_limits<std::size_t>::max())
        throw std::overflow_error("Private frame pin count exhausted");
    auto self = shared_from_this();
    ++frame.pins;
    return FramePin(std::move(self), handle);
}

void PhysicalPagePool::unpin(FrameHandle handle) noexcept
{
    if (handle.pool_identity != pool_identity_ || handle.index >= frames_.size())
        std::terminate();
    auto &frame = frames_[handle.index];
    // A finally retiring shared frame is neither owned nor shared while its
    // last publication pin remains; identity and pin count still authenticate.
    if (frame.generation != handle.generation || !frame.pins ||
        (frame.retiring ? false : (!frame.owned && !frame.shared)))
        std::terminate();
    --frame.pins;
    if (!frame.pins && frame.retiring && frame.owned) reclaim(frame);
    else if (!frame.pins && frame.retiring && !frame.owned && !frame.shared)
    {
        if (!protected_pages_) std::terminate();
        --protected_pages_; // Final shared-frame retirement after the last pin drops.
        frame.retiring = false;
    }
}

void PhysicalPagePool::reclaim(Frame &frame) noexcept
{
    if (!frame.owned || frame.shared || !frame.retiring || frame.pins || frame.writer || !protected_pages_)
        std::terminate();
    auto &original = requests_[frame.record];
    if (frame.return_commitment && original.live && original.generation == frame.request_generation)
    {
        if (original.remaining >= geometry_.max_pages_per_request) std::terminate();
        ++original.remaining; // Occupied -> unconverted promise: protected_pages_ is unchanged.
    }
    else
        --protected_pages_; // The original request retired; no later incarnation receives its promise.
    frame.owned = false;
    frame.retiring = false;
    frame.return_commitment = false;
}

void PhysicalPagePool::discard(const Grant &grant, FrameHandle handle)
{
    (void)require(grant);
    auto &frame = requireFrame(handle);
    if (frame.shared)
        throw std::logic_error("Page discard cannot retire a shared immutable frame");
    if (frame.record != grant.record_ || frame.request_generation != grant.generation_ || frame.retiring || frame.writer)
        throw std::logic_error("Page discard lacks its original private request owner");
    auto &request = requests_[grant.record_];
    const size_t base = grant.record_ * geometry_.max_pages_per_request;
    size_t ordinal = 0;
    while (ordinal < request.assigned && request_frames_[base + ordinal] != handle) ++ordinal;
    if (ordinal == request.assigned) throw std::logic_error("Page discard has no original frame grant");
    // Remove only allocation ownership metadata. A versioned native KV table
    // separately owns logical order and its readers still pin the old referent.
    for (size_t next = ordinal + 1; next < request.assigned; ++next)
        request_frames_[base + next - 1] = request_frames_[base + next];
    --request.assigned;
    frame.retiring = true;
    frame.return_commitment = true;
    frame.readers_closed = true;
    if (!frame.pins) reclaim(frame);
}

PhysicalPagePool::Frame &PhysicalPagePool::requireFrame(FrameHandle handle)
{
    // A retained pin keeps this incarnation alive even after its grant or
    // the last shared reference retires. Each operation separately checks
    // the read, publication or write authority it requires.
    if (handle.pool_identity != pool_identity_ || handle.index >= frames_.size())
        throw std::logic_error("Page access has a foreign pool or frame");
    auto &frame = frames_[handle.index];
    const bool readable = frame.owned || frame.shared ||
        (frame.retiring && frame.pins != 0);
    if (!readable || frame.generation != handle.generation)
        throw std::logic_error("Page access has a stale frame incarnation");
    return frame;
}

std::span<std::byte> PhysicalPagePool::extent(FrameHandle frame, FrameSection section, int first, int end)
{
    if (section.index >= section_offsets_.size())
        throw std::out_of_range("Physical frame section is outside the admitted layout");
    const auto &layout = geometry_.page.sections[section.index];
    auto *data = backing_.data() + frame.index * frame_bytes_ + section_offsets_[section.index];
    return {data + layout.bytes(first), layout.bytes(end) - layout.bytes(first)};
}

void PhysicalPagePool::skipEmpty(WriteFrontier &frontier, int first, int end) const noexcept
{
    const auto &sections = geometry_.page.sections;
    while (frontier.section < sections.size() &&
           sections[frontier.section].bytes(first) == sections[frontier.section].bytes(end))
        ++frontier.section;
}

void PhysicalPagePool::copyFragment(WriteFrontier &frontier, FrameHandle frame, FrameSection section, int first,
    int end, std::span<const std::byte> source)
{
    if (section.index != frontier.section || section.index >= section_offsets_.size() || !source.data() || source.empty())
        throw std::logic_error("Page write fragment does not match the next original section");
    const auto target = extent(frame, section, first, end);
    if (source.size() > target.size() - frontier.copied)
        throw std::logic_error("Page write fragment exceeds its original section extent");
    if (aliases(frontier, frame, first, end, source))
        throw std::invalid_argument("Page write source aliases its exclusive destination");
    std::memcpy(target.data() + frontier.copied, source.data(), source.size());
    frontier.copied += source.size();
    if (frontier.copied != target.size()) return;
    frontier = {.section = frontier.section + 1};
    skipEmpty(frontier, first, end);
}

bool PhysicalPagePool::aliases(const WriteFrontier &frontier, FrameHandle frame, int first, int end,
    std::span<const std::byte> source)
{
    // Alias checks refer to the write extent of the next section; a later
    // section can consume a finished, disjoint one of this same frame.
    const auto window = extent(frame, FrameSection{frontier.section}, first, end);
    const auto target = reinterpret_cast<std::uintptr_t>(window.data());
    const auto input = reinterpret_cast<std::uintptr_t>(source.data());
    if (source.empty()) return false;
    return input <= target ? target - input < source.size() : input - target < window.size();
}

PhysicalPagePool::Frame &PhysicalPagePool::requireWriter(FrameHandle handle, std::uint64_t version)
{
    auto &frame = requireFrame(handle);
    if (!frame.writer || frame.retiring || frame.next_content_version != version)
        throw std::logic_error("Physical frame write ownership was revoked or reused");
    return frame;
}

PhysicalPagePool::StagedSection PhysicalPagePool::borrowStagedSection(FrameHandle handle,
    std::uint64_t version, FrameSection section, int tokens)
{
    auto &frame = requireWriter(handle, version);
    const std::span<const std::byte> bytes = extent(handle, section, 0, tokens);
    if (frame.pins == std::numeric_limits<std::size_t>::max())
        throw std::overflow_error("Physical frame staged section pin count exhausted");
    auto self = shared_from_this();
    ++frame.pins;
    return StagedSection(FramePin(std::move(self), handle), section, bytes, tokens, authority_.get());
}

PhysicalPagePool::StagedSection::StagedSection(FramePin pin, FrameSection section,
    std::span<const std::byte> bytes, int tokens, const PhysicalMemoryAuthority *issuer) noexcept
    : pin_(std::move(pin)), section_(section), bytes_(bytes), tokens_(tokens), issuer_(issuer) {}

PhysicalPagePool::StagedSection::StagedSection(StagedSection &&other) noexcept
    : pin_(std::move(other.pin_)), section_(other.section_), bytes_(std::exchange(other.bytes_, {})),
      tokens_(std::exchange(other.tokens_, 0)), issuer_(std::exchange(other.issuer_, nullptr)) {}

PhysicalPagePool::StagedSection &PhysicalPagePool::StagedSection::operator=(StagedSection &&other) noexcept
{
    if (this != &other)
    {
        pin_ = std::move(other.pin_);
        section_ = other.section_;
        bytes_ = std::exchange(other.bytes_, {});
        tokens_ = std::exchange(other.tokens_, 0);
        issuer_ = std::exchange(other.issuer_, nullptr);
    }
    return *this;
}

std::optional<PhysicalPagePool::AppendPlan> PhysicalPagePool::prepareExclusiveTail(
    const Grant &grant, FrameHandle handle, const CommittedPage &prior, int tokens)
{
    (void)require(grant);
    auto &frame = requireFrame(handle);
    // The prior must be THIS frame's CURRENT private committed publication and
    // the ONLY pin (its own; no foreign reader/borrower is allowed). On ANY
    // disagreement (including the frame being shared/retiring/reowned by the
    // D4 slot lifecycle or another reader) the exclusive-tail plan REFUSES as
    // a plan refusal — the caller takes the COW/fresh-tail path, never a
    // forward-aborting throw (the ORIGINAL layout-oracle semantics of the
    // invalid_argument are superseded by the plan-refusal contract).
    if (!prior.pool_ || prior.pool_.get() != this || prior.handle_ != handle ||
        frame.shared || frame.retiring || frame.writer || frame.pins != 1 ||
        frame.committed_version != prior.version_ || frame.valid_tokens != prior.tokens_ ||
        frame.record != grant.record_ || frame.request_generation != grant.generation_)
        return std::nullopt;
    if (tokens <= 0 || tokens > geometry_.page.tokens - frame.valid_tokens)
        return std::nullopt;
    if (frame.next_content_version == std::numeric_limits<std::uint64_t>::max())
        throw std::overflow_error("Page content version exhausted");
    auto self = shared_from_this();
    ++frame.next_content_version;
    frame.writer = true;
    const bool was_closed = std::exchange(frame.readers_closed, true);
    // The plan ADDS one pin: during the step the frame has TWO publications
    // (the prior prefix + the extending writer). The prior stays fully valid
    // (its bytes are an unchanged prefix; its read/share only refuse because
    // valid_tokens advanced). On plan failure the extra pin is released and
    // the prior is untouched. On commit the prior snapshot later drops its
    // pin, leaving one (the new publication) — never a double-unpin.
    ++frame.pins;
    return AppendPlan(std::move(self), handle, frame.next_content_version,
        frame.valid_tokens, tokens, was_closed, frame.pins);
}
std::optional<PhysicalPagePool::AppendPlan> PhysicalPagePool::prepareAppend(
    const Grant &grant, FrameHandle handle, int tokens)
{
    (void)require(grant);
    auto &frame = requireFrame(handle);
    if (frame.shared || frame.record != grant.record_ || frame.request_generation != grant.generation_ ||
        frame.retiring || tokens <= 0 || tokens > geometry_.page.tokens - frame.valid_tokens)
        throw std::invalid_argument("Page append lacks private ownership or exceeds its exact writable extent");
    if (frame.writer || frame.pins) return std::nullopt;
    if (frame.next_content_version == std::numeric_limits<std::uint64_t>::max())
        throw std::overflow_error("Page content version exhausted");
    auto self = shared_from_this();
    ++frame.next_content_version;
    frame.writer = true;
    const bool was_closed = std::exchange(frame.readers_closed, true);
    frame.pins = 1;
    return AppendPlan(std::move(self), handle, frame.next_content_version, frame.valid_tokens, tokens, was_closed,
        frame.pins);
}

PhysicalPagePool::AppendPlan::AppendPlan(std::shared_ptr<PhysicalPagePool> pool, FrameHandle handle,
    std::uint64_t version, int start, int count, bool readers_were_closed, std::size_t open_pins)
    : pool_(std::move(pool)), handle_(handle), version_(version), start_(start), count_(count),
      readers_were_closed_(readers_were_closed), open_pins_(open_pins)
{
    pool_->skipEmpty(frontier_, start_, start_ + count_);
}
PhysicalPagePool::AppendPlan::~AppendPlan() { release(); }
PhysicalPagePool::AppendPlan::AppendPlan(AppendPlan &&other) noexcept
    : pool_(std::move(other.pool_)), handle_(other.handle_), version_(other.version_),
      start_(other.start_), count_(other.count_), frontier_(other.frontier_),
      readers_were_closed_(other.readers_were_closed_), open_pins_(other.open_pins_) {}
PhysicalPagePool::AppendPlan &PhysicalPagePool::AppendPlan::operator=(AppendPlan &&other) noexcept
{
    if (this != &other)
    {
        release();
        pool_ = std::move(other.pool_); handle_ = other.handle_; version_ = other.version_;
        start_ = other.start_; count_ = other.count_; frontier_ = other.frontier_;
        readers_were_closed_ = other.readers_were_closed_; open_pins_ = other.open_pins_;
    }
    return *this;
}
void PhysicalPagePool::AppendPlan::copyFrom(std::span<const std::byte> source)
{
    if (!pool_ || frontier_.section || frontier_.copied ||
        source.size() != pool_->extent(handle_, FrameSection{0}, start_, start_ + count_).size())
        throw std::logic_error("Page append copy requires one complete original write extent");
    copyNext(source);
}
bool PhysicalPagePool::AppendPlan::overlaps(std::span<const std::byte> source) const
{
    if (!pool_) throw std::logic_error("Page append alias query uses an empty write plan");
    pool_->requireWriter(handle_, version_);
    return pool_->aliases(frontier_, handle_, start_, start_ + count_, source);
}
bool PhysicalPagePool::AppendPlan::destinationAligned(std::size_t alignment) const
{
    if (!alignment) throw std::invalid_argument("CPU page destination alignment must be positive");
    (void)overlaps({}); // Authenticate the original exclusive write before observing its address.
    return reinterpret_cast<std::uintptr_t>(
        pool_->extent(handle_, FrameSection{frontier_.section}, start_, start_ + count_).data()) % alignment == 0;
}
void PhysicalPagePool::AppendPlan::copyNext(std::span<const std::byte> source)
{
    if (!pool_ || pool_->geometry_.page.sections.size() != 1)
        throw std::logic_error("Append to a frame of several sections requires a named section");
    copyNext(FrameSection{0}, source);
}
void PhysicalPagePool::AppendPlan::copyNext(FrameSection section, std::span<const std::byte> source)
{
    if (!pool_) throw std::logic_error("Page append uses an empty write plan");
    (void)pool_->requireWriter(handle_, version_);
    pool_->copyFragment(frontier_, handle_, section, start_, start_ + count_, source);
}
std::span<std::byte> PhysicalPagePool::AppendPlan::target(FrameSection section)
{
    if (!pool_) throw std::logic_error("Page append uses an empty write plan");
    (void)pool_->requireWriter(handle_, version_);
    const auto window = pool_->extent(handle_, section, start_, start_ + count_);
    if (!window.empty() && (section.index < frontier_.section || (section.index == frontier_.section && frontier_.copied)))
        throw std::logic_error("Page append writes each of its sections once");
    return window;
}
void PhysicalPagePool::AppendPlan::complete(FrameSection section)
{
    if (target(section).empty()) return;
    if (section.index != frontier_.section)
        throw std::logic_error("Page append completes its sections in order");
    ++frontier_.section;
    pool_->skipEmpty(frontier_, start_, start_ + count_);
}
void PhysicalPagePool::AppendPlan::completeAll()
{
    if (!pool_ || frontier_.copied)
        throw std::logic_error("Page transfer requires a write plan without copied fragments");
    (void)pool_->requireWriter(handle_, version_);
    frontier_.section = pool_->geometry_.page.sections.size();
}
PhysicalPagePool::StagedSection PhysicalPagePool::AppendPlan::stagedSection(FrameSection section) const
{
    if (!pool_ || section.index >= frontier_.section)
        throw std::logic_error("CPU attention cannot borrow an unfinished section write");
    return pool_->borrowStagedSection(handle_, version_, section, start_ + count_);
}
PhysicalPagePool::CommittedPage PhysicalPagePool::AppendPlan::commit()
{
    if (!pool_ || frontier_.section != pool_->geometry_.page.sections.size())
        throw std::logic_error("Page publication requires every section write to complete");
    auto &frame = pool_->requireFrame(handle_);
    if (!frame.writer || frame.retiring || frame.next_content_version != version_ || frame.valid_tokens != start_)
        throw std::logic_error("Page publication has revoked or obsolete write ownership");
    frame.valid_tokens = start_ + count_;
    frame.committed_version = version_;
    frame.writer = false;
    frame.readers_closed = false;
    // Transfer this plan's pin without an unowned interval. The old
    // publication, if any, retains its own pin and original byte extent.
    return CommittedPage(std::move(pool_), handle_, version_, start_ + count_);
}
PhysicalPagePool::CommittedPage PhysicalPagePool::AppendPlan::commitVisible(int visible)
{
    if (!pool_ || frontier_.section != pool_->geometry_.page.sections.size())
        throw std::logic_error("Page publication requires every section write to complete");
    if (visible <= 0 || visible > count_)
        throw std::logic_error("Visible page publication must cover a positive prefix of its write extent");
    // A staged borrow reads the full write extent; narrowing under it would
    // leave a reader of bytes that are about to become invalid.
    if (pool_->requireFrame(handle_).pins != open_pins_)
        throw std::logic_error("Visible page publication refuses while a staged borrow of the write is live");
    // Only now narrow: commit() then publishes exactly start_ + count_.
    count_ = visible;
    return commit();
}
void PhysicalPagePool::AppendPlan::release() noexcept
{
    if (!pool_) return;
    auto &frame = pool_->frames_[handle_.index];
    if (!frame.writer || frame.generation != handle_.generation || frame.next_content_version != version_)
        std::terminate();
    frame.writer = false;
    frame.readers_closed = readers_were_closed_;
    pool_->unpin(handle_);
    pool_.reset();
}

PhysicalPagePool::ReadAccess PhysicalPagePool::registerRead(const CommittedPage &page)
{
    auto &frame = requireFrame(page.handle_);
    if (frame.retiring || frame.readers_closed || frame.writer ||
        frame.committed_version != page.version_ || frame.valid_tokens != page.tokens_)
        throw std::logic_error("Page reader registration uses a closed, retiring or obsolete publication");
    if (frame.pins == std::numeric_limits<std::size_t>::max())
        throw std::overflow_error("Page reader registration count exhausted");
    auto self = shared_from_this();
    ++frame.pins;
    return ReadAccess(std::move(self), page.handle_, page.version_, page.tokens_);
}

PhysicalPagePool::ReadAccess::ReadAccess(std::shared_ptr<PhysicalPagePool> pool, FrameHandle handle,
    std::uint64_t version, int tokens)
    : pool_(std::move(pool)), handle_(handle), version_(version), tokens_(tokens) {}
PhysicalPagePool::ReadAccess::~ReadAccess() { release(); }
PhysicalPagePool::ReadAccess::ReadAccess(ReadAccess &&other) noexcept
    : pool_(std::move(other.pool_)), handle_(other.handle_), version_(other.version_),
      tokens_(other.tokens_), phase_(other.phase_) {}
PhysicalPagePool::ReadAccess &PhysicalPagePool::ReadAccess::operator=(ReadAccess &&other) noexcept
{
    if (this != &other)
    {
        release();
        pool_ = std::move(other.pool_); handle_ = other.handle_; version_ = other.version_;
        tokens_ = other.tokens_; phase_ = other.phase_;
    }
    return *this;
}
std::span<const std::byte> PhysicalPagePool::ReadAccess::beginCPU()
{
    if (!pool_ || pool_->geometry_.page.sections.size() != 1)
        throw std::logic_error("Access to a frame of several sections requires a named section");
    return beginCPU(FrameSection{0});
}
std::span<const std::byte> PhysicalPagePool::ReadAccess::beginCPU(FrameSection section)
{
    if (!pool_ || phase_ != Phase::Registered)
        throw std::logic_error("CPU page access must begin from its original registered lease");
    const auto &frame = pool_->requireFrame(handle_);
    if (frame.writer || frame.committed_version != version_ || frame.valid_tokens != tokens_)
        throw std::logic_error("Registered CPU page reader lost its immutable content");
    const auto bytes = pool_->extent(handle_, section, 0, tokens_);
    // Closure rejects new readers, never an already registered one. Bind
    // the named slice before advancing the reader's completion obligation.
    phase_ = Phase::Executing;
    return bytes;
}
void PhysicalPagePool::ReadAccess::completeCPU()
{
    if (!pool_ || phase_ != Phase::Executing)
        throw std::logic_error("CPU page completion has no original executing consumer");
    phase_ = Phase::Completed;
    pool_->unpin(handle_);
    pool_.reset();
}
void PhysicalPagePool::ReadAccess::release() noexcept
{
    if (!pool_) return;
    // Destruction may cancel a not-yet-submitted registration. It is never
    // evidence that executing work completed: losing that owner fails fatally.
    if (phase_ == Phase::Executing) std::terminate();
    pool_->unpin(handle_);
    pool_.reset();
}

PhysicalPagePool::CommittedPage::CommittedPage(std::shared_ptr<PhysicalPagePool> pool, FrameHandle handle,
    std::uint64_t version, int tokens)
    : pool_(std::move(pool)), handle_(handle), version_(version), tokens_(tokens) {}
PhysicalPagePool::CommittedPage::~CommittedPage() { release(); }
PhysicalPagePool::CommittedPage::CommittedPage(CommittedPage &&other) noexcept
    : pool_(std::move(other.pool_)), handle_(other.handle_), version_(other.version_), tokens_(other.tokens_) {}
PhysicalPagePool::CommittedPage &PhysicalPagePool::CommittedPage::operator=(CommittedPage &&other) noexcept
{
    if (this != &other)
    {
        release();
        pool_ = std::move(other.pool_); handle_ = other.handle_; version_ = other.version_; tokens_ = other.tokens_;
    }
    return *this;
}
std::span<const std::byte> PhysicalPagePool::CommittedPage::read() const
{
    if (!pool_ || pool_->geometry_.page.sections.size() != 1)
        throw std::logic_error("A publication of several sections requires a named section");
    return readSection(FrameSection{0});
}
std::span<const std::byte> PhysicalPagePool::CommittedPage::readSection(FrameSection section) const
{
    if (!pool_) throw std::logic_error("Page read uses an empty publication");
    const auto &frame = pool_->requireFrame(handle_);
    if (frame.writer || frame.committed_version < version_ || frame.valid_tokens < tokens_)
        throw std::logic_error("Page read uses an incomplete or obsolete content publication");
    // In-place append never overwrites the prior extent. The old pin still
    // authenticates that extent after a newer commit on this same frame.
    return pool_->extent(handle_, section, 0, tokens_);
}
const PhysicalMemoryAuthority *PhysicalPagePool::CommittedPage::issuer() const noexcept
{
    return pool_ ? pool_->authority_.get() : nullptr;
}

PhysicalPagePool::ReadAccess PhysicalPagePool::CommittedPage::registerRead() const
{
    if (!pool_) throw std::logic_error("Page registration uses an empty publication");
    return pool_->registerRead(*this);
}

void PhysicalPagePool::CommittedPage::release() noexcept
{
    if (pool_) { pool_->unpin(handle_); pool_.reset(); }
}

PhysicalPagePool::SharedPage PhysicalPagePool::CommittedPage::share() const
{
    if (!pool_) throw std::logic_error("Page sharing uses an empty publication");
    return pool_->share(*this);
}

PhysicalPagePool::SharedPage PhysicalPagePool::share(const CommittedPage &page)
{
    if (!page.pool_) throw std::logic_error("Page sharing uses an empty publication");
    auto &frame = requireFrame(page.handle_);
    if (frame.writer || frame.readers_closed || frame.return_commitment ||
        frame.committed_version != page.version_ || frame.valid_tokens != page.tokens_)
        throw std::logic_error("Page sharing requires an open, current committed publication");
    if (frame.shared_references == std::numeric_limits<std::size_t>::max())
        throw std::overflow_error("Page shared reference count exhausted");

    if (frame.shared)
    {
        ++frame.shared_references;
        return SharedPage(page.pool_, page.handle_, page.version_, page.tokens_);
    }
    if (frame.retiring)
    {
        // The exact completed publication owns a pin, not a writable grant.
        // A retired grant record might already belong to a different request;
        // transfer the unchanged occupation without consulting that record.
        // An explicit discard was rejected above: its promise must return.
        frame.owned = false;
        frame.retiring = false;
        frame.shared = true;
        frame.shared_references = 1;
        return SharedPage(page.pool_, page.handle_, page.version_, page.tokens_);
    }
    auto &request = requests_[frame.record];
    const size_t base = frame.record * geometry_.max_pages_per_request;
    size_t ordinal = 0;
    while (ordinal < request.assigned && request_frames_[base + ordinal] != page.handle_) ++ordinal;
    if (ordinal == request.assigned)
        throw std::logic_error("Page sharing lost its original private frame grant");
    for (size_t next = ordinal + 1; next < request.assigned; ++next)
        request_frames_[base + next - 1] = request_frames_[base + next];
    --request.assigned;
    // O unchanged: the frame stays occupied, owned by the shared reference group
    // instead of one private request. Its grant no longer observes it.
    frame.owned = false;
    frame.shared = true;
    frame.shared_references = 1;
    return SharedPage(page.pool_, page.handle_, page.version_, page.tokens_);
}

PhysicalPagePool::SharedPage::SharedPage(std::shared_ptr<PhysicalPagePool> pool, FrameHandle handle,
    std::uint64_t version, int tokens)
    : pool_(std::move(pool)), handle_(handle), version_(version), tokens_(tokens) {}
PhysicalPagePool::SharedPage::~SharedPage() { release(); }
PhysicalPagePool::SharedPage::SharedPage(SharedPage &&other) noexcept
    : pool_(std::move(other.pool_)), handle_(other.handle_), version_(other.version_), tokens_(other.tokens_) {}
PhysicalPagePool::SharedPage &PhysicalPagePool::SharedPage::operator=(SharedPage &&other) noexcept
{
    if (this != &other)
    {
        release();
        pool_ = std::move(other.pool_); handle_ = other.handle_;
        version_ = other.version_; tokens_ = other.tokens_;
    }
    return *this;
}
std::span<const std::byte> PhysicalPagePool::SharedPage::read() const
{
    if (!pool_ || pool_->geometry_.page.sections.size() != 1)
        throw std::logic_error("A shared publication of several sections requires a named section");
    return readSection(FrameSection{0});
}
std::span<const std::byte> PhysicalPagePool::SharedPage::readSection(FrameSection section) const
{
    if (!pool_) throw std::logic_error("Shared page read uses an empty reference");
    const auto &frame = pool_->requireFrame(handle_);
    if (!frame.shared || frame.writer || frame.committed_version != version_ || frame.valid_tokens != tokens_)
        throw std::logic_error("Shared page read lost its immutable content");
    return pool_->extent(handle_, section, 0, tokens_);
}
const PhysicalMemoryAuthority *PhysicalPagePool::SharedPage::issuer() const noexcept
{
    return pool_ ? pool_->authority_.get() : nullptr;
}
PhysicalPagePool::ReadAccess PhysicalPagePool::SharedPage::registerRead() const
{
    if (!pool_) throw std::logic_error("Shared page registration uses an empty reference");
    auto &frame = pool_->requireFrame(handle_);
    if (!frame.shared || frame.retiring || frame.readers_closed || frame.writer ||
        frame.committed_version != version_ || frame.valid_tokens != tokens_)
        throw std::logic_error("Shared page registration uses a closed or obsolete publication");
    if (frame.pins == std::numeric_limits<std::size_t>::max())
        throw std::overflow_error("Shared page reader registration count exhausted");
    auto self = pool_->shared_from_this();
    ++frame.pins;
    return ReadAccess(std::move(self), handle_, version_, tokens_);
}
PhysicalPagePool::SharedPage PhysicalPagePool::SharedPage::cloneForBorrow() const
{
    if (!pool_) throw std::logic_error("Shared page clone uses an empty reference");
    auto &frame = pool_->requireFrame(handle_);
    if (!frame.shared || frame.retiring ||
        frame.committed_version != version_ || frame.valid_tokens != tokens_)
        throw std::logic_error("Shared page clone uses a retired or obsolete publication");
    if (frame.shared_references == std::numeric_limits<std::size_t>::max())
        throw std::overflow_error("Shared page reference count exhausted");
    ++frame.shared_references;
    return SharedPage(std::shared_ptr<PhysicalPagePool>(pool_->shared_from_this()),
        handle_, version_, tokens_);
}
void PhysicalPagePool::SharedPage::release() noexcept
{
    if (pool_) { pool_->unshare(handle_); pool_.reset(); }
}

void PhysicalPagePool::unshare(FrameHandle handle) noexcept
{
    if (handle.pool_identity != pool_identity_ || handle.index >= frames_.size())
        std::terminate();
    auto &frame = frames_[handle.index];
    if (!frame.shared || frame.generation != handle.generation || !frame.shared_references)
        std::terminate();
    --frame.shared_references;
    if (!frame.shared_references)
    {
        // Last shared reference: retire only after its last borrower pin also
        // drops; otherwise the frame stays occupied and unassignable.
        frame.shared = false;
        if (frame.pins)
            frame.retiring = true;
        else
        {
            if (!protected_pages_) std::terminate();
            --protected_pages_;
        }
    }
}

std::optional<PhysicalPagePool::SharedPage> PhysicalPagePool::adoptShared(const Grant &grant, const SharedPage &source)
{
    (void)require(grant);
    if (!source.pool_ || source.pool_.get() != this)
        throw std::logic_error("Shared page adoption requires its original pool authority");
    auto &frame = requireFrame(source.handle_);
    if (!frame.shared || frame.retiring ||
        frame.committed_version != source.version_ || frame.valid_tokens != source.tokens_)
        throw std::logic_error("Shared page adoption uses a retired or obsolete reference");
    if (frame.shared_references == std::numeric_limits<std::size_t>::max())
        throw std::overflow_error("Shared page reference count exhausted");
    ++frame.shared_references;
    return SharedPage(std::shared_ptr<PhysicalPagePool>(shared_from_this()),
        source.handle_, source.version_, source.tokens_);
}

std::optional<PhysicalPagePool::COWPlan> PhysicalPagePool::prepareCOW(
    const Grant &grant, const SharedPage &source, int fresh_tokens)
{
    (void)require(grant);
    if (!source.pool_ || source.pool_.get() != this)
        throw std::logic_error("Copy-on-write requires the original pool authority");
    auto &source_frame = requireFrame(source.handle_);
    if (!source_frame.shared || !source_frame.shared_references || source_frame.retiring ||
        source_frame.writer || source_frame.committed_version != source.version_ ||
        source_frame.valid_tokens != source.tokens_)
        throw std::logic_error("Copy-on-write requires an open, current shared source");
    if (source_frame.shared_references == std::numeric_limits<std::size_t>::max())
        throw std::overflow_error("Copy-on-write source reference count exhausted");
    if (fresh_tokens <= 0 || fresh_tokens > geometry_.page.tokens - source.tokens_)
        throw std::invalid_argument("Copy-on-write fresh extent exceeds the destination frame");
    auto &request = requests_[grant.record_];
    if (!request.remaining)
        return std::nullopt; // No protected destination growth; refuse before any mutation.
    std::size_t frame_index = frames_.size();
    for (std::size_t i = 0; i < frames_.size(); ++i)
        if (assignable(frames_[i])) { frame_index = i; break; }
    if (frame_index == frames_.size())
        return std::nullopt; // No free physical frame; refuse before any mutation.
    auto &frame = frames_[frame_index];
    if (frame.generation == std::numeric_limits<std::uint64_t>::max() ||
        frame.next_content_version == std::numeric_limits<std::uint64_t>::max())
        throw std::overflow_error("Copy-on-write identity issuance exhausted");
    // All checks passed: convert G -> O exactly once and open the write plan.
    ++frame.generation;
    frame.record = grant.record_;
    frame.request_generation = grant.generation_;
    frame.return_commitment = false;
    frame.valid_tokens = 0;
    frame.committed_version = 0;
    frame.readers_closed = true;
    frame.owned = true;
    frame.shared = false;
    frame.shared_references = 0;
    frame.retiring = false;
    ++frame.next_content_version;
    frame.writer = true;
    frame.pins = 1;
    const FrameHandle destination{pool_identity_, frame_index, frame.generation};
    request_frames_[grant.record_ * geometry_.max_pages_per_request + request.assigned] = destination;
    ++request.assigned;
    --request.remaining;
    // Keep the shared source alive through the copy, independent of the caller's reference.
    ++source_frame.shared_references;
    return COWPlan(std::shared_ptr<PhysicalPagePool>(shared_from_this()), destination,
        source.handle_, frame.next_content_version, source.version_, source.tokens_, fresh_tokens);
}

PhysicalPagePool::COWPlan::COWPlan(std::shared_ptr<PhysicalPagePool> pool, FrameHandle destination,
    FrameHandle source, std::uint64_t destination_version, std::uint64_t source_version,
    int source_tokens, int fresh_tokens)
    : pool_(std::move(pool)), destination_(destination), source_(source),
      destination_version_(destination_version), source_version_(source_version),
      source_tokens_(source_tokens), fresh_tokens_(fresh_tokens)
{
    pool_->skipEmpty(frontier_, source_tokens_, source_tokens_ + fresh_tokens_);
}
PhysicalPagePool::COWPlan::~COWPlan() { release(); }
PhysicalPagePool::COWPlan::COWPlan(COWPlan &&other) noexcept
    : pool_(std::move(other.pool_)), destination_(other.destination_), source_(other.source_),
      destination_version_(other.destination_version_), source_version_(other.source_version_),
      source_tokens_(other.source_tokens_), fresh_tokens_(other.fresh_tokens_), frontier_(other.frontier_),
      source_copied_(other.source_copied_) {}
PhysicalPagePool::COWPlan &PhysicalPagePool::COWPlan::operator=(COWPlan &&other) noexcept
{
    if (this != &other)
    {
        release();
        pool_ = std::move(other.pool_); destination_ = other.destination_;
        source_ = other.source_; destination_version_ = other.destination_version_;
        source_version_ = other.source_version_; source_tokens_ = other.source_tokens_;
        fresh_tokens_ = other.fresh_tokens_; frontier_ = other.frontier_;
        source_copied_ = other.source_copied_;
    }
    return *this;
}
void PhysicalPagePool::COWPlan::copySource()
{
    if (!pool_ || source_copied_)
        throw std::logic_error("Copy-on-write source copy must start once from its original empty destination");
    pool_->requireWriter(destination_, destination_version_);
    const auto &source = pool_->requireFrame(source_);
    if (!source.shared || source.committed_version != source_version_ || source.valid_tokens != source_tokens_)
        throw std::logic_error("Copy-on-write source lost its immutable shared content");
    for (std::size_t section = 0; section < pool_->geometry_.page.sections.size(); ++section)
    {
        const auto bytes = pool_->extent(source_, FrameSection{section}, 0, source_tokens_);
        std::copy(bytes.begin(), bytes.end(), pool_->extent(destination_, FrameSection{section}, 0, source_tokens_).begin());
    }
    source_copied_ = true;
}
bool PhysicalPagePool::COWPlan::overlaps(std::span<const std::byte> source) const
{
    if (!pool_) throw std::logic_error("Copy-on-write alias query uses an empty plan");
    pool_->requireWriter(destination_, destination_version_);
    return pool_->aliases(frontier_, destination_, source_tokens_, source_tokens_ + fresh_tokens_, source);
}
void PhysicalPagePool::COWPlan::copyNext(std::span<const std::byte> source)
{
    if (!pool_ || pool_->geometry_.page.sections.size() != 1)
        throw std::logic_error("Copy-on-write of several sections requires a named section");
    copyNext(FrameSection{0}, source);
}
void PhysicalPagePool::COWPlan::copyNext(FrameSection section, std::span<const std::byte> source)
{
    if (!pool_ || !source_copied_)
        throw std::logic_error("Copy-on-write fragment requires its authenticated source first");
    pool_->requireWriter(destination_, destination_version_);
    pool_->copyFragment(frontier_, destination_, section, source_tokens_, source_tokens_ + fresh_tokens_, source);
}
PhysicalPagePool::StagedSection PhysicalPagePool::COWPlan::stagedSection(FrameSection section) const
{
    if (!pool_ || section.index >= frontier_.section)
        throw std::logic_error("CPU attention cannot borrow an unfinished copy-on-write section");
    return pool_->borrowStagedSection(destination_, destination_version_, section, source_tokens_ + fresh_tokens_);
}
PhysicalPagePool::CommittedPage PhysicalPagePool::COWPlan::commit()
{
    if (!pool_ || !source_copied_ || frontier_.section != pool_->geometry_.page.sections.size())
        throw std::logic_error("Copy-on-write publication requires every shared and fresh section");
    auto &destination = pool_->requireFrame(destination_);
    auto &source = pool_->requireFrame(source_);
    if (!destination.writer || destination.retiring || destination.next_content_version != destination_version_ ||
        destination.valid_tokens != 0)
        throw std::logic_error("Copy-on-write publication has revoked or reused destination ownership");
    if (!source.shared || source.committed_version != source_version_ || source.valid_tokens != source_tokens_)
        throw std::logic_error("Copy-on-write publication lost its shared source");
    destination.valid_tokens = source_tokens_ + fresh_tokens_;
    destination.committed_version = destination_version_;
    destination.writer = false;
    destination.readers_closed = false;
    // Release the plan's extra shared-source reference, then transfer the
    // destination pin to the new private publication.
    pool_->unshare(source_);
    return CommittedPage(std::move(pool_), destination_, destination_version_, source_tokens_ + fresh_tokens_);
}
PhysicalPagePool::CommittedPage PhysicalPagePool::COWPlan::commitVisible(int visible_fresh)
{
    if (!pool_ || !source_copied_ || frontier_.section != pool_->geometry_.page.sections.size())
        throw std::logic_error("Copy-on-write publication requires every shared and fresh section");
    if (visible_fresh <= 0 || visible_fresh > fresh_tokens_)
        throw std::logic_error("Visible copy-on-write publication must cover a positive prefix of its fresh rows");
    // The destination holds exactly the plan's own pin unless a staged
    // borrow of the copy is still live.
    if (pool_->requireFrame(destination_).pins != 1)
        throw std::logic_error("Visible copy-on-write publication refuses while a staged borrow is live");
    fresh_tokens_ = visible_fresh;
    return commit();
}
void PhysicalPagePool::COWPlan::release() noexcept
{
    if (!pool_) return;
    // A live plan always holds the extra source reference from prepareCOW.
    // Losing it before retirement is an invariant failure, not a cleanup case.
    pool_->unshare(source_);
    if (destination_.index < pool_->frames_.size())
    {
        auto &destination = pool_->frames_[destination_.index];
        if (destination.writer && destination.generation == destination_.generation &&
            destination.next_content_version == destination_version_)
        {
            destination.writer = false;
            pool_->unpin(destination_);
        }
    }
    pool_.reset();
}

PhysicalPagePool::FramePin::FramePin(std::shared_ptr<PhysicalPagePool> pool, FrameHandle handle)
    : pool_(std::move(pool)), handle_(handle) {}
PhysicalPagePool::FramePin::~FramePin() { release(); }
PhysicalPagePool::FramePin::FramePin(FramePin &&other) noexcept
    : pool_(std::move(other.pool_)), handle_(other.handle_) {}
PhysicalPagePool::FramePin &PhysicalPagePool::FramePin::operator=(FramePin &&other) noexcept
{
    if (this != &other)
    {
        release();
        pool_ = std::move(other.pool_);
        handle_ = other.handle_;
    }
    return *this;
}
void PhysicalPagePool::FramePin::release() noexcept
{
    if (pool_) { pool_->unpin(handle_); pool_.reset(); }
}

PhysicalPagePool::Grant::Grant(std::shared_ptr<PhysicalPagePool> pool, std::size_t record, std::uint64_t generation)
    : pool_(std::move(pool)), record_(record), generation_(generation) {}
PhysicalPagePool::Grant::~Grant() { release(); }
PhysicalPagePool::Grant::Grant(Grant &&other) noexcept
    : pool_(std::move(other.pool_)), record_(other.record_), generation_(other.generation_) {}
PhysicalPagePool::Grant &PhysicalPagePool::Grant::operator=(Grant &&other) noexcept
{
    if (this != &other)
    {
        release();
        pool_ = std::move(other.pool_);
        record_ = other.record_;
        generation_ = other.generation_;
    }
    return *this;
}
void PhysicalPagePool::Grant::release() noexcept
{
    if (pool_) { pool_->release(*this); pool_.reset(); }
}
PhysicalPagePool::FrameHandle PhysicalPagePool::Grant::assignFrame()
{
    if (!pool_) throw std::logic_error("Page assignment uses an empty grant");
    return pool_->assign(*this);
}
void PhysicalPagePool::Grant::discardFrame(FrameHandle handle)
{
    if (!pool_) throw std::logic_error("Page discard uses an empty grant");
    pool_->discard(*this, handle);
}

PhysicalPagePool::FramePin PhysicalPagePool::Grant::pinFrame(FrameHandle handle)
{
    if (!pool_) throw std::logic_error("Private frame pin uses an empty grant");
    return pool_->pin(*this, handle);
}

std::optional<PhysicalPagePool::AppendPlan> PhysicalPagePool::Grant::prepareAppend(FrameHandle handle, int tokens)
{
    if (!pool_) throw std::logic_error("Page append uses an empty grant");
    return pool_->prepareAppend(*this, handle, tokens);
}

std::optional<PhysicalPagePool::AppendPlan> PhysicalPagePool::Grant::prepareExclusiveTail(
    FrameHandle handle, const CommittedPage &prior, int tokens)
{
    if (!pool_) throw std::logic_error("Exclusive tail uses an empty page grant");
    return pool_->prepareExclusiveTail(*this, handle, prior, tokens);
}
std::optional<PhysicalPagePool::AppendPlan> PhysicalPagePool::Grant::prepareFreshWrite(FrameHandle handle, int tokens)
{
    if (!pool_) throw std::logic_error("Fresh write uses an empty page grant");
    (void)pool_->require(*this);
    if (pool_->requireFrame(handle).valid_tokens)
        throw std::logic_error("Fresh native page write cannot reinterpret an existing prefix");
    return pool_->prepareAppend(*this, handle, tokens);
}
std::optional<PhysicalPagePool::SharedPage> PhysicalPagePool::Grant::adoptShared(const SharedPage &source)
{
    if (!pool_) throw std::logic_error("Shared adoption uses an empty page grant");
    return pool_->adoptShared(*this, source);
}
std::optional<PhysicalPagePool::COWPlan> PhysicalPagePool::Grant::prepareCOW(const SharedPage &source, int fresh_tokens)
{
    if (!pool_) throw std::logic_error("Copy-on-write uses an empty page grant");
    return pool_->prepareCOW(*this, source, fresh_tokens);
}
const PhysicalMemoryAuthority *PhysicalPagePool::Grant::issuer() const noexcept
{
    return pool_ ? pool_->authority_.get() : nullptr;
}

void PhysicalPagePool::Grant::closeReaders(FrameHandle handle)
{
    if (!pool_) throw std::logic_error("Page closure uses an empty grant");
    (void)pool_->require(*this);
    auto &frame = pool_->requireFrame(handle);
    if (frame.shared || frame.record != record_ || frame.request_generation != generation_ || frame.retiring || frame.writer)
        throw std::logic_error("Page closure has no original private owner");
    frame.readers_closed = true;
}

std::span<const PhysicalPagePool::FrameHandle> PhysicalPagePool::Grant::assignedFrames() const
{
    if (!pool_) throw std::logic_error("Page view uses an empty grant");
    const auto &request = pool_->require(*this);
    return {pool_->request_frames_.data() + record_ * pool_->geometry_.max_pages_per_request, request.assigned};
}
std::size_t PhysicalPagePool::Grant::remainingCommitment() const
{
    if (!pool_) throw std::logic_error("Page commitment uses an empty grant");
    return pool_->require(*this).remaining;
}
void PhysicalPagePool::Grant::returnUnassigned()
{
    if (!pool_) throw std::logic_error("Page commitment return uses an empty grant");
    (void)pool_->require(*this);
    // A discard deferred behind a borrower restores its promise to this
    // request when the borrower completes. Returning the promises first
    // would let that late restoration re-protect a frame after the return.
    for (const auto &frame : pool_->frames_)
        if (frame.owned && frame.retiring && frame.return_commitment &&
            frame.record == record_ && frame.request_generation == generation_)
            throw std::logic_error("Page commitment return waits for a deferred discard of the same grant");
    auto &request = pool_->requests_[record_];
    if (request.remaining > pool_->protected_pages_) std::terminate();
    pool_->protected_pages_ -= request.remaining;
    request.remaining = 0;
}
}

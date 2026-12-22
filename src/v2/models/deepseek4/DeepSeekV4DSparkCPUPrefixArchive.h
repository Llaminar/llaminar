/**
 * @file DeepSeekV4DSparkCPUPrefixArchive.h
 * @brief Compact archive I/O for the original CPU draft's committed ring.
 *
 * The prefix controller owns key and lease authentication, and publishes the
 * one sequence frontier after importing both target and draft sections. This
 * codec borrows its arena and never owns a frontier or allocates another ring.
 */
#pragma once

#include "execution/prefix_cache/PrefixStorageBackend.h"
#include "memory/BufferArena.h"
#include "tensors/TensorClasses.h"

#include <cstring>
#include <stdexcept>

namespace llaminar2::deepseek4
{
/** @return Whether the selected metadata contains the complete paired endpoint at this frontier. */
inline bool hasDrafterPrefixEndpoint(const PrefixPayloadLayout &live,
    const PrefixBlockHandle &record, int frontier)
{
    if (!live.drafter_endpoint) return !record.layout.drafter_endpoint;
    const auto &stored = record.layout.drafter_endpoint;
    return stored && live.drafter_endpoint->compatibleGeometry(*stored) &&
        record.layout.main_auxiliary.includes_endpoint && stored->frontier() == frontier &&
        record.key.token_start >= 0 && record.key.token_count > 0 && frontier >= record.key.token_count &&
        frontier - record.key.token_count == record.key.token_start && record.layout.drafterEndpointBytes() > 0;
}

/** @brief Non-owning codec for one original CPU ring and its admitted prefix layout. */
class DeepSeekV4DSparkCPUPrefixArchive final
{
public:
    /** @brief Bind the original native ring; reject capacity, device or view substitution. */
    DeepSeekV4DSparkCPUPrefixArchive(BufferArena &arena, const PrefixPayloadLayout &live)
        : arena_(arena), live_(live), ring_(dynamic_cast<TensorBase *>(arena.getTensor(BufferId::DSPARK_RING)))
    {
        if (!live_.drafter_endpoint || !live_.device.is_cpu() || !ring_ ||
            ring_->home_device() != live_.device || ring_->is_view() || ring_->isMapped() ||
            ring_->transferStorageOwner() != ring_ || ring_->native_type() != TensorType::INT32 ||
            !ring_->raw_data() || ring_->size_bytes() != geometry().ringBytes())
            throw std::invalid_argument("DeepSeek-V4 DSpark prefix archive requires its original admitted CPU ring");
    }

    /** @brief Validate the selected hydrated lease and extent before changing either live bank. */
    void requireRecord(const PrefixBlockHandle &record, int frontier) const
    { (void)section(record, frontier); }

    /** @brief Export just the live draft slots in logical order through the existing RAM lease. */
    void exportRecord(const PrefixBlockHandle &record, int frontier) const
    {
        const auto *const root = static_cast<const std::byte *>(ring_->raw_data());
        auto *const bytes = section(record, frontier);
        geometry().forEachEndpointRun(frontier, [&](const DrafterArchiveRun &run) {
            std::memcpy(bytes + run.archiveOffset, root + run.ringOffset, run.bytes);
        });
    }

    /** @brief Restore only the authenticated live interval and publish the arena write. */
    void importRecord(const PrefixBlockHandle &record, int frontier) const
    {
        auto *const root = static_cast<std::byte *>(ring_->raw_mutable_data());
        const auto *const bytes = section(record, frontier);
        geometry().forEachEndpointRun(frontier, [&](const DrafterArchiveRun &run) {
            std::memcpy(root + run.ringOffset, bytes + run.archiveOffset, run.bytes);
        });
        arena_.markWritten(BufferId::DSPARK_RING, live_.device, nullptr);
    }

private:
    /** @return The original decoder's typed draft layout, bound at construction. */
    const DeepSeekV4DrafterContextLayout &geometry() const noexcept { return live_.drafter_endpoint->geometry(); }

    /** @return Checked disjoint DSpark subview at the end of one hydrated archive section. */
    std::byte *section(const PrefixBlockHandle &record, int frontier) const
    {
        if (!record.valid() || record.tier != PrefixStorageTier::Ram || record.layout.device != live_.device ||
            !record.model_auxiliary_payload || !hasDrafterPrefixEndpoint(live_, record, frontier))
            throw std::invalid_argument("DeepSeek-V4 DSpark restore requires an exact paired hydrated endpoint lease");
        const auto total = record.layout.modelAuxiliaryBytes();
        const auto offset = record.layout.drafterEndpointOffset();
        const auto count = record.layout.drafterEndpointBytes();
        if (total > record.total_bytes || offset > total || count != total - offset)
            throw std::invalid_argument("DeepSeek-V4 DSpark archive tail has an invalid byte extent");
        auto *const bytes = static_cast<std::byte *>(record.model_auxiliary_payload) + offset;
        const auto a = reinterpret_cast<std::uintptr_t>(ring_->raw_data()), b = reinterpret_cast<std::uintptr_t>(bytes);
        if (a <= b ? b - a < geometry().ringBytes() : a - b < count)
            throw std::invalid_argument("DeepSeek-V4 DSpark archive overlaps its live draft ring");
        return bytes;
    }

    BufferArena &arena_;
    const PrefixPayloadLayout &live_;
    TensorBase *const ring_;
};
} // namespace llaminar2::deepseek4

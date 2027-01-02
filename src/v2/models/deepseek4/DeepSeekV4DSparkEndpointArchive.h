/**
 * @file DeepSeekV4DSparkEndpointArchive.h
 * @brief Transfer only the original committed DSpark context endpoint.
 *
 * The owning prefix controller authenticates the target/draft pair, media
 * identity and logical frontier, owns the section lease, and advances the
 * original cache only after this receipt and all target sections join. This
 * codec never owns an independent frontier, mirror or rollback image.
 */
#pragma once

#include "DeepSeekV4BufferId.h"
#include "DeepSeekV4DrafterContextLayout.h"
#include "backends/BackendManager.h"
#include "backends/ExplicitGPUStream.h"
#include "backends/IBackend.h"
#include "execution/prefix_cache/PrefixStorageBackend.h"
#include "kernels/kvcache/CacheAuxiliaryState.h"
#include "memory/BufferArena.h"
#include "tensors/TensorClasses.h"
#include "transfer/TransferEngine.h"

#include <cstring>
#include <memory>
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

/** @brief One authenticated prefix section supplied by its original arena/tier owner. */
struct DSparkEndpointMemory
{
    CacheAuxiliaryMemory bytes;
    DeviceId owner;
};

/** @brief Borrow the original native draft ring; never allocate or reset any physical ring slot. */
class DeepSeekV4DSparkEndpointArchive
{
public:
    /**
     * @brief Seal the ring's original allocation and immutable wire geometry.
     * @param participant Original CPU or CUDA participant owning this ring.
     * @param layout Exact admitted draft stage/slot/record geometry.
     * @param ring Cow-free original arena root, not an archive, view or packed duplicate.
     */
    DeepSeekV4DSparkEndpointArchive(DeviceId participant, DeepSeekV4DrafterContextLayout layout,
        std::shared_ptr<TensorBase> ring)
        : participant_(participant), layout_(std::move(layout)), ring_(std::move(ring))
    {
        require(participant_.is_valid() && (participant_.is_cpu() || participant_.is_cuda()) && ring_ &&
            !ring_->is_view() && !ring_->isMapped() && ring_->transferStorageOwner() == ring_.get() &&
            ring_->native_type() == TensorType::INT32 && ring_->size_bytes() == layout_.ringBytes(),
            "requires the one admitted native draft ring");
        require(participant_.is_cpu() ? ring_->home_device() == participant_ && ring_->raw_data()
                                      : ring_->current_device() == participant_ && ring_->gpu_data_ptr(),
            "draft ring lacks original participant storage");
    }

    /**
     * @brief Bind the drafter root of a runner's arena.
     * @param arena Arena of the paired target; it outlives this codec.
     * @param live Prefix layout that declares the drafter endpoint of the same participant.
     * @throws std::invalid_argument Without a declared endpoint or its original ring.
     */
    [[nodiscard]] static DeepSeekV4DSparkEndpointArchive fromArena(BufferArena &arena, const PrefixPayloadLayout &live)
    {
        require(live.drafter_endpoint.has_value(), "prefix layout declares no drafter endpoint");
        DeepSeekV4DSparkEndpointArchive archive(live.device, live.drafter_endpoint->geometry(), arena.getSharedTensor(deepseek4::DSPARK_RING));
        archive.arena_ = &arena;
        return archive;
    }

    /** @return Compact endpoint bytes including exactly the live slot runs of every draft stage. */
    [[nodiscard]] std::size_t endpointBytes(int frontier) const { return layout_.endpoint(frontier).totalBytes; }

    /** @return One prefix layout declaration over this original admitted ring and target horizon. */
    [[nodiscard]] PrefixDrafterEndpointLayout prefixLayout(int contextCapacity) const
    { return PrefixDrafterEndpointLayout(layout_, contextCapacity); }

    /** @brief Verify the original endpoint lease and native extent before any restore mutation. */
    void requireRecord(const PrefixBlockHandle &record, int frontier) const
    { (void)recordMemory(record, frontier); }

    /** @brief Export the checked draft tail within the existing prefix archive lease. */
    void exportRecord(const PrefixBlockHandle &record, int frontier, void *exactStream) const
    { exportEndpoint(frontier, recordMemory(record, frontier), exactStream); }

    /**
     * @brief Restore the draft tail on the same timeline as original target bank imports.
     * @details The caller safeguards the original record lease and publishes the common frontier.
     */
    void importRecord(const PrefixBlockHandle &record, int frontier, void *exactStream)
    { importEndpoint(frontier, recordMemory(record, frontier), exactStream); }

    /** @brief Export live records in logical order after the original ring producer, without observing the GPU frontier. */
    void exportEndpoint(int frontier, DSparkEndpointMemory destination, void *exactStream) const
    { transfer(frontier, destination, exactStream, true); }

    /** @brief Restore exact live records and publish their original storage; the caller retains frontier authority. */
    void importEndpoint(int frontier, DSparkEndpointMemory source, void *exactStream)
    { transfer(frontier, source, exactStream, false); }

private:
    /** @brief Fail before revealing an incompatible archive extent or native owner. */
    static void require(bool valid, const char *why)
    {
        if (!valid) throw std::invalid_argument(std::string("DeepSeek-V4 DSpark endpoint: ") + why);
    }

    /** @brief Authenticate the paired frontier and bind the DSpark subview without a second lease or transfer authority. */
    DSparkEndpointMemory recordMemory(const PrefixBlockHandle &record, int frontier) const
    {
        const auto &descriptor = record.layout.drafter_endpoint;
        require(record.valid() && descriptor && descriptor->geometry() == layout_ && record.layout.main_auxiliary.includes_endpoint &&
            record.key.token_start >= 0 && record.key.token_count > 0 && frontier >= record.key.token_count &&
            frontier - record.key.token_count == record.key.token_start && frontier == descriptor->frontier(),
            "paired record does not own the original prefix frontier");
        const auto bytes = record.layout.drafterEndpointBytes();
        const auto offset = record.layout.drafterEndpointOffset();
        const auto total = record.layout.modelAuxiliaryBytes();
        const bool native = record.tier == PrefixStorageTier::DeviceHot;
        auto *base = static_cast<std::byte *>(native ? record.deviceModelAuxiliaryData() : record.model_auxiliary_payload);
        require(bytes > 0 && offset <= total && bytes == total - offset && total <= record.total_bytes && base &&
            (native ? record.layout.device == participant_ : record.tier == PrefixStorageTier::Ram),
            "draft tail must reside in the selected native-device or hydrated RAM auxiliary lease");
        return {{base + offset, bytes, native ? CacheAuxiliaryMemoryDomain::Device : CacheAuxiliaryMemoryDomain::Host},
                 native || participant_.is_cpu() ? participant_ : DeviceId::cpu()};
    }

    /**
     * @brief Move the checked compact interval on an explicit prefix-tier timeline.
     * @details Raw address I/O belongs to this cache-archive boundary as in the
     * ordinary auxiliary bank codec; TransferEngine owns root coherence and
     * publishes the one import event. No extra event, allocation, or host sync.
     */
    void transfer(int frontier, DSparkEndpointMemory archive, void *stream, bool exporting) const
    {
        const auto bytes = endpointBytes(frontier);
        const bool gpu = participant_.is_cuda();
        const bool native = archive.bytes.domain == CacheAuxiliaryMemoryDomain::Device;
        require((native ? gpu && archive.owner == participant_ :
                   archive.bytes.domain == CacheAuxiliaryMemoryDomain::Host && archive.owner.is_cpu()) &&
            archive.bytes.capacity == bytes && (bytes == 0 || archive.bytes.data),
            "archive must name its exact live extent and matching physical owner");
        if (gpu) (void)ExplicitGPUStream(stream);
        else require(!stream, "CPU endpoint transfer cannot use a GPU stream");
        if (!bytes) return;

        auto *ring = static_cast<std::byte *>(gpu ? ring_->gpu_data_ptr() : ring_->raw_mutable_data());
        auto *payload = static_cast<std::byte *>(archive.bytes.data);
        const auto a = reinterpret_cast<std::uintptr_t>(ring), b = reinterpret_cast<std::uintptr_t>(payload);
        require(ring && (a <= b ? b - a >= layout_.ringBytes() : a - b >= bytes),
            "compact archive overlaps the original ring or its storage retired");
        IBackend *backend = nullptr;
        if (gpu)
        {
            backend = getBackendFor(participant_);
            require(backend, "original CUDA archive backend is unavailable");
            if (exporting) TransferEngine::requireDeviceInput(ring_.get(), participant_, stream);
            else TransferEngine::requireDeviceOutput(ring_.get(), participant_, stream);
        }
        const auto copied = layout_.forEachEndpointRun(frontier, [&](const DrafterArchiveRun &run) {
            auto *dest = exporting ? payload + run.archiveOffset : ring + run.ringOffset;
            const auto *source = exporting ? ring + run.ringOffset : payload + run.archiveOffset;
            if (!gpu) std::memcpy(dest, source, run.bytes);
            else
            {
                const int ordinal = participant_.gpu_ordinal();
                const bool ok = native ? backend->deviceCopyAsync(dest, source, run.bytes, ordinal, stream)
                    : exporting ? backend->deviceToHostOnStream(dest, source, run.bytes, ordinal, stream)
                                : backend->hostToDeviceOnStream(dest, source, run.bytes, ordinal, stream);
                if (!ok) throw std::runtime_error("DeepSeek-V4 DSpark exact prefix-tier transfer failed");
            }
        });
        if (copied != bytes) throw std::logic_error("DeepSeek-V4 DSpark compact endpoint copy extent changed");
        if (exporting) return;
        if (gpu) TransferEngine::publishDeviceWrite(ring_.get(), participant_, stream);
        else if (arena_) arena_->markWritten(deepseek4::DSPARK_RING, participant_, nullptr);
    }

    DeviceId participant_;
    DeepSeekV4DrafterContextLayout layout_;
    std::shared_ptr<TensorBase> ring_;
    BufferArena *arena_ = nullptr; ///< Records CPU writes; CUDA writes publish their own event.
};
} // namespace llaminar2::deepseek4

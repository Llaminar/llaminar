/** @file DeepSeekV4ProjectionFP8Source.h
 * @brief Stream the original BF16 weight through accounted cold scratch into
 * the ordinary load pipeline's pinned destination. No device readback or
 * graph-time allocation. The destination is never a host weight cache.
 */
#pragma once
#include "loaders/DeepSeekV4SharedFP8Source.h"
#include "kernels/deepseek4/DeepSeekV4ProjectionFP8Planes.h"
#include <algorithm>
#include <string>

namespace llaminar2::deepseek4
{
    /** @brief The pool namespace is separate from the BF16 matrix of the same projection. */
    struct ProjectionFP8Job
    {
        ProjectionFP8Identity identity;
        ProjectionFP8Layout layout;
        std::string slot;

        /** @brief Reserve the exact same bytes as the physical weight BOM. */
        void plan(LoadOrchestrator &loader, int device) const
        {
            loader.planRawWeight(device, slot, layout.records(), layout.recordBytes, layout.plane().bytes());
        }

        /** @brief Retain only a validated slot from this participant's completed load. */
        [[nodiscard]] std::shared_ptr<const ProjectionFP8PreparedOwner> bind(
            const std::shared_ptr<LoadOrchestrator> &loader, int device) const
        {
            const auto *pool = loader ? loader->getPool(device) : nullptr;
            if (!pool || !pool->isAllocated())
                throw std::invalid_argument("DeepSeek-V4 FP8 projection requires an allocated device pool");
            const auto payload = pool->getSlot(slot);
            if (!payload || payload->payload_bytes != layout.plane().bytes())
                throw std::invalid_argument("DeepSeek-V4 FP8 projection payload missing or truncated");
            auto owner = std::make_shared<const ProjectionFP8PreparedOwner>(ProjectionFP8PreparedOwner{
                identity, layout, device, payload->d_native_quantised_payload, loader});
            owner->requireBinding(identity, device, layout.rows(), layout.width());
            return owner;
        }
    };

    /** @brief Pack complete consecutive source row groups. Every exponent block
     * belongs to exactly one group; neither the scale order nor code order depends
     * on how many groups the loader needs to read. */
    template<class Read>
    void packProjectionFP8(ProjectionFP8Layout layout, std::span<std::uint16_t> scratch,
        std::span<std::uint8_t> output, Read read)
    {
        const auto plane = layout.plane();
        const auto rows = std::min(layout.packRows(), layout.rows());
        if (scratch.size() != std::size_t(rows) * layout.width() || output.size() != plane.bytes())
            throw std::invalid_argument("DeepSeek-V4 FP8 projection pack has wrong storage extent");
        constexpr auto cellsPerScale = SharedFP8Geometry::scaleBlock * SharedFP8Geometry::scaleBlock;
        for (unsigned first = 0; first < layout.rows(); first += rows)
        {
            const auto offset = std::size_t(first) * layout.width();
            const auto count = std::min(rows, layout.rows() - first);
            const auto cells = std::size_t(count) * layout.width();
            const auto input = scratch.first(cells);
            read(offset * sizeof(std::uint16_t), std::as_writable_bytes(input));
            SharedFP8WeightEncoding::packLosslessly(input, count, layout.width(),
                output.subspan(offset, cells), output.subspan(plane.codes + offset / cellsPerScale, cells / cellsPerScale));
        }
    }

    /** @brief Hold the original input reader until the bounded upload has completed. */
    class ProjectionFP8UploadSource final : public WeightJobSource
    {
    public:
        using Reader = std::function<void(std::size_t, std::span<std::byte>)>;
        ProjectionFP8UploadSource(ProjectionFP8Layout layout, std::shared_ptr<PhysicalMemoryAuthority> memory, Reader reader)
            : WeightJobSource(layout.plane().bytes()), layout_(layout), memory_(std::move(memory)), reader_(std::move(reader))
        {
            if (!memory_ || !reader_) throw std::invalid_argument("DeepSeek-V4 FP8 projection requires its cold source and PMA");
        }
    private:
        void readRange(std::size_t offset, std::span<std::byte> destination) const override
        {
            if (offset || destination.size() != sizeBytes())
                throw std::invalid_argument("DeepSeek-V4 FP8 projection requires one complete pinned payload slot");
            const auto cells = std::size_t(std::min(layout_.packRows(), layout_.rows())) * layout_.width();
            withSharedFP8HostScratch(memory_, DeviceId::cpu(), cells, [&](std::span<std::uint16_t> scratch) {
                packProjectionFP8(layout_, scratch, {reinterpret_cast<std::uint8_t *>(destination.data()), sizeBytes()}, reader_);
            });
        }
        const ProjectionFP8Layout layout_;
        const std::shared_ptr<PhysicalMemoryAuthority> memory_;
        const Reader reader_;
    };

    /** @brief Encode directly into the pinned ring. Disallow partial transfers of the scale suffix. */
    [[nodiscard]] inline WeightJob projectionFP8Upload(const ProjectionFP8Job &job, std::size_t stagingBytes,
        const std::shared_ptr<PhysicalMemoryAuthority> &memory, ProjectionFP8UploadSource::Reader reader)
    {
        WeightJob upload{};
        upload.name = job.slot;
        upload.format = RepackFormat::RAW_FP;
        upload.raw_bytes = job.layout.plane().bytes();
        if (upload.raw_bytes > stagingBytes)
            throw std::invalid_argument("DeepSeek-V4 FP8 projection exceeds the admitted pinned upload slot");
        upload.N = job.layout.records();
        upload.K = job.layout.recordBytes;
        upload.bounded_source = std::make_shared<ProjectionFP8UploadSource>(job.layout, memory, std::move(reader));
        return upload;
    }
}

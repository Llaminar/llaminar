/**
 * @file NativeWeightSourceTransaction.h
 * @brief One serialized PMA-owned native input and simultaneous consumer workspace.
 *
 * The original rank PMA supplies its shared CPU transaction scope. The lock spans source
 * reads, final consumer writes and release of the actual arena lease. Final
 * tensor/engine storage has its own existing typed PMA owner. No byte balance or
 * source cache is maintained here; GPU event rings remain independent owners.
 */
#pragma once
#include "loaders/IModelLoader.h"
#include "loaders/NativeWeightLoadStaging.h"
#include "tensors/NativeWeightSourceRange.h"
#include "planning/PhysicalMemoryAuthority.h"
#include <condition_variable>
#include <exception>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>
namespace llaminar2 {
/** @brief Scoped native input/scratch arena used by every bounded CPU weight consumer. */
class NativeWeightSourceTransaction final {
    friend class WeightManager;
private:
    /**
     * @brief Hold the original serialized load owner through arena retirement.
     * @param loader Same sealed source loader used by the original weight plan.
     * @param name Original physical tensor name, not a generated window identity.
     * @param request Consumer-authored native unit and simultaneous scratch quote.
     * @param placement Same admitted original CPU allocation policy as planning.
     * @param memory Sole original rank physical-memory authority.
     * @param original_allocator Exact declared CPU allocation identity, independent of NUMA placement.
     * @param budget Existing configured startup source/preparation cap.
     * @param source_scope Same PMA transaction acquired before final consumer construction.
     * @throws std::invalid_argument For an indivisible unit over budget.
     * @note Only the original manager may construct this scope after validating
     * ordinary factory placement or the retained source member's exact placement.
     */
    NativeWeightSourceTransaction(IModelLoader &loader,
        std::string name, const NativeWeightLoadStagingRequest &request,
        CPUStoragePlacement placement, std::shared_ptr<PhysicalMemoryAuthority> memory,
        DeviceId original_allocator, std::optional<size_t> budget, PhysicalMemoryCPUWeightSourceLease source_scope)
        : lock_(std::move(source_scope)), loader_(loader), name_(std::move(name)),
          source_(loader_.nativeWeightSourceGeometry(name_)),
          geometry_(resolveNativeWeightLoadStaging(request, placement, budget))
    {
        const size_t bytes = geometry_.scratch_bytes ?
            geometry_.scratch_offset + geometry_.scratch_bytes : geometry_.native_bytes;
        const CPUStorageRoot<uint8_t> root(bytes, PhysicalMemoryOwner::WeightLoadStaging,
            original_allocator, placement, CPUStorageInitialization::Uninitialized);
        if (root.physicalBytes() != geometry_.physical_bytes)
            throw std::logic_error("Native source arena differs from its original physical quote");
        storage_ = root.allocate(std::move(memory));
    }
public:
    NativeWeightSourceTransaction(const NativeWeightSourceTransaction &) = delete;
    NativeWeightSourceTransaction &operator=(const NativeWeightSourceTransaction &) = delete;

    /**
     * @brief Read and consume each exact window before reusing its physical bytes.
     *
     * When a stripe spans multiple windows (or is large enough to split cleanly into
     * 64-row-aligned ping-pong halves inside the SAME admitted PMA staging allocation),
     * overlaps the next window's GGUF `pread()` on a dedicated reader thread with the
     * caller's multi-core repacking of the current window (Issue #141), using zero extra
     * PMA memory and preserving exact sequential consumer order.
     *
     * @param range Original matrix rectangle within the same complete source.
     * @param consume Synchronous final writer accepting (window,native,scratch).
     * @note The consumer commits to final admitted storage while the load owner
     * remains locked. Neither native nor scratch spans may escape this call.
     */
    template<class Consumer>
    void visit(const NativeWeightSourceWindow &range, Consumer &&consume)
    {
        auto scratch = std::span<std::byte>(reinterpret_cast<std::byte *>(storage_.data()) +
            geometry_.scratch_offset, geometry_.scratch_bytes);

        // Determine if double-buffered ping-pong pipelining is profitable inside the existing
        // single PMA native staging buffer (no extra memory allocated!).
        constexpr size_t kMinPipelineTotalBytes = 4u * 1024u * 1024u; // 4 MiB threshold avoids thread spawn on tiny tensors
        const size_t total_range_bytes = range.nativeBytes();
        const size_t half_native = (geometry_.native_bytes / 2u) & ~size_t(63u);
        size_t slot_cap = half_native;
        if (range.rows > 1u && range.native_row_bytes > 0u)
        {
            const size_t chunk64_bytes = 64u * range.native_row_bytes;
            if (slot_cap >= chunk64_bytes)
                slot_cap = (slot_cap / chunk64_bytes) * chunk64_bytes;
        }
        const bool can_pipeline =
            total_range_bytes >= kMinPipelineTotalBytes &&
            range.native_row_bytes > 0u &&
            slot_cap >= range.native_row_bytes &&
            slot_cap * 2u <= geometry_.native_bytes;

        if (can_pipeline)
        {
            // Choose a responsive chunk size (e.g. <= 16 MiB per ping-pong half) so reading and
            // repacking overlap across >= 2 waves even when the whole tensor fits in staging.
            size_t target_half = std::min(slot_cap, size_t(16u * 1024u * 1024u));
            if (range.rows > 1u)
            {
                const size_t chunk64 = 64u * range.native_row_bytes;
                if (chunk64 <= target_half)
                    target_half = (target_half / chunk64) * chunk64;
            }
            const size_t eff_cap = std::max(range.native_row_bytes, std::min(slot_cap, target_half));

            std::vector<NativeWeightSourceWindow> windows;
            forEachNativeWeightSourceWindow(source_, range, eff_cap,
                [&](const NativeWeightSourceWindow &window) { windows.push_back(window); });

            if (windows.size() >= 2u)
            {
                std::byte *const slot_ptrs[2] = {
                    reinterpret_cast<std::byte *>(storage_.data()),
                    reinterpret_cast<std::byte *>(storage_.data()) + slot_cap,
                };
                std::mutex mtx;
                std::condition_variable cv;
                bool ready[2] = {false, false};
                bool free_slot[2] = {true, true};
                bool stop_reader = false;
                std::exception_ptr read_err;

                std::thread reader([&]() {
                    try
                    {
                        for (size_t idx = 0u; idx < windows.size(); ++idx)
                        {
                            const size_t s = idx & 1u;
                            {
                                std::unique_lock<std::mutex> lk(mtx);
                                cv.wait(lk, [&]() { return stop_reader || free_slot[s]; });
                                if (stop_reader)
                                    return;
                                free_slot[s] = false;
                            }
                            auto dst = std::span<std::byte>(slot_ptrs[s], windows[idx].nativeBytes());
                            loader_.readNativeWeightSourceWindow(name_, windows[idx], dst);
                            {
                                std::lock_guard<std::mutex> lk(mtx);
                                ready[s] = true;
                            }
                            cv.notify_one();
                        }
                    }
                    catch (...)
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        read_err = std::current_exception();
                        stop_reader = true;
                        cv.notify_one();
                    }
                });

                std::exception_ptr consumer_err;
                try
                {
                    for (size_t idx = 0u; idx < windows.size(); ++idx)
                    {
                        const size_t s = idx & 1u;
                        {
                            std::unique_lock<std::mutex> lk(mtx);
                            cv.wait(lk, [&]() { return ready[s] || read_err != nullptr; });
                            if (!ready[s] && read_err)
                                std::rethrow_exception(read_err);
                            ready[s] = false;
                        }
                        auto native = std::span<const std::byte>(slot_ptrs[s], windows[idx].nativeBytes());
                        consume(windows[idx], native, scratch);
                        {
                            std::lock_guard<std::mutex> lk(mtx);
                            free_slot[s] = true;
                        }
                        cv.notify_one();
                    }
                }
                catch (...)
                {
                    consumer_err = std::current_exception();
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        stop_reader = true;
                    }
                    cv.notify_one();
                }

                reader.join();
                if (consumer_err)
                    std::rethrow_exception(consumer_err);
                if (read_err)
                    std::rethrow_exception(read_err);
                return;
            }
        }

        // Single-window or tiny-tensor path: zero thread overhead, align multi-row windows to 64 rows
        // when possible so CPUPreparedWeightWriter hits tryFastRepackNativeWindow().
        size_t serial_cap = geometry_.native_bytes;
        if (range.rows > 1u && range.native_row_bytes > 0u && range.nativeBytes() > serial_cap)
        {
            const size_t chunk64_bytes = 64u * range.native_row_bytes;
            if (serial_cap >= chunk64_bytes)
                serial_cap = (serial_cap / chunk64_bytes) * chunk64_bytes;
        }
        forEachNativeWeightSourceWindow(source_, range, serial_cap,
            [&](const NativeWeightSourceWindow &window) {
                auto native = std::span<std::byte>(reinterpret_cast<std::byte *>(storage_.data()), window.nativeBytes());
                loader_.readNativeWeightSourceWindow(name_, window, native);
                consume(window, std::span<const std::byte>(native), scratch);
            });
    }
    /** @return Same original native declaration used to construct the final writer. */
    const NativeWeightSourceGeometry &source() const noexcept { return source_; }
private:
    // Members retire in reverse declaration order: the arena's real PMA lease
    // disappears before releasing the serialization owner for the next source.
    PhysicalMemoryCPUWeightSourceLease lock_;
    IModelLoader &loader_;
    const std::string name_;
    const NativeWeightSourceGeometry source_;
    const NativeWeightLoadStagingGeometry geometry_;
    AlignedVector<uint8_t> storage_;
};
}

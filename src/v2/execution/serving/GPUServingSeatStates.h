/**
 * @file GPUServingSeatStates.h
 * @brief State with a fixed size that every serving seat of a model has on one GPU.
 *
 * Such state does not grow with the context, so it is not paged. Each state has one packed bank with a place for every
 * seat, and a captured body finds the places of its requests with a seat list on the device. The host never reads or holds
 * a state. All operations on a seat are work on the exact stream of the caller: the session clears, saves or loads a seat
 * between two windows, while no request in it computes, so the stream alone gives the order.
 */
#pragma once

#include "backends/DeviceId.h"
#include "kernels/common/ServingDraftTypes.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace llaminar2
{
class DeviceWorkspaceManager;
class IBackend;
class PhysicalMemoryAuthority;

class GPUServingSeatStates
{
public:
    virtual ~GPUServingSeatStates() = default;
    GPUServingSeatStates(const GPUServingSeatStates &) = delete;
    GPUServingSeatStates &operator=(const GPUServingSeatStates &) = delete;

    /** @return Admitted seats. */
    int seats() const noexcept { return seats_; }
    /** @return Bytes of the state of one seat, all spans without gaps. */
    std::size_t seatBytes() const noexcept { return seat_bytes_; }
    /** @brief One state, with a place for every seat. Optional device template replaces zero-fill on resetSeat(). */
    struct Span { float *bank; std::size_t bytes; const void *reset_source = nullptr; };
    /** @return All states in the order of an image. */
    const std::vector<Span> &spans() const noexcept { return spans_; }
    /** @return The hidden row of each seat for a predictor, or null. */
    float *hidden() const noexcept { return hidden_; }
    /** @return Each recurrent state with its trace, in the order of the blocks of the kernel that applies them. Empty without a predictor. */
    const std::vector<serving_drafts::TracedState> &traced() const noexcept { return traced_; }

    /** @brief Give a seat the state of a request without tokens. @return False for a wrong seat or stream. */
    [[nodiscard]] bool resetSeat(int seat, void *stream);
    /** @brief Copy a seat to @p image on the device. @param bytes Must be seatBytes(). */
    [[nodiscard]] bool copySeat(int seat, void *image, std::size_t bytes, void *stream) const;
    /** @brief Replace a seat with an image of copySeat(). */
    [[nodiscard]] bool loadSeat(int seat, const void *image, std::size_t bytes, void *stream);

protected:
    /** @throws std::invalid_argument for a device that is no GPU or without a backend, or no seats. */
    GPUServingSeatStates(DeviceId device, int seats);
    void addSpan(Span span);

    DeviceId device_;
    IBackend *backend_;
    int seats_ = 0;
    float *hidden_ = nullptr;
    std::vector<serving_drafts::TracedState> traced_;

private:
    /** @brief Call @p run with the address in the seat, the offset in an image and the bytes of each span. */
    template <class Run> bool eachSpan(int seat, void *stream, Run &&run) const;
    std::size_t seat_bytes_ = 0;
    std::vector<Span> spans_;
};

/** @brief The states that a model with attention state of its own declares, see ModelServingState::regions. */
class GPUServingRegionBank final : public GPUServingSeatStates
{
public:
    /**
     * @brief Claim, allocate and clear every region for every seat.
     * @param regions FP32 extents in the order the model declares.
     * @throws std::invalid_argument without regions, or for an extent that would leave a seat unaligned.
     */
    GPUServingRegionBank(std::span<const std::size_t> regions, int seats, DeviceId device, void *initialization_stream, std::shared_ptr<PhysicalMemoryAuthority> authority);
    ~GPUServingRegionBank() override;
    /** @return Bytes the bank claims as PhysicalMemoryOwner::RecurrentLiveState. */
    static std::size_t physicalBytes(std::span<const std::size_t> regions, int seats);

private:
    std::unique_ptr<DeviceWorkspaceManager> memory_;
};
} // namespace llaminar2

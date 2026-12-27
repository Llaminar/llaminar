/**
 * @file DeepSeekV4DrafterHalfLoad.h
 * @brief Price, pack and upload the halves of a drafter for one of two tensor-parallel participants.
 *
 * The dense matrices become FP8 planes. The routed experts keep their MXFP4 blocks: Gate and Up lose the rows, Down the columns of the other
 * participant, and every expert gets the layout that the loader gives an expert of a tensor-parallel target.
 *
 * The quote and the load plan the same slots, so admission charges exactly what is allocated. Packing writes into the pinned upload slot; its
 * scratch is accounted like that of the target planes (DeepSeekV4SharedFP8Source.h).
 */
#pragma once

#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "kernels/deepseek4/DeepSeekV4DrafterHalfPlanes.h"
#include "kernels/deepseek4/DeepSeekV4SharedFP8PreparedPlanes.h"
#include "loaders/GPUVramPreflight.h"

#include <cstddef>
#include <memory>
#include <span>

namespace llaminar2
{
class IBackend;
class LoadOrchestrator;
class PhysicalMemoryAuthority;
}
namespace llaminar2::deepseek4
{
class DeepSeekV4DrafterManifest;
class DeepSeekV4PreparedDrafter;

/** @brief Memory of all halves of one participant. */
struct DrafterHalfQuote
{
    std::size_t retainedBytes = 0;     ///< Device pool with its alignment.
    std::size_t hostStagingBytes = 0;  ///< Pinned ring and the largest packing scratch.
    GPUWeightLoadMemoryGeometry staging;
};

/** @return Whether every matrix that the decode dataflows need is BF16, and every expert MXFP4, of the published shape. Values are checked when they are packed. */
[[nodiscard]] bool hasDrafterHalves(const DeepSeekV4DrafterManifest &manifest);
/** @return Whether every routed expert is MXFP4 of the published shape, so experts can be split across two cards even when dense matrices stay Q8_0. */
[[nodiscard]] bool hasDrafterExpertHalves(const DeepSeekV4DrafterManifest &manifest);
/** @brief Price the halves of @p stages stages with @p experts routed experts each, without allocating. */
[[nodiscard]] DrafterHalfQuote quoteDrafterHalves(std::size_t stages, int experts, DeviceId device);
/** @brief Price only the split MXFP4 routed experts of @p stages stages with @p experts experts each, without allocating. */
[[nodiscard]] DrafterHalfQuote quoteDrafterExpertHalves(std::size_t stages, int experts, DeviceId device);

/** @brief Gate, Up and Down of a routed expert, in this order. */
inline constexpr std::size_t kDrafterExpertMatrices = 3;

/**
 * @brief Copy a part of one participant's experts out of a whole expert tensor.
 * @param whole Tensor of all experts. @param run Bytes that lie together: the kept rows of one expert (Gate, Up) or the kept half of one row (Down).
 * @param offset First byte wanted, counted in the kept bytes only.
 * @throws std::invalid_argument When the range leaves the tensor.
 */
void copyDrafterExpertHalves(std::span<const std::byte> whole, std::size_t run, unsigned half, std::size_t offset, std::span<std::byte> output);

/** @brief The uploaded halves. Operands stay valid as long as this owner lives. */
class DrafterHalves final
{
public:
    /**
     * @brief Pack and upload the halves of participant @p half from the matrices of @p drafter, which must still have their host source.
     * @param withDensePlanes When false, upload only the split MXFP4 routed experts (for Q8_0 dense drafters).
     * @throws std::invalid_argument When a weight is not exactly representable as FP8 (if @p withDensePlanes is true).
     */
    [[nodiscard]] static std::shared_ptr<const DrafterHalves> load(const DeepSeekV4PreparedDrafter &drafter, unsigned half, IBackend &backend,
        const std::shared_ptr<PhysicalMemoryAuthority> &memory, bool withDensePlanes = true);

    [[nodiscard]] unsigned half() const noexcept { return half_; }
    [[nodiscard]] bool hasDensePlanes() const noexcept { return hasDensePlanes_; }
    /** @return First byte of an operand: codes, then exponents, see DrafterHalfLayout::plane(). */
    [[nodiscard]] const std::uint8_t *data(std::size_t stage, DrafterHalfPlane which) const;
    /** @return Operand of the pre-attention dataflow. Not for the shared expert. */
    [[nodiscard]] decode_flow::ExactMatrix matrix(std::size_t stage, DrafterHalfPlane which) const;
    /** @return The shared expert as the post-attention dataflow binds it. It keeps the pool alive. */
    [[nodiscard]] std::shared_ptr<const SharedFP8PreparedOwner> shared(std::size_t stage) const;
    /** @return The half of matrix @p role (0 Gate, 1 Up, 2 Down) of a routed expert. */
    [[nodiscard]] DeviceNativeQuantisedMatrixDesc expert(std::size_t stage, std::size_t role, int expert) const;

private:
    DrafterHalves(std::shared_ptr<LoadOrchestrator> pool, int device, unsigned half, int experts, bool hasDensePlanes)
        : pool_(std::move(pool)), device_(device), half_(half), experts_(experts), hasDensePlanes_(hasDensePlanes) {}
    std::shared_ptr<LoadOrchestrator> pool_;
    int device_;
    unsigned half_;
    int experts_;
    bool hasDensePlanes_;
};
} // namespace llaminar2::deepseek4

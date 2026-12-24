/**
 * @file DeepSeekV4DrafterHalfLoad.h
 * @brief Price, pack and upload the FP8 halves of a drafter for one of two tensor-parallel participants.
 *
 * The quote and the load plan the same slots, so admission charges exactly what is allocated. Packing writes into the pinned upload slot; its
 * scratch is accounted like that of the target planes (DeepSeekV4SharedFP8Source.h).
 */
#pragma once

#include "kernels/deepseek4/DeepSeekV4DrafterHalfPlanes.h"
#include "kernels/deepseek4/DeepSeekV4SharedFP8PreparedPlanes.h"
#include "loaders/GPUVramPreflight.h"

#include <cstddef>
#include <memory>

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

/** @return Whether every matrix that the decode dataflows need is BF16 of the published shape. Values are checked when they are packed. */
[[nodiscard]] bool hasDrafterHalves(const DeepSeekV4DrafterManifest &manifest);
/** @brief Price the halves of @p stages stages without allocating. */
[[nodiscard]] DrafterHalfQuote quoteDrafterHalves(std::size_t stages, DeviceId device);

/** @brief The uploaded halves. Operands stay valid as long as this owner lives. */
class DrafterHalves final
{
public:
    /**
     * @brief Pack and upload the halves of participant @p half from the matrices of @p drafter, which must still have their host source.
     * @throws std::invalid_argument When a weight is not exactly representable as FP8.
     */
    [[nodiscard]] static std::shared_ptr<const DrafterHalves> load(const DeepSeekV4PreparedDrafter &drafter, unsigned half, IBackend &backend,
        const std::shared_ptr<PhysicalMemoryAuthority> &memory);

    [[nodiscard]] unsigned half() const noexcept { return half_; }
    /** @return First byte of an operand: codes, then exponents, see DrafterHalfLayout::plane(). */
    [[nodiscard]] const std::uint8_t *data(std::size_t stage, DrafterHalfPlane which) const;
    /** @return Operand of the pre-attention dataflow. Not for the shared expert. */
    [[nodiscard]] decode_flow::ExactMatrix matrix(std::size_t stage, DrafterHalfPlane which) const;
    /** @return The shared expert as the post-attention dataflow binds it. It keeps the pool alive. */
    [[nodiscard]] std::shared_ptr<const SharedFP8PreparedOwner> shared(std::size_t stage) const;

private:
    DrafterHalves(std::shared_ptr<LoadOrchestrator> pool, int device, unsigned half) : pool_(std::move(pool)), device_(device), half_(half) {}
    std::shared_ptr<LoadOrchestrator> pool_;
    int device_;
    unsigned half_;
};
} // namespace llaminar2::deepseek4

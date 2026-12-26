/**
 * @file DeepSeekV4CUDACommittedProjection.h
 * @brief One matrix of a drafter's committed context on CUDA, in the format of its file.
 *
 * Both drafters project committed rows whose number only the device knows: DSpark the captured target rows and three KV matrices, NextN the
 * joint embedding and hidden rows and one KV matrix. Q8_0 matrices take a packed activation and may leave ordered partial planes. BF16
 * matrices read the FP32 rows directly. The file decides; nothing is converted, and any other format is refused.
 */
#pragma once

#ifdef HAVE_CUDA
#include "kernels/cuda/gemm/CUDADSparkCommittedQ8Projection.h"
#include "loaders/ModelLoader.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace llaminar2 { class ITensorGemm; }
namespace llaminar2::deepseek4 { class CUDACountedLaunches; }
namespace llaminar2::deepseek4
{
/** @brief Shape, format and scratch of one matrix, known before any weight is loaded. */
struct CommittedProjectionQuote
{
    int columns, reduction, pitch, processors;                 ///< pitch: rows that the scratch holds, not the live count.
    std::optional<::llaminar2::cuda::DSparkCommittedQ8Geometry> q8; ///< Empty for BF16.

    /** @throws std::invalid_argument For another shape than [columns, reduction], or a format other than Q8_0 and BF16. */
    [[nodiscard]] static CommittedProjectionQuote of(const GGUFTensorInfo &source, int columns, int reduction, int pitch, int processors);

    [[nodiscard]] std::size_t quantBytes() const noexcept { return q8 ? static_cast<std::size_t>(pitch) * reduction : 0u; }
    [[nodiscard]] std::size_t scaleBytes() const noexcept { return quantBytes() / 32u * sizeof(float); }
    [[nodiscard]] std::size_t partialBytes() const noexcept { return q8 ? q8->partialElements * sizeof(float) : 0u; }
    /** @return Device-sized graph nodes of the activation pack. */
    [[nodiscard]] std::size_t packSites() const noexcept { return q8 ? 1u : 0u; }
    /** @return Device-sized graph nodes of recordRows(). recordTiles() is always one. */
    [[nodiscard]] std::size_t rowSites() const noexcept { return q8 ? static_cast<std::size_t>(q8->contractionSites()) : 1u; }
};

/** @brief Serial scratch that all matrices of one stage share. Null and zero for the parts that no matrix needs. */
struct CommittedProjectionScratch
{
    std::int8_t *quant = nullptr;
    float *scales = nullptr, *partials = nullptr;
    std::size_t quantBytes = 0, scaleBytes = 0, partialBytes = 0;

    void include(const CommittedProjectionQuote &q) noexcept
    {
        quantBytes = std::max(quantBytes, q.quantBytes());
        scaleBytes = std::max(scaleBytes, q.scaleBytes());
        partialBytes = std::max(partialBytes, q.partialBytes());
    }
};

/** @brief Rows of a projection: the device word with their number, its bound, and the rows that are kept at most. */
struct CommittedProjectionRows
{
    const std::int32_t *live;
    int capacity, pitch;
    int common = 0; ///< See DSparkCommittedBF16Projection::common. Q8_0 matrices ignore it.
};

/** @brief The loaded matrix behind a quote. It borrows the prepared weight, whose owner must outlive every capture. */
class CommittedProjection final
{
public:
    /** @throws std::invalid_argument If the prepared weight has another format, shape or schedule than its quote. */
    [[nodiscard]] static CommittedProjection resolve(const CommittedProjectionQuote &quote, ITensorGemm &engine);

    [[nodiscard]] int columns() const noexcept { return quote_.columns; }
    [[nodiscard]] int reduction() const noexcept { return quote_.reduction; }
    [[nodiscard]] bool quantized() const noexcept { return quote_.q8.has_value(); }
    /** @return The BF16 matrix. Empty for quantized(). */
    [[nodiscard]] std::span<const std::uint16_t> floating() const noexcept { return floating_; }
    /** @return Whether the prepared weight is still the one that was resolved. */
    [[nodiscard]] bool unchanged() const;
    /** @return Part of a capture identity: weight address and arithmetic. */
    [[nodiscard]] std::uint64_t signature() const noexcept;

    /** @brief Record the activation pack. Matrices with the same input share one. Only for quantized(). */
    void recordPack(CommittedProjectionRows rows, const float *input, const CommittedProjectionScratch &scratch, int ordinal, void *stream) const;
    /** @brief Record the product as finished FP32 rows at the pitch of the quote. @param chain Takes the launch of a BF16 matrix; a Q8_0 matrix refuses one. */
    void recordRows(CommittedProjectionRows rows, const float *input, const CommittedProjectionScratch &scratch, float *output, int ordinal, void *stream, CUDACountedLaunches *chain = nullptr) const;
    /** @brief The same for a consumer that folds ordered partial planes itself. @return Finished rows or planes. */
    [[nodiscard]] ::llaminar2::cuda::DSparkCommittedQ8TileOutput recordTiles(CommittedProjectionRows rows, const float *input,
        const CommittedProjectionScratch &scratch, float *output, int ordinal, void *stream, CUDACountedLaunches *chain = nullptr) const;

private:
    CommittedProjection(const CommittedProjectionQuote &quote, ITensorGemm &engine) : quote_(quote), engine_(&engine) {}
    void recordFloating(CommittedProjectionRows rows, const float *input, float *output, void *stream, CUDACountedLaunches *chain) const;

    CommittedProjectionQuote quote_;
    ITensorGemm *engine_;
    DeviceNativeQuantisedMatrixDesc matrix_{};                            ///< Q8_0.
    std::optional<::llaminar2::cuda::DSparkCommittedQ8Schedule> schedule_; ///< Q8_0.
    std::span<const std::uint16_t> floating_;                             ///< BF16.
};
} // namespace llaminar2::deepseek4
#endif

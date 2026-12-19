/**
 * @file CUDADSparkCommittedQ8Projection.h
 * @brief Private CUDA recording interface for DSpark committed-context FC/KV.
 *
 * Neither entry point hands out a kernel handle. The quantizer and Q8_0
 * contraction owners record definitions at their caller's exact capture
 * frontier. The ordinary NativeQuantised dispatcher never selects this mode.
 */
#pragma once

#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace llaminar2::cuda
{
/** @brief Borrow the original prefill count and the packed surviving-suffix storage geometry. */
class DSparkCommittedQ8Rows final
{
public:
    /**
     * @brief Bind original count metadata without reading it on the host.
     * @param originalCount Exact producer word for the full prefill invocation.
     * @param originalCapacity Physical capacity of that original count owner.
     * @param packedRows Width of the admitted chronological suffix ring/capture arena.
     */
    DSparkCommittedQ8Rows(const std::int32_t *originalCount, int originalCapacity, int packedRows)
        : originalCount_(originalCount), originalCapacity_(originalCapacity), packedRows_(packedRows)
    {
        if (!originalCount || reinterpret_cast<std::uintptr_t>(originalCount) % alignof(std::int32_t) ||
            originalCapacity <= 0 || packedRows <= 0)
            throw std::invalid_argument("DeepSeek-V4 DSpark Q8_0 suffix requires its original admitted count and positive pitches");
    }

#if defined(__CUDACC__)
    /** @return Bounded actual rows already packed at suffix row zero by the original HC capture. */
    __device__ int liveRows() const noexcept
    {
        const int live = *originalCount_;
        if (live < 0 || live > originalCapacity_) __trap();
        return live < packedRows_ ? live : packedRows_;
    }

    /** @return The original source-relative start of that packed live suffix. */
    __device__ int sourceBegin() const noexcept
    {
        const int live = *originalCount_;
        if (live < 0 || live > originalCapacity_) __trap();
        return live > packedRows_ ? live - packedRows_ : 0;
    }

    __host__ __device__
#endif
    /** @return Immutable pitch of the packed A and canonical partial planes, not a launch extent. */
    int physicalRows() const noexcept { return packedRows_; }

private:
    const std::int32_t *originalCount_;
    int originalCapacity_, packedRows_;
};

/** @brief Borrow already admitted row-major activation scratch for one named committed Q8_0 projection. */
struct DSparkCommittedQ8Activation
{
    const float *source;       ///< Contiguous packed FP32 suffix, addressed independently of original prompt start.
    std::int8_t *quantized;    ///< Native A bytes, with original packed-row pitch.
    float *scales;             ///< Native per-Q8-block FP32 scale plane, not a device recomputation.
    std::size_t sourceElements, quantizedElements, scaleElements;
    int k;
};

/**
 * @brief Emit the unchanged compiled symmetric activation pack behind its exact live-grid predecessor.
 * @param rows The original prefill publication and the suffix's immutable packing pitch.
 * @param operand Fully bound device-owned FP32 and admitted persistent A/scale planes.
 * @param device Exact CUDA worker ordinal resolved by the original prepared projection.
 * @param stream Explicit owned capture stream. No eager or fixed-grid substitute is admitted.
 */
void recordDSparkCommittedQ8Activation(DSparkCommittedQ8Rows rows, const DSparkCommittedQ8Activation &operand,
    int device, void *stream);
/** @brief Physical scratch and native control geometry before prepared weight addresses exist. */
struct DSparkCommittedQ8Geometry
{
    int partitions;              ///< Existing public-M1 arithmetic partition count, including zero slices.
    bool ordered;                ///< Existing public-M1 ordered reduction contract.
    std::size_t partialElements; ///< Actual concurrently live FP32 elements, or zero for the unsplit definition.

    /** @return Number of deferred contraction sites, excluding its separately owned activation pack. */
    [[nodiscard]] int contractionSites() const noexcept { return partialElements ? 2 : 1; }
    bool operator==(const DSparkCommittedQ8Geometry &) const = default;
};

/** @brief Exact existing public-M1 arithmetic schedule and suffix-owned partial footprint. */
class DSparkCommittedQ8Schedule final
{
public:
    /**
     * @brief Quote the native Q8_0 geometry from the manifest and original CUDA inventory; no fake payload or scale pointer.
     * @param n Original output width of a committed FC/KV matrix.
     * @param k Original reduction width of a committed FC/KV matrix.
     * @param physicalRows Immutable packed suffix pitch, never the number of submitted rows.
     * @param computeUnits Actual CUDA participant's measured SM count.
     * @return Typed scratch and arrival counts for the existing admission owner.
     */
    [[nodiscard]] static DSparkCommittedQ8Geometry quote(int n, int k, int physicalRows, int computeUnits);

    /**
     * @brief Query the ordinary NativeQuantised Q8_0 M1 K-partition policy once before recording.
     * @param matrix Original prepared Q8_0 native payload and scale identity.
     * @param physicalRows Immutable packed suffix pitch, not its live rows.
     * @param computeUnits Actual original CUDA participant's measured SM count.
     */
    [[nodiscard]] static DSparkCommittedQ8Schedule resolve(
        const DeviceNativeQuantisedMatrixDesc &matrix, int physicalRows, int computeUnits);

    /** @return Scratch capacity in FP32 elements, retained only when the exact schedule uses parallel partials. */
    [[nodiscard]] std::size_t partialElements() const noexcept { return geometry_.partialElements; }
    /** @return Actual count of deferred work/control pairs: pack, TC and (if necessary) ascending fold. */
    [[nodiscard]] int deferredSites() const noexcept { return 1 + geometry_.contractionSites(); }
    /** @return Original retained A/partials pitch in rows. */
    [[nodiscard]] int physicalRows() const noexcept { return physicalRows_; }
    /** @return Number of canonical partitions used by the original policy, including legitimate zero partitions. */
    [[nodiscard]] int partitions() const noexcept { return geometry_.partitions; }
    /** @return Whether the original public M1 arithmetic uses its ordered reducer. */
    [[nodiscard]] bool ordered() const noexcept { return geometry_.ordered; }
    /** @return Exact typed capacity and control geometry to authenticate the cold quote. */
    [[nodiscard]] DSparkCommittedQ8Geometry geometry() const noexcept { return geometry_; }
    /** @return Whether the exact original immutable prepared matrix has been retained. */
    [[nodiscard]] bool matches(const DeviceNativeQuantisedMatrixDesc &matrix) const noexcept;

private:
    /** @brief Pin original codebook representation and shape to the derived typed counts. */
    DSparkCommittedQ8Schedule(DeviceNativeQuantisedMatrixDesc matrix, int pitch, DSparkCommittedQ8Geometry geometry)
        : matrix_(matrix), physicalRows_(pitch), geometry_(geometry) {}

    DeviceNativeQuantisedMatrixDesc matrix_;
    int physicalRows_;
    DSparkCommittedQ8Geometry geometry_;
};

/** @brief Borrow an already admitted Q8_0 contraction's true input/output and ordered partial storage. */
struct DSparkCommittedQ8Contraction
{
    DeviceNativeQuantisedMatrixDesc weight;
    const std::int8_t *quantized;
    const float *scales;
    float *output;
    float *partials;
    std::size_t quantizedElements, scaleElements, outputElements, partialElements;
};

/** @brief The physical planes published by a committed contraction before downstream epilogue work. */
struct DSparkCommittedQ8TileOutput
{
    const float *data; ///< Completed FP32 rows or partition-major planes at the original retained pitch.
    int planes;        ///< One for finalized rows; otherwise the exact canonical ordered partition count.
};

/**
 * @brief Record only the TC producer for a consumer that owns the canonical ordered fold.
 * @param rows The exact original counted suffix and immutable physical pitch.
 * @param schedule The original M1 arithmetic schedule.
 * @param operand Bound activation, prepared weight, and destination intervals.
 * @param device Exact owning CUDA ordinal.
 * @param stream Explicit original capture stream.
 * @return Ordered output plane binding valid only after this producer.
 */
[[nodiscard]] DSparkCommittedQ8TileOutput recordDSparkCommittedQ8Tiles(
    DSparkCommittedQ8Rows rows, const DSparkCommittedQ8Schedule &schedule,
    const DSparkCommittedQ8Contraction &operand, int device, void *stream);

/**
 * @brief Emit the owning Q8_0 shard's original TC arithmetic and any required ordered fold.
 * @param rows The exact same suffix publication used to gate the pack.
 * @param schedule Original immutable canonical partition and physical pitch plan.
 * @param operand Bound arena/workspace intervals and original immutable weight.
 * @param device Exact CUDA worker ordinal from the admitted prepared projection.
 * @param stream Explicit owned CUDA capture stream consuming the completed pack.
 */
void recordDSparkCommittedQ8Contraction(DSparkCommittedQ8Rows rows, const DSparkCommittedQ8Schedule &schedule,
    const DSparkCommittedQ8Contraction &operand, int device, void *stream);
} // namespace llaminar2::cuda

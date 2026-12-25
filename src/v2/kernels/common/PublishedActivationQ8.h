/**
 * @file PublishedActivationQ8.h
 * @brief INT8 rows that a producer wrote for the projection right after it.
 *
 * A quantized projection reads its input as INT8 blocks of 32 with one scale each. A normalization or
 * gate in front of it has every value in registers and can write those blocks itself. It writes them to
 * the memory in which the projection would quantize, and records here what they are.
 *
 * The record exists only while stages are submitted or recorded, on the thread that does it. A
 * replayed graph has the order of the two kernels and never looks here. The projection takes exactly the
 * rows it would have written: same source, shape, stream and memory. Anything else is an error, because
 * it would overwrite rows that nobody has read, or read rows of something else.
 */
#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>

namespace llaminar2
{
/** @brief How a block of 32 values becomes INT8. The readers differ, and so do the bytes. */
enum class ActivationQ8Format : std::uint8_t
{
    Dense,  ///< Of dense projections: the scale is an FP32 value.
    Expert, ///< Of routers and routed experts: the scale is rounded to 16 bits (DeviceQ8ActivationNumericalContract.h).
};
/** @brief Where the INT8 form of rows x columns activations goes. Passed to kernels by value. */
struct ActivationQ8Target
{
    std::int8_t *codes = nullptr;  ///< rows x columns.
    float *scales = nullptr;       ///< rows x columns / 32.
    std::int32_t *sums = nullptr;  ///< columns / 32 x rows; for weights with a zero point. Null writes none.
    int rows = 0;
    int columns = 0;
    ActivationQ8Format format = ActivationQ8Format::Dense;
};

class PublishedActivationQ8 final
{
public:
    /** @brief Record rows that a kernel on @p stream has just been told to write. */
    static void publish(const float *source, const ActivationQ8Target &target, void *stream)
    {
        const bool unread = std::exchange(pending_, std::nullopt).has_value();
        if (unread) throw std::logic_error("Published INT8 activations were never read by their projection");
        if (!source || !stream || !target.codes || !target.scales || target.rows <= 0 || target.columns <= 0 || target.columns % 32)
            throw std::invalid_argument("Published INT8 activations need complete rows of 32-value blocks");
        pending_ = Record{source, target, stream};
    }
    /**
     * @brief Take the rows instead of quantizing @p source into the given memory.
     * @param sums The projection's memory for block sums, or null when its weights need none.
     * @return False when nothing is published; the caller then quantizes.
     * @throws std::logic_error When rows are published that are not exactly these.
     */
    static bool take(const float *source, const std::int8_t *codes, const float *scales, const std::int32_t *sums,
                     int rows, int columns, void *stream, ActivationQ8Format format = ActivationQ8Format::Dense)
    {
        const auto record = std::exchange(pending_, std::nullopt);
        if (!record) return false;
        const auto &t = record->target;
        if (record->source != source || record->stream != stream || t.codes != codes || t.scales != scales ||
            t.rows != rows || t.columns != columns || t.format != format || (sums && t.sums != sums))
            throw std::logic_error("Published INT8 activations do not belong to the projection that follows them");
        return true;
    }
    /** @brief Refuse to reuse the memory of rows that still wait for their projection. */
    static void requireNoneUnread()
    {
        if (std::exchange(pending_, std::nullopt))
            throw std::logic_error("Another INT8 producer would overwrite published activations");
    }
    /** @return Whether rows wait for their projection. */
    static bool pending() noexcept { return pending_.has_value(); }
    /** @brief Forget what a failed recording left behind. */
    static void discard() noexcept { pending_.reset(); }

private:
    struct Record { const float *source; ActivationQ8Target target; void *stream; };
    inline static thread_local std::optional<Record> pending_;
};
} // namespace llaminar2

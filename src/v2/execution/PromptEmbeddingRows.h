/**
 * @file PromptEmbeddingRows.h
 * @brief Request-owned replacement embedding rows for prompt positions (multimodal input).
 *
 * A multimodal request carries rows produced outside the text graph (for
 * DeepSeek-V4 vision: the learned image-sentinel vectors and the encoded image
 * patches) together with a per-position map naming which row replaces the
 * token embedding at that prompt position. The request layer builds this once;
 * the participant admits it with the request's other inputs, and the model's
 * embedding graph applies it. The value is immutable after construction and
 * shared by the request pipeline, so admission never copies or mutates it.
 *
 * The rows have exactly one source (PromptEmbeddingRowSource):
 *  - Host: @ref PromptEmbeddingRows::rows holds the FP32 rows; a GPU
 *    participant uploads them in its request-admission H2D;
 *  - Device: @ref PromptEmbeddingRows::device_rows carries host-prepared image
 *    inputs and the producer that writes the rows directly into the
 *    participant's bank on its request-admission stream (GPU vision tower);
 *    no image row crosses the host boundary.
 * valid() rejects a value that names both sources or neither consistently.
 *
 * Every bank row has a content hash (rowContentHash), which prefix-cache keys
 * use instead of token ids at replaced positions: host rows hash their exact
 * FP32 bytes, device rows carry the hash the producer's request layer derived
 * from the image inputs.
 */
#pragma once

#include "PromptEmbeddingDeviceEncoder.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace llaminar2
{
/** @brief Where a request's replacement rows are produced. */
enum class PromptEmbeddingRowSource : std::uint8_t
{
    Host,   ///< FP32 rows in PromptEmbeddingRows::rows.
    Device, ///< Rows produced in the bank by PromptEmbeddingRows::device_rows.
};

/** @brief Deferred device-produced rows: the producer and its host-prepared inputs. */
struct PromptEmbeddingDeviceRows
{
    std::shared_ptr<const IPromptEmbeddingDeviceEncoder> encoder; ///< Producer on the participant's GPU.
    std::vector<PromptImagePatches> images;                        ///< Inputs in bank-row order.
    std::size_t row_count = 0;                                     ///< Learned rows + every image slot.
    std::vector<std::uint64_t> row_hashes;                         ///< Content hash per bank row [row_count].

    /** @return Whether the rows tile [0, row_count) exactly: learned rows, then each image in order. */
    [[nodiscard]] bool valid(int width) const noexcept
    {
        if (!encoder || encoder->width() != width || row_hashes.size() != row_count) return false;
        std::size_t next = encoder->learnedRowCount();
        for (const auto &image : images)
        {
            if (image.bank_row != next || image.slotCount() == 0 || image.slotCount() > row_count - next ||
                next > row_count)
                return false;
            next += image.slotCount();
        }
        return next == row_count;
    }
};

/** @brief Immutable replacement rows and their prompt-position map. */
struct PromptEmbeddingRows
{
    int width = 0;                          ///< Row width (the model's d_model).
    std::vector<float> rows;                ///< Host source: [rowCount(), width] replacement rows (empty for Device).
    /** Host source: hash per row that the request layer took from the images; empty to hash the FP32 bytes. */
    std::vector<std::uint64_t> host_row_hashes;
    /** Device source: deferred rows written into the bank at admission (null for Host). */
    std::shared_ptr<const PromptEmbeddingDeviceRows> device_rows;
    /**
     * @brief Per prompt position: replacement row index + 1, or 0 to keep the token embedding.
     * @details Covers the whole prompt (index = absolute position). Model graphs
     * may restrict replacement further, e.g. to sentinel token ids.
     */
    std::vector<std::int32_t> position_rows;
    /**
     * @brief Prompt [begin, end) ranges one prefill chunk must hold whole.
     * @details Model-declared (DeepSeek-V4: each image block START..END, which
     * attends bidirectionally). Sorted and disjoint.
     */
    std::vector<std::pair<int, int>> atomic_spans;

    /** @return The single source of the rows. */
    PromptEmbeddingRowSource source() const noexcept
    {
        return device_rows ? PromptEmbeddingRowSource::Device : PromptEmbeddingRowSource::Host;
    }

    /** @return Number of replacement rows. */
    std::size_t rowCount() const noexcept
    {
        if (device_rows) return device_rows->row_count;
        return width > 0 ? rows.size() / static_cast<std::size_t>(width) : 0;
    }

    /**
     * @brief Content hash of one bank row (row index, not map value).
     * @details Host rows: host_row_hashes, or FNV-1a over the exact FP32 bytes.
     * Device rows: the request layer's hash of the producing inputs. Equal content yields equal
     * hashes; the caller must pass row < rowCount() of a valid() value.
     */
    std::uint64_t rowContentHash(std::size_t row) const noexcept
    {
        if (device_rows) return device_rows->row_hashes[row];
        if (!host_row_hashes.empty()) return host_row_hashes[row];
        std::uint64_t hash = 1469598103934665603ull;
        const auto *byte = reinterpret_cast<const unsigned char *>(rows.data() + row * static_cast<std::size_t>(width));
        for (std::size_t i = 0; i < static_cast<std::size_t>(width) * sizeof(float); ++i)
            hash = (hash ^ byte[i]) * 1099511628211ull;
        return hash;
    }

    /** @return Whether the geometry is self-consistent (every map entry names a real row). */
    bool valid() const noexcept
    {
        if (width <= 0) return false;
        if (device_rows ? (!rows.empty() || !host_row_hashes.empty() || !device_rows->valid(width))
                        : rows.size() % static_cast<std::size_t>(width) != 0 ||
                              (!host_row_hashes.empty() && host_row_hashes.size() != rowCount()))
            return false;
        for (const auto v : position_rows)
            if (v < 0 || static_cast<std::size_t>(v) > rowCount()) return false;
        int previous_end = 0;
        for (const auto &[begin, end] : atomic_spans)
        {
            if (begin < previous_end || end <= begin || static_cast<std::size_t>(end) > position_rows.size())
                return false;
            previous_end = end;
        }
        return true;
    }
};

/**
 * @brief What identifies a prompt with replaced rows in the prefix cache.
 * @details Every image uses the same sentinel ids. Each position whose
 * embedding is replaced by a prompt row is keyed instead by an FNV-1a hash of
 * its sentinel id and the row's content hash (rowContentHash), mapped to a
 * negative id that no vocabulary token uses. Forwards always consume the real
 * tokens; only lookup and harvest use this vector, so equal images share
 * prefix state and different images never do.
 * @param tokens Real prompt token ids.
 * @param rows The request's replacement rows and position map.
 * @return Same length as @p tokens.
 */
[[nodiscard]] inline std::vector<std::int32_t> promptEmbeddingPrefixKeyTokens(
    const std::vector<std::int32_t> &tokens, const PromptEmbeddingRows &rows)
{
    std::vector<std::int32_t> keyed = tokens;
    for (std::size_t position = 0; position < rows.position_rows.size() && position < keyed.size(); ++position)
    {
        const std::int32_t row = rows.position_rows[position];
        if (row <= 0) continue;
        std::uint64_t hash = 1469598103934665603ull;
        const auto mix = [&hash](const void *data, std::size_t bytes) {
            const auto *byte = static_cast<const unsigned char *>(data);
            for (std::size_t i = 0; i < bytes; ++i) hash = (hash ^ byte[i]) * 1099511628211ull;
        };
        const std::uint64_t content = rows.rowContentHash(static_cast<std::size_t>(row - 1));
        mix(&keyed[position], sizeof(std::int32_t));
        mix(&content, sizeof(content));
        keyed[position] = -1 - static_cast<std::int32_t>(hash % 2147483646ull);
    }
    return keyed;
}

/** @return @p end, or the start of the span that a cut at @p end would divide. @p spans are sorted and disjoint. */
[[nodiscard]] inline int promptEmbeddingCut(std::span<const std::pair<int, int>> spans, int end) noexcept
{
    for (const auto &[first, last] : spans)
        if (first < end && end < last) return first;
    return end;
}

/**
 * @brief Prepare replacement rows for the uncomputed suffix of an admitted request.
 * @param rows The original valid payload, already used in the full prompt cache key.
 * @param frontier Number of tokens successfully restored by the runner.
 * @return Payload with absolute positions and only live suffix rows/producers, or null
 *         when none are live. A cold request borrows the unchanged original payload.
 * @throws std::invalid_argument If the frontier would split an atomic image span.
 */
[[nodiscard]] inline std::shared_ptr<const PromptEmbeddingRows> promptEmbeddingSuffix(
    const std::shared_ptr<const PromptEmbeddingRows> &rows, std::size_t frontier)
{
    if (!rows) return {};
    if (!rows->valid()) throw std::invalid_argument("Prompt-embedding suffix requires a valid original payload");
    if (frontier == 0) return rows;
    for (const auto &[begin, end] : rows->atomic_spans)
        if (static_cast<std::size_t>(begin) < frontier && frontier < static_cast<std::size_t>(end))
            throw std::invalid_argument("Prompt-embedding restore frontier splits an atomic span");
    if (frontier >= rows->position_rows.size() ||
        std::none_of(rows->position_rows.begin() + frontier, rows->position_rows.end(),
                     [](auto row) { return row != 0; }))
        return {};
    auto suffix = std::make_shared<PromptEmbeddingRows>();
    suffix->width = rows->width;
    suffix->position_rows.resize(rows->position_rows.size());
    for (const auto &[begin, end] : rows->atomic_spans)
    {
        if (static_cast<std::size_t>(end) > frontier)
            suffix->atomic_spans.emplace_back(begin, end);
    }
    // Map entries keep absolute token positions, but the live bank has its
    // own compact row indices. Zero means no replacement in either map.
    std::vector<std::int32_t> remap(rows->rowCount() + 1);
    for (std::size_t pos = frontier; pos < rows->position_rows.size(); ++pos)
        if (const auto row = rows->position_rows[pos]; row != 0) remap[row] = -1;
    if (const auto &source = rows->device_rows)
    {
        auto device = std::make_shared<PromptEmbeddingDeviceRows>();
        device->encoder = source->encoder;
        const auto learned = source->encoder->learnedRowCount();
        device->row_hashes.assign(source->row_hashes.begin(), source->row_hashes.begin() + learned);
        for (std::size_t r = 1; r <= learned; ++r)
            remap[r] = static_cast<std::int32_t>(r);
        for (const auto &image : source->images)
        {
            const auto first = image.bank_row;
            const auto last = first + image.slotCount();
            // Tower attention is over the complete image. Keep the whole
            // producer only if the suffix actually names one of its slots.
            if (std::none_of(remap.begin() + first + 1, remap.begin() + last + 1,
                             [](auto v) { return v == -1; })) continue;
            const auto next = device->row_hashes.size();
            device->images.push_back(image);
            device->images.back().bank_row = next;
            device->row_hashes.insert(device->row_hashes.end(),
                source->row_hashes.begin() + first, source->row_hashes.begin() + last);
            for (std::size_t r = first; r < last; ++r)
                remap[r + 1] = static_cast<std::int32_t>(next + r - first + 1);
        }
        device->row_count = device->row_hashes.size();
        suffix->device_rows = std::move(device);
    }
    else
    {
        for (std::size_t r = 1; r < remap.size(); ++r)
        {
            if (remap[r] != -1) continue;
            remap[r] = static_cast<std::int32_t>(suffix->rowCount() + 1);
            const auto begin = rows->rows.begin() + (r - 1) * rows->width;
            suffix->rows.insert(suffix->rows.end(), begin, begin + rows->width);
        }
    }
    for (std::size_t pos = frontier; pos < rows->position_rows.size(); ++pos)
        suffix->position_rows[pos] = remap[rows->position_rows[pos]];
    if (!suffix->valid()) throw std::logic_error("Prompt-embedding suffix lost its original live geometry");
    return suffix;
}
} // namespace llaminar2

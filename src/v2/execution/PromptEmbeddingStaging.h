/**
 * @file PromptEmbeddingStaging.h
 * @brief Participant-owned staging of one request's prompt-embedding map and rows.
 *
 * A participant's prompt-embedding bank persists across requests: the arena
 * map names, per absolute prompt position, which bank row replaces the token
 * embedding (0 keeps the token). Each request therefore rewrites the map
 * prefix that the previous request named, then names its own rows; a text
 * request stages no rows and only clears the previous prefix. This class owns
 * that sequence for one participant. The orchestrator writes the prepared
 * words into the bank (host-owned CPU storage directly; GPU storage in the
 * request-admission H2D on the admission stream) and then marks them
 * published. Device-produced rows (PromptEmbeddingRowSource::Device) follow
 * the same map lifecycle; only the row writer differs (the producer encodes
 * them into the bank on the admission stream).
 *
 * A request can be staged and then fail before its words reach the bank.
 * The clearing extent therefore follows what was actually published, not
 * what was last staged: otherwise a failed short request would hide a longer
 * published map from every later request.
 *
 * The class holds no device state, so the image -> text -> image map-reset
 * contract can be tested without a model or accelerator.
 */
#pragma once

#include "PromptEmbeddingRows.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace llaminar2
{
/** @brief Admitted geometry of a participant's prompt-embedding bank. */
struct PromptEmbeddingBankGeometry
{
    int width = 0;               ///< Row width (d_model).
    std::size_t row_capacity = 0; ///< Bank rows.
    std::size_t map_capacity = 0; ///< Map positions (the admitted context).
};

/** @brief One participant's request-to-request prompt-embedding map lifecycle. */
class PromptEmbeddingStaging
{
public:
    /**
     * @brief Prepare the next request's map words and rows.
     * @param rows This request's rows, or null for a text request.
     * @param bank The participant's admitted bank geometry.
     * @return False, with no state change, when non-null rows are malformed or
     *         exceed the bank; the previous request's map stays owed.
     * @details The prepared words cover [0, max(published extent, this extent)):
     * every position a published request named is cleared, then this
     * request's positions are named. Words staged for a request that never
     * published are discarded.
     */
    [[nodiscard]] bool stage(std::shared_ptr<const PromptEmbeddingRows> rows, const PromptEmbeddingBankGeometry &bank)
    {
        if (rows && (!rows->valid() || rows->width != bank.width || rows->rowCount() > bank.row_capacity ||
                     rows->position_rows.size() > bank.map_capacity))
            return false;
        const std::size_t extent = rows ? rows->position_rows.size() : 0;
        map_words_.assign(std::max(published_extent_, extent), 0);
        if (rows)
            std::copy(rows->position_rows.begin(), rows->position_rows.end(), map_words_.begin());
        named_extent_ = extent;
        rows_ = std::move(rows);
        pending_ = !map_words_.empty();
        return true;
    }

    /** @return Words to write at map positions [0, size()); empty when nothing is owed. */
    [[nodiscard]] const std::vector<std::int32_t> &mapWords() const noexcept { return map_words_; }
    /** @return This request's rows to write at bank row 0, or null for a text request. */
    [[nodiscard]] const PromptEmbeddingRows *rows() const noexcept { return rows_.get(); }
    /** @return Whether the bank still owes this request's words. */
    [[nodiscard]] bool pending() const noexcept { return pending_; }
    /** @return Map positions this request names. */
    [[nodiscard]] std::size_t namedExtent() const noexcept { return named_extent_; }

    /**
     * @brief Record that this request's map words were enqueued into the bank.
     * @details Called right after the map write is submitted, before the row
     * producer or peer collective. If admission then fails, the request stays
     * owed, but every later request must also clear the positions this one
     * may already have named on device: the clearing extent becomes the union.
     */
    void markMapEnqueued() noexcept
    {
        published_extent_ = std::max(published_extent_, named_extent_);
    }

    /**
     * @brief Record that the words and rows reached the bank.
     * @param retain_rows Keep the rows (host rows, or a device producer's
     *        host inputs) as the source of asynchronous admission work until
     *        the next stage(); a synchronous host write releases them.
     */
    void markPublished(bool retain_rows) noexcept
    {
        pending_ = false;
        published_extent_ = named_extent_;
        if (!retain_rows) rows_.reset();
    }

private:
    std::shared_ptr<const PromptEmbeddingRows> rows_;
    std::vector<std::int32_t> map_words_;
    std::size_t named_extent_ = 0;     ///< Positions the staged request names.
    std::size_t published_extent_ = 0; ///< Positions the bank may still name (last publication).
    bool pending_ = false;
};
} // namespace llaminar2

/**
 * @file ServingBodySource.h
 * @brief The model as the window of a GPU serving session sees it.
 */
#pragma once

#include "kernels/common/ServingDraftTypes.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace llaminar2
{
class IGPUGraphCapture;
class IPagedBodyRecorder;
namespace serving_step { struct Window; }

/** @brief One body that a window needs. */
struct ServingBodyRequest
{
    enum class Kind
    {
        Model,        ///< Leaves logits and hidden rows.
        Predictor,    ///< One row of each request, from its token and the hidden row before it. Leaves logits and hidden rows too.
        PredictorKV,  ///< The KV of the predictor for the rows of a body of the model. Leaves nothing else.
    };
    Kind kind = Kind::Model;
    int rows = 0;                              ///< Exact.
    int width = 1;                             ///< Consecutive rows of each request: more than one for drafts. A piece has all rows from one.
    int seats = 0;                             ///< Of the session: the most requests of any body.
    int most_rows = 0;                         ///< Of any body that leaves logits for each row.
    bool piece = false;                        ///< A part of one prompt, which only leaves the logits of its last row.
    const std::int32_t *tokens = nullptr;      ///< Device rows, as @c positions.
    const std::int32_t *positions = nullptr;
    IPagedBodyRecorder *pages = nullptr;       ///< Append and attention of this body.
    void *stream = nullptr;
    const serving_step::Window *window = nullptr; ///< Device window state, for block-drafter undo and kept-row compaction.
    std::int32_t *sampled = nullptr;              ///< Device sampled output slots, written directly by a block drafter.
    serving_drafts::KeptRows kept{};              ///< Device scratch for compacting kept rows behind a drafted decode body.
    int proposals = 0;                            ///< Proposals written by a block drafter (<= block_drafts).
    /** @return Requests of the body. */
    int requests() const noexcept { return piece ? 1 : rows / width; }
};
struct ServingBody
{
    const IGPUGraphCapture *capture = nullptr; ///< Complete; owned by the source.
    const float *logits = nullptr;             ///< Of each row, or of the last row of a piece.
    const float *hidden = nullptr;             ///< Of each row, for the predictor; null if the model has none.
    bool compact_argmax = false;               ///< True when logits holds [val, int_as_float(id)] for 1-row argmax.
    const float *confidence = nullptr;         ///< Optional device raw confidence logits from a block drafter (requests x most_drafts).
};
class IServingBodySource
{
public:
    virtual ~IServingBodySource() = default;
    /** @return Device memory from which the predictor reads the hidden row before each of its rows; null if there is no room for @p rows. */
    virtual float *pairRows(int rows) { (void)rows; return nullptr; }
    /**
     * @brief Bring the image rows of the next prompt to the device, ordered on @p stream. All cards of a session do it at the same time.
     * @param rows Null for a prompt without images: then no token of it is replaced.
     */
    virtual bool admitPromptRows(std::shared_ptr<const struct PromptEmbeddingRows> rows, void *stream, std::string &error)
    {
        (void)rows; (void)stream;
        error = "this model takes no images";
        return false;
    }
    /** @brief Capture a body once. @return Nothing, with the reason, if the model cannot give it. */
    virtual std::optional<ServingBody> captureServingBody(const ServingBodyRequest &request, std::string &error) = 0;
};
} // namespace llaminar2

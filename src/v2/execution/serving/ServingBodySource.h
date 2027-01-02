/**
 * @file ServingBodySource.h
 * @brief The model as the window of a GPU serving session sees it.
 */
#pragma once

#include "kernels/common/ServingDraftTypes.h"

#include <cstdint>
#include <functional>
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
    std::optional<std::uint32_t> hosted{};     ///< Instead of @c capture: the body needs the host while it runs, see IServingBodySource::launchHostedBody().
    std::size_t kernels = 0;                   ///< Of a hosted body; a capture counts its own.
};
/** @brief One launch of a body that needs the host. */
struct HostedServingLaunch
{
    std::uint32_t body = 0;                    ///< ServingBody::hosted.
    bool piece = false;
    int requests = 0, rows = 0;                ///< As captured.
    void *stream = nullptr;                    ///< Of the window.
    std::function<bool()> behind{};            ///< Enqueues what follows the body on @c stream, while the host still serves it.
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
    /**
     * @brief Launch a body with ServingBody::hosted and serve it until the host has nothing left to do for it.
     *
     * All cards of a group launch the same body at the same time. The launch belongs to the step that the owner of the host side
     * has open (IServingHostSteps).
     * @return False with the reason, or an exception, if the launch or the work of the host failed. The session cannot go on then.
     */
    virtual bool launchHostedBody(const HostedServingLaunch &launch, std::string &error)
    {
        (void)launch;
        error = "this model has no bodies that need the host";
        return false;
    }
    /**
     * @brief Another card of the group failed: end the waits of launchHostedBody() for this card's GPU, which cannot continue alone.
     * Called from another thread while a launch runs, or before it. No body can be launched afterwards.
     */
    virtual void abandonHostedBodies() noexcept {}
};
} // namespace llaminar2

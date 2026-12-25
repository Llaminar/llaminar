/**
 * @file ServingBodySource.h
 * @brief The model as the window of a GPU serving session sees it.
 */
#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace llaminar2
{
class IGPUGraphCapture;
class IPagedBodyRecorder;

/** @brief One body of the model that a window needs. */
struct ServingBodyRequest
{
    int rows = 0;                              ///< Exact.
    int seats = 0;                             ///< Of the session: the most requests of any body.
    bool piece = false;                        ///< Consecutive rows of one request; otherwise one row of each of @c rows requests.
    const std::int32_t *tokens = nullptr;      ///< Device rows, as @c positions.
    const std::int32_t *positions = nullptr;
    IPagedBodyRecorder *pages = nullptr;       ///< Append and attention of this body.
    void *stream = nullptr;
};
struct ServingBody
{
    const IGPUGraphCapture *capture = nullptr; ///< Complete; owned by the source.
    const float *logits = nullptr;             ///< Where it leaves the logits: of each request, or of the last row of a piece.
};
class IServingBodySource
{
public:
    virtual ~IServingBodySource() = default;
    /** @brief Capture a body once. @return Nothing, with the reason, if the model cannot give it. */
    virtual std::optional<ServingBody> captureServingBody(const ServingBodyRequest &request, std::string &error) = 0;
};
} // namespace llaminar2

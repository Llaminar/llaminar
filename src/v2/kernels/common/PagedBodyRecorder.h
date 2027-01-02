/**
 * @file PagedBodyRecorder.h
 * @brief What the graph of one captured serving body needs to use the page pool of a GPU.
 *
 * A body is captured once for an exact number of rows: one token of each of n requests, or one piece of a
 * prompt. Which requests, seats and positions these rows have is device data that the first kernel of the body
 * writes. The recorder holds only addresses and geometry, so nothing in a captured body depends on a request.
 */
#pragma once

#include "kernels/common/PagedAttentionGeometry.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace llaminar2
{
/** @brief Memory of a session for a model that keeps its attention state itself, in the order in which it declares it (ModelServingState). */
struct PagedModelState
{
    struct Section { std::uint8_t *rows; std::uint32_t row_bytes, row_tokens; }; ///< Rows of one kind in frame zero.
    std::vector<Section> sections;
    std::vector<float *> regions;                    ///< Each has a place for every seat.
    const serving_pages::PageEntry *table = nullptr; ///< seats x pages_per_request.
    std::uint64_t frame_bytes = 0;
    std::uint32_t pages_per_request = 0, page_tokens = 0, seats = 0;
};

/** @brief The device memory and geometry one body is captured with. The runner owns all of it. */
struct PagedBodyBinding
{
    std::vector<paged_attention::Layer> layers;      ///< Attention layers in page section order. Empty with @c model.
    const paged_attention::DecodeWork *decode = nullptr; ///< Set for a body of several requests with @c width rows each.
    const paged_attention::PrefillWork *piece = nullptr; ///< Set for a piece of one prompt. Exactly one of both is set.
    paged_attention::SummaryBank summaries{};        ///< Shared by all layers: they run one after another.
    const std::uint32_t *seats = nullptr;            ///< Seat of each request (or of each row when row_req_first is set), for recurrent state.
    const std::uint8_t *row_req_first = nullptr;     ///< Optional per-row first index of its request (mixed-width block verification).
    const std::uint8_t *row_req_width = nullptr;     ///< Optional per-row width of its request (mixed-width block verification).
    const std::int32_t *live_rows = nullptr;         ///< Optional device live-row count word for a counted decode body (null = exact @c rows).
    int rows = 0;                                    ///< Exact rows of the body (or capacity when @c live_rows is set).
    int width = 1;                                   ///< Rows of each request in a decode body. More than one: they are drafts, and the recurrent state waits.
    bool attends = true;                             ///< False: the body only writes KV rows.
    bool predictor = false;                          ///< The layers are those of the predictor, not of the model.
    std::optional<PagedModelState> model{};          ///< Instead of layers. The kernels of the model record its attention, not the recorder.
};

/** @brief Records the append and the attention of each layer of one body, in layer order. */
class IPagedBodyRecorder
{
public:
    virtual ~IPagedBodyRecorder() = default;
    /** @return Part of the identity of a captured graph. An address could come back in a later session, this does not. */
    std::uint64_t captureIdentity() const noexcept { return identity_; }
    /** @return The binding every launch of this body uses. */
    virtual const PagedBodyBinding &binding() const noexcept = 0;
    /**
     * @brief Record the append of FP32 rows (rows x KV heads x width).
     * @param stream The exact stream of the capture; null is refused.
     * @return Empty on success, otherwise the reason.
     */
    [[nodiscard]] virtual std::string append(int layer, const float *K, const float *V, void *stream) = 0;
    /** @brief Record the attention of a layer after its append. Q and @p out are rows x query heads x width. */
    [[nodiscard]] virtual std::string attend(int layer, const float *Q, float *out, void *stream) = 0;
    /** @brief Mark a sparse attention layer whose own kernel recorded attention after its append. */
    [[nodiscard]] virtual std::string markSparseAttended(int layer) = 0;
    /** @return Whether each layer recorded its append, and its attention if the body attends, exactly once. */
    [[nodiscard]] virtual bool complete() const noexcept = 0;

protected:
    IPagedBodyRecorder() noexcept : identity_(++last_identity_) {}

private:
    inline static std::atomic<std::uint64_t> last_identity_{0};
    const std::uint64_t identity_;
};

/** @return Empty if the binding describes one body, otherwise the reason. Shared by all backends. */
[[nodiscard]] std::string validatePagedBodyBinding(const PagedBodyBinding &binding);

/** @return A recorder for a graph that only declares its memory. It has the geometry of a body and records nothing. */
[[nodiscard]] std::unique_ptr<IPagedBodyRecorder> declarePagedBody(std::vector<paged_attention::Layer> layers, int rows, bool piece, int width = 1, bool attends = true, bool predictor = false);
/** @brief The same for a model that keeps its attention state itself. @param model Its sections and regions; the addresses need not be memory. */
[[nodiscard]] std::unique_ptr<IPagedBodyRecorder> declarePagedBody(PagedModelState model, int rows, bool piece, int width = 1, bool attends = true, bool predictor = false, bool mixed = false, bool counted = false);

#if defined(HAVE_CUDA)
/** @throws std::invalid_argument for a binding that the CUDA page kernels cannot run. */
[[nodiscard]] std::unique_ptr<IPagedBodyRecorder> createCUDAPagedBodyRecorder(PagedBodyBinding binding);
#endif
} // namespace llaminar2

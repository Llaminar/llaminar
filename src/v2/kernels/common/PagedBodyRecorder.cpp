/**
 * @file PagedBodyRecorder.cpp
 * @brief The checks of a serving body that do not depend on a backend.
 */
#include "kernels/common/PagedBodyRecorder.h"

#include <stdexcept>
#include <utility>

namespace llaminar2
{
std::string validatePagedBodyBinding(const PagedBodyBinding &b)
{
    if (b.layers.empty() == !b.model) return "a serving body has either attention layers or the state of a model";
    if (const auto &m = b.model)
    {
        if (m->sections.empty() || m->regions.empty() || !m->table || !m->frame_bytes || !m->pages_per_request || !m->page_tokens) return "the state of the model is incomplete";
        for (const auto &s : m->sections)
            if (!s.rows || !s.row_bytes || !s.row_tokens || m->page_tokens % s.row_tokens) return "a page cuts a row of the model";
        for (const auto *region : m->regions)
            if (!region) return "a region of the model has no memory";
    }
    if (!b.decode == !b.piece) return "a serving body is either one token of several requests or one piece of a prompt";
    if (b.rows <= 0) return "a serving body needs rows";
    if (b.width <= 0 || b.rows % b.width || (b.piece && b.width != 1)) return "a serving body has the same number of rows for each request";
    if ((b.row_req_first != nullptr) != (b.row_req_width != nullptr)) return "a mixed-width serving body needs both row_req_first and row_req_width";
    if (b.row_req_first && (b.piece || b.width != 1)) return "a mixed-width serving body must be a decode body with width 1";
    if (b.live_rows && b.piece) return "only a decode body takes a separate live-row count word";
    if (b.decode && b.rows > paged_attention::DecodeWork::kMaxRows) return "a serving body has more requests than one step can hold";
    if (b.decode && b.attends && !b.model && (!b.summaries.sum || !b.summaries.highest || !b.summaries.total)) return "a decode body needs its summary bank";
    if (!b.seats) return "a serving body needs the seats of its requests";
    for (const auto &layer : b.layers)
    {
        const auto &s = layer.section;
        if (!s.pool || !s.table || !s.page_rows || !s.pages_per_request) return "an attention layer has no pages";
        if (layer.heads.queries <= 0 || layer.heads.keys <= 0 || layer.heads.width <= 0 || layer.heads.per_key <= 0)
            return "an attention layer has no heads";
        // The layers share one bank and one control kernel.
        const auto &first = b.layers.front();
        if (layer.heads.groups() != first.heads.groups() || layer.heads.queries != first.heads.queries || layer.heads.width != first.heads.width)
            return "the attention layers of a serving body must have the same heads";
        if (s.pool != first.section.pool || s.table != first.section.table || s.frame_bytes != first.section.frame_bytes)
            return "the attention layers of a serving body must share one page pool";
    }
    return {};
}

namespace
{
class DeclaredPagedBody final : public IPagedBodyRecorder
{
public:
    DeclaredPagedBody(std::vector<paged_attention::Layer> layers, int rows, bool piece, int width, bool attends, bool predictor)
    {
        b_.layers = std::move(layers);
        b_.rows = rows;
        b_.width = width;
        b_.attends = attends;
        b_.predictor = predictor;
        if (piece) b_.piece = &piece_; else b_.decode = &decode_;
        b_.seats = &seat_;
    }
    DeclaredPagedBody(PagedModelState model, int rows, bool piece, int width, bool attends, bool predictor, bool mixed, bool counted)
        : DeclaredPagedBody(std::vector<paged_attention::Layer>{}, rows, piece, width, attends, predictor)
    {
        b_.model = std::move(model);
        if (mixed) { b_.row_req_first = &req_first_; b_.row_req_width = &req_width_; }
        if (counted) b_.live_rows = &live_rows_;
    }
    const PagedBodyBinding &binding() const noexcept override { return b_; }
    std::string append(int, const float *, const float *, void *) override { return "a declared body cannot be recorded"; }
    std::string attend(int, const float *, float *, void *) override { return "a declared body cannot be recorded"; }
    std::string markSparseAttended(int) override { return "a declared body cannot be recorded"; }
    bool complete() const noexcept override { return false; }

private:
    // Only their addresses count: they say which kind of body this is.
    paged_attention::DecodeWork decode_{};
    paged_attention::PrefillWork piece_{};
    std::uint32_t seat_ = 0;
    std::uint8_t req_first_ = 0, req_width_ = 1;
    std::int32_t live_rows_ = 1;
    PagedBodyBinding b_;
};
} // namespace

std::unique_ptr<IPagedBodyRecorder> declarePagedBody(std::vector<paged_attention::Layer> layers, int rows, bool piece, int width, bool attends, bool predictor)
{
    if (layers.empty() || rows <= 0) throw std::invalid_argument("a declared body needs attention layers and rows");
    return std::make_unique<DeclaredPagedBody>(std::move(layers), rows, piece, width, attends, predictor);
}
std::unique_ptr<IPagedBodyRecorder> declarePagedBody(PagedModelState model, int rows, bool piece, int width, bool attends, bool predictor, bool mixed, bool counted)
{
    if (model.sections.empty() || model.regions.empty() || rows <= 0 || width <= 0 || rows % width || (piece && width != 1) || (mixed && (piece || width != 1)) || (counted && piece))
        throw std::invalid_argument("a declared body needs the state of its model and rows");
    return std::make_unique<DeclaredPagedBody>(std::move(model), rows, piece, width, attends, predictor, mixed, counted);
}
} // namespace llaminar2

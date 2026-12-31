/**
 * @file CUDAPagedBodyRecorder.cpp
 * @brief Append and attention of one captured serving body on CUDA.
 */
#include "kernels/common/PagedBodyRecorder.h"
#include "kernels/cuda/paged/CUDAPagedAttention.h"

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

namespace llaminar2
{
namespace
{
class CUDAPagedBodyRecorder final : public IPagedBodyRecorder
{
public:
    explicit CUDAPagedBodyRecorder(PagedBodyBinding binding) : b_(std::move(binding))
    {
        if (auto reason = validatePagedBodyBinding(b_); !reason.empty()) throw std::invalid_argument(reason);
        for (const auto &layer : b_.layers)
            if (!cuda::paged::supported(layer)) throw std::invalid_argument("the CUDA page kernels cannot run this attention layer");
        // Only the number of summaries follows from the histories; every other size is exact at capture.
        // Sparse layers (index_row_bytes > 0) run their own selected attention and never use dense LiveSummaries.
        const bool any_dense = std::ranges::any_of(b_.layers, [](const auto &l) { return l.section.index_row_bytes == 0; });
        const bool any_sparse = std::ranges::any_of(b_.layers, [](const auto &l) { return l.section.index_row_bytes != 0; });
        if (any_dense && any_sparse)
            throw std::invalid_argument("a CUDA paged body cannot mix dense and sparse attention layers");
        const bool dense_layers = any_dense;
        constexpr std::size_t kMost = cuda::paged::LiveSummaries::kMostLayers;
        if (b_.decode && b_.attends && dense_layers)
            for (std::size_t first = 0; first < b_.layers.size(); first += kMost)
                live_.emplace_back(std::min(kMost, b_.layers.size() - first), b_.layers.front().heads.groups(), b_.decode);
    }
    const PagedBodyBinding &binding() const noexcept override { return b_; }

    std::string append(int layer, const float *K, const float *V, void *stream) override
    {
        if (!K || !V || !stream) return "paged append needs its projections and an exact stream";
        if (layer != appended_ || appended_ != attended_ || layer >= static_cast<int>(b_.layers.size())) return "paged append of a layer out of order";
        const auto &l = b_.layers[layer];
        const auto native = static_cast<cudaStream_t>(stream);
        const int blocks = b_.rows * l.heads.keys;
        const auto status = b_.decode ? cuda::paged::append(l, b_.decode, K, V, blocks, native) : cuda::paged::append(l, b_.piece, K, V, blocks, native);
        if (status != cudaSuccess) return std::string("paged append: ") + cudaGetErrorString(status);
        ++appended_;
        if (!b_.attends) ++attended_;
        return {};
    }

    std::string attend(int layer, const float *Q, float *out, void *stream) override
    {
        if (!Q || !out || !stream) return "paged attention needs its operands and an exact stream";
        if (layer != attended_ || appended_ != attended_ + 1) return "paged attention before the append of its layer";
        const auto &l = b_.layers[layer];
        if (l.section.index_row_bytes != 0) return "sparse attention layer must use sparse paged attention, not dense paged attention";
        const auto native = static_cast<cudaStream_t>(stream);
        cudaError_t status;
        if (b_.decode)
        {
            status = live_[static_cast<std::size_t>(layer) / cuda::paged::LiveSummaries::kMostLayers].record(l, Q, b_.summaries, native);
            if (status == cudaSuccess) status = cuda::paged::fold(l, b_.decode, b_.summaries, out, b_.rows * l.heads.queries, native);
        }
        else status = cuda::paged::attend(l, b_.piece, Q, out, paged_attention::prefillTiles(b_.rows) * l.heads.queries, native);
        if (status != cudaSuccess) return std::string("paged attention: ") + cudaGetErrorString(status);
        ++attended_;
        return {};
    }
    std::string markSparseAttended(int layer) override
    {
        if (layer != attended_ || appended_ != attended_ + 1 || layer >= static_cast<int>(b_.layers.size()))
            return "sparse paged attention recorded out of layer order";
        if (b_.layers[layer].section.index_row_bytes == 0)
            return "markSparseAttended called on a non-sparse attention layer";
        ++attended_;
        return {};
    }
    bool complete() const noexcept override { return attended_ == static_cast<int>(b_.layers.size()); }

private:
    PagedBodyBinding b_;
    std::vector<cuda::paged::LiveSummaries> live_; ///< One control kernel for each 32 layers.
    int appended_ = 0, attended_ = 0;
};
} // namespace

std::unique_ptr<IPagedBodyRecorder> createCUDAPagedBodyRecorder(PagedBodyBinding binding)
{
    return std::make_unique<CUDAPagedBodyRecorder>(std::move(binding));
}
} // namespace llaminar2

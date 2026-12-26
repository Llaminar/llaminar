/** @file DeepSeekV4CUDACommittedProjection.cpp @brief See DeepSeekV4CUDACommittedProjection.h. */
#include "DeepSeekV4CUDACommittedProjection.h"

#ifdef HAVE_CUDA
#include "kernels/cuda/deepseek4/CUDADeepSeekV4DSparkCommittedSuffix.h"
#include "tensors/TensorKernels.h"

#include <stdexcept>
#include <string>
#include <vector>

namespace llaminar2::deepseek4
{
namespace
{
namespace backend = ::llaminar2::cuda;

void require(bool valid, const char *why)
{
    if (!valid) throw std::invalid_argument(std::string("DeepSeek-V4 CUDA committed projection: ") + why);
}

/** @return The weights of a prepared BF16 matrix, or nothing if it is something else. */
std::span<const std::uint16_t> floatingWeights(ITensorGemm &engine, const CommittedProjectionQuote &q)
{
    ContiguousFloatingPointWeightDescriptor d{};
    if (!engine.exportContiguousFloatingPointWeights(d) || !d.valid() || d.type != TensorType::BF16 || d.n != q.columns || d.k != q.reduction) return {};
    return {static_cast<const std::uint16_t *>(d.data), static_cast<std::size_t>(d.n) * d.k};
}

backend::DSparkCommittedQ8Contraction contraction(const DeviceNativeQuantisedMatrixDesc &matrix, const CommittedProjectionScratch &s, float *output, int pitch)
{
    return {matrix, s.quant, s.scales, output, s.partials, s.quantBytes, s.scaleBytes / sizeof(float), static_cast<std::size_t>(pitch) * matrix.n,
        s.partialBytes / sizeof(float)};
}
} // namespace

CommittedProjectionQuote CommittedProjectionQuote::of(const GGUFTensorInfo &source, int columns, int reduction, int pitch, int processors)
{
    require(columns > 0 && reduction > 0 && pitch > 0 && processors > 0, "invalid geometry");
    require(source.dimensions == std::vector<std::size_t>{static_cast<std::size_t>(columns), static_cast<std::size_t>(reduction)}, "the matrix has another shape");
    CommittedProjectionQuote q{columns, reduction, pitch, processors, std::nullopt};
    switch (ggufToTensorType(source.type))
    {
    case TensorType::Q8_0: q.q8 = backend::DSparkCommittedQ8Schedule::quote(columns, reduction, pitch, processors); break;
    case TensorType::BF16: break;
    default: throw std::invalid_argument("DeepSeek-V4 CUDA committed projection: " + source.name + " is neither Q8_0 nor BF16; export the drafter with --dense q8_0 or --dense bf16");
    }
    return q;
}

CommittedProjection CommittedProjection::resolve(const CommittedProjectionQuote &quote, ITensorGemm &engine)
{
    CommittedProjection p(quote, engine);
    if (quote.q8)
    {
        require(engine.inspectPreparedNativeQuantisedMatrixDesc(p.matrix_) && p.matrix_.n == quote.columns && p.matrix_.k == quote.reduction,
            "the prepared Q8_0 matrix is missing or has another shape");
        p.schedule_.emplace(backend::DSparkCommittedQ8Schedule::resolve(p.matrix_, quote.pitch, quote.processors));
        require(p.schedule_->geometry() == *quote.q8, "the prepared matrix disagrees with its cold quote");
    }
    else
    {
        p.floating_ = floatingWeights(engine, quote);
        require(!p.floating_.empty(), "the prepared BF16 matrix is missing or has another shape");
    }
    return p;
}

bool CommittedProjection::unchanged() const
{
    if (!schedule_)
    {
        const auto now = floatingWeights(*engine_, quote_);
        return now.data() == floating_.data() && now.size() == floating_.size();
    }
    DeviceNativeQuantisedMatrixDesc now{};
    return engine_->inspectPreparedNativeQuantisedMatrixDesc(now) && schedule_->matches(now);
}

std::uint64_t CommittedProjection::signature() const noexcept
{
    const auto *const weights = schedule_ ? static_cast<const void *>(matrix_.payload) : static_cast<const void *>(floating_.data());
    return reinterpret_cast<std::uintptr_t>(weights) * 31u + (schedule_ ? static_cast<std::uint64_t>(schedule_->partitions()) : 0u);
}

void CommittedProjection::recordPack(CommittedProjectionRows rows, const float *input, const CommittedProjectionScratch &s, int ordinal, void *stream) const
{
    if (!schedule_) throw std::logic_error("DeepSeek-V4 CUDA committed projection: a BF16 matrix takes no packed activation");
    require(rows.pitch == quote_.pitch, "the rows have another pitch than the quote");
    backend::recordDSparkCommittedQ8Activation(backend::DSparkCommittedQ8Rows(rows.live, rows.capacity, rows.pitch),
        {input, s.quant, s.scales, static_cast<std::size_t>(rows.pitch) * quote_.reduction, s.quantBytes, s.scaleBytes / sizeof(float), quote_.reduction}, ordinal, stream);
}

void CommittedProjection::recordFloating(CommittedProjectionRows rows, const float *input, float *output, void *stream, CUDACountedLaunches *chain) const
{
    const auto pitch = static_cast<std::size_t>(rows.pitch);
    const DSparkCommittedBF16Projection projection{floating_, {input, pitch * quote_.reduction}, {output, pitch * quote_.columns}, quote_.columns, quote_.reduction, rows.common};
    recordCUDADeepSeekV4DSparkCommittedBF16({rows.live, rows.capacity, rows.pitch}, std::span{&projection, 1u}, stream, chain);
}

void CommittedProjection::recordRows(CommittedProjectionRows rows, const float *input, const CommittedProjectionScratch &s, float *output, int ordinal, void *stream, CUDACountedLaunches *chain) const
{
    require(rows.pitch == quote_.pitch, "the rows have another pitch than the quote");
    if (!schedule_) return recordFloating(rows, input, output, stream, chain);
    require(!chain, "a Q8_0 contraction sizes its own launches");
    backend::recordDSparkCommittedQ8Contraction(backend::DSparkCommittedQ8Rows(rows.live, rows.capacity, rows.pitch), *schedule_,
        contraction(matrix_, s, output, rows.pitch), ordinal, stream);
}

backend::DSparkCommittedQ8TileOutput CommittedProjection::recordTiles(CommittedProjectionRows rows, const float *input, const CommittedProjectionScratch &s,
    float *output, int ordinal, void *stream, CUDACountedLaunches *chain) const
{
    require(rows.pitch == quote_.pitch, "the rows have another pitch than the quote");
    if (!schedule_)
    {
        recordFloating(rows, input, output, stream, chain);
        return {output, 1};
    }
    require(!chain, "a Q8_0 contraction sizes its own launches");
    return backend::recordDSparkCommittedQ8Tiles(backend::DSparkCommittedQ8Rows(rows.live, rows.capacity, rows.pitch), *schedule_,
        contraction(matrix_, s, output, rows.pitch), ordinal, stream);
}
} // namespace llaminar2::deepseek4
#endif

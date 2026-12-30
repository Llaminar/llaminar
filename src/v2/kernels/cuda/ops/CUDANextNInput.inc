/**
 * @file CUDANextNInput.inc
 * @brief NextN row publishers and joint input, compiled with the native embedding decoders.
 */
#include "CUDANextNInput.h"
#include <cmath>

namespace
{
using llaminar2::deepseek4::CUDANextNCommittedSource;
using llaminar2::deepseek4::CUDANextNJoin;
using llaminar2::deepseek4::CUDANextNProposal;
using llaminar2::deepseek4::CUDANextNRows;
using llaminar2::deepseek4::CUDANextNStepSource;

constexpr unsigned kNextNThreads = 256;

/** @brief Reject cold misuse before a kernel is recorded. */
void requireNextN(bool ok, const char *why)
{
    if (!ok) throw std::invalid_argument(std::string("NextN CUDA input: ") + why);
}

/** @return The exact non-default stream. */
cudaStream_t nextNStream(void *stream)
{
    const auto native = static_cast<cudaStream_t>(stream);
    requireNextN(native && native != cudaStreamLegacy && native != cudaStreamPerThread, "requires an explicit stream");
    return native;
}

/** @brief Turn a failed launch into an error at its recording site. */
void checkNextN(cudaError_t status, const char *what)
{
    if (status != cudaSuccess) throw std::runtime_error(std::string("NextN CUDA ") + what + ": " + cudaGetErrorString(status));
}

/** @brief Validate the committed interval and compact its surviving rows. */
__global__ void nextNCommittedRowsKernel(CUDANextNCommittedSource s, CUDANextNRows out, int hc)
{
    const int full = *s.count;
    if (full < 0 || full > s.capacity) __trap();
    const int first = full ? s.positions[0] : 0;
    if (first < 0 || first > s.contextLimit - full) __trap();
    int begin = max(0, full - s.window);
    if (full && first + begin == 0) ++begin; // Token zero completes no row.
    const int rows = full - begin;
    for (int r = threadIdx.x; r < rows; r += blockDim.x)
    {
        const int source = begin + r, token = s.tokens[source];
        if (s.positions[source] != first + source || token < 0 || token >= s.vocab) __trap();
        out.tokens[r] = token;
        out.positions[r] = first + source - 1;
        out.residuals[r] = source - 1;
    }
    if (threadIdx.x == 0)
    {
        out.counts[0] = rows;
        out.counts[1] = rows * hc;
    }
}

/** @brief Resolve one step's predecessor token and residual from device state. */
__global__ void nextNStepRowKernel(CUDANextNStepSource s, CUDANextNRows out, int hc)
{
    const int frontier = *s.frontier;
    const int token = s.step ? s.proposals[s.step - 1] : *s.anchor;
    if (frontier <= 0 || s.step > s.contextLimit - frontier || token < 0 || token >= s.vocab) __trap();
    out.tokens[0] = token;
    out.positions[0] = frontier - 1 + s.step;
    out.residuals[0] = s.step ? 0 : -1;
    out.counts[0] = 1;
    out.counts[1] = hc;
}

/** @brief Fold one RMS denominator in a fixed order that does not depend on the launch. */
__device__ __forceinline__ float nextNInverseRms(float mine, float *slots, int width, float eps)
{
    slots[threadIdx.x] = mine;
    __syncthreads();
    if (threadIdx.x == 0)
    {
        float sum = 0.f;
        for (unsigned i = 0; i < blockDim.x; ++i) sum = __fadd_rn(sum, slots[i]);
        slots[0] = 1.f / sqrtf(sum / static_cast<float>(width) + eps);
    }
    __syncthreads();
    const float inverse = slots[0];
    __syncthreads();
    return inverse;
}

/** @brief One CTA normalizes the embedding and one residual stream of its row. */
template<TensorType Source>
__global__ __launch_bounds__(kNextNThreads) void nextNJoinKernel(const __grid_constant__ CUDANextNJoin a)
{
    const int live = a.counted ? a.rows.counts[1] : a.capacity * a.hc;
    if (gridDim.x != static_cast<unsigned>(live) || live > a.capacity * a.hc) __trap();
    const int row = static_cast<int>(blockIdx.x) / a.hc, lane = static_cast<int>(blockIdx.x) % a.hc;
    const int token = a.rows.tokens[row], source = a.rows.residuals[row];
    const CUDADSparkDraftInput table{.inputs = {}, .hidden = a.hidden, .hc = a.hc, .embeddingSource = a.embeddingSource,
        .sourceType = a.sourceType, .packedLayout = a.packedLayout, .tables = a.tables, .embedding = nullptr, .trunk = nullptr};
    const auto width = static_cast<size_t>(a.hidden);
    const float *residual = (source < 0 ? a.leading : a.residuals + static_cast<size_t>(source) * a.hc * width) + lane * width;
    float *out = a.output + static_cast<size_t>(blockIdx.x) * 2 * width;
    __shared__ float slots[kNextNThreads];
    float sum = 0.f;
    for (int d = threadIdx.x; d < a.hidden; d += blockDim.x)
    {
        const float v = draftEmbeddingColumn<Source>(table, token, d);
        sum = __fadd_rn(sum, __fmul_rn(v, v));
    }
    float inverse = nextNInverseRms(sum, slots, a.hidden, a.normEps);
    for (int d = threadIdx.x; d < a.hidden; d += blockDim.x)
        out[d] = draftEmbeddingColumn<Source>(table, token, d) * inverse * a.embeddingGain[d];
    sum = 0.f;
    for (int d = threadIdx.x; d < a.hidden; d += blockDim.x) sum = __fadd_rn(sum, __fmul_rn(residual[d], residual[d]));
    inverse = nextNInverseRms(sum, slots, a.hidden, a.normEps);
    for (int d = threadIdx.x; d < a.hidden; d += blockDim.x) out[width + d] = residual[d] * inverse * a.hiddenGain[d];
}

/** @brief Copy the last committed residual; the control disables this node for an empty append. */
__global__ void nextNCarryKernel(const std::int32_t *count, const float *residuals, float *carry, size_t width)
{
    const auto *source = residuals + static_cast<size_t>(*count - 1) * width;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < width; i += size_t(gridDim.x) * blockDim.x) carry[i] = source[i];
}

/** @brief Word copy between two disjoint packed rings. */
__global__ void nextNRingCopyKernel(const std::uint32_t *source, std::uint32_t *target, size_t words)
{
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < words; i += size_t(gridDim.x) * blockDim.x) target[i] = source[i];
}

/** @brief Extract one request's accepted rows from a serving decode window; sets count=0 if inactive. */
__global__ void nextNServingSliceKernel(const std::uint32_t *settledCount, const std::uint32_t *settleRow,
    const std::uint32_t *settleSeat, const std::uint32_t *settleWidth, const std::uint32_t *windowPositions,
    const std::int32_t *windowTokens, const float *windowResiduals, std::uint32_t requestIndex,
    int maxWidth, int totalRows, size_t hcWidth, llaminar2::deepseek4::CUDANextNServingSlice out)
{
    if (requestIndex >= *settledCount)
    {
        if (blockIdx.x == 0 && threadIdx.x == 0) *out.count = 0;
        return;
    }
    const std::uint32_t last = settleRow[requestIndex];
    const std::uint32_t width = *settleWidth;
    const std::uint32_t first = width ? (last - last % width) : last;
    const std::uint32_t count = last - first + 1u;
    if (last >= static_cast<std::uint32_t>(totalRows) || count > static_cast<std::uint32_t>(maxWidth)) __trap();
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        *out.count = static_cast<std::int32_t>(count);
        *out.seat = settleSeat[requestIndex];
    }
    if (blockIdx.x == 0)
    {
        for (std::uint32_t r = threadIdx.x; r < count; r += blockDim.x)
        {
            out.tokens[r] = windowTokens[first + r];
            out.positions[r] = static_cast<std::int32_t>(windowPositions[first + r]);
        }
    }
    const size_t total = static_cast<size_t>(count) * hcWidth;
    const float *src = windowResiduals + static_cast<size_t>(first) * hcWidth;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += size_t(gridDim.x) * blockDim.x)
        out.residuals[i] = src[i];
}
/** @brief Copy scratch ring + carry back into one serving seat's slot; skipped when liveCount <= 0. */
__global__ void nextNSeatRingStoreKernel(const std::uint32_t *ringIn, std::uint32_t *rings, const std::uint32_t *seat, size_t ringWords,
    const std::int32_t *liveCount)
{
    if (liveCount && *liveCount <= 0) return;
    auto *target = rings + size_t(*seat) * ringWords;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < ringWords; i += size_t(gridDim.x) * blockDim.x)
        target[i] = ringIn[i];
}
/** @brief Copy one serving seat's ring + carry into scratch ring and optional proposal ring; skipped when liveCount <= 0. */
__global__ void nextNSeatRingCopyKernel(const std::uint32_t *rings, const std::uint32_t *seat, size_t ringWords,
    std::uint32_t *ringOut, std::uint32_t *pendingOut, size_t stageWords, const std::int32_t *liveCount)
{
    if (liveCount && *liveCount <= 0) return;
    const auto *source = rings + size_t(*seat) * ringWords;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < ringWords; i += size_t(gridDim.x) * blockDim.x)
    {
        const std::uint32_t word = source[i];
        ringOut[i] = word;
        if (pendingOut && i < stageWords) pendingOut[i] = word;
    }
}

/** @brief Sum the softmax mass of the other tokens relative to the winner, one fixed column range per CTA. */
__global__ __launch_bounds__(kNextNThreads) void nextNPartialMassKernel(CUDANextNProposal a)
{
    __shared__ float slots[kNextNThreads];
    const int begin = static_cast<int>(blockIdx.x) * CUDANextNProposal::kColumnsPerPartial;
    const int end = min(a.vocab, begin + CUDANextNProposal::kColumnsPerPartial), winner = *a.winner;
    const float top = *a.winnerLogit;
    float sum = 0.f;
    for (int t = begin + threadIdx.x; t < end; t += blockDim.x)
        if (t != winner) sum = __fadd_rn(sum, expf(a.logits[t] - top));
    slots[threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.x) return;
    sum = 0.f;
    for (unsigned i = 0; i < blockDim.x; ++i) sum = __fadd_rn(sum, slots[i]);
    a.partials[blockIdx.x] = sum;
}

/** @brief Fold the partial masses in vocabulary order and publish the complete proposal row. */
__global__ void nextNPublishProposalKernel(CUDANextNProposal a)
{
    const int winner = *a.winner;
    if (winner < 0 || winner >= a.vocab || !isfinite(*a.winnerLogit)) __trap();
    double others = 0.0;
    constexpr int columns = CUDANextNProposal::kColumnsPerPartial;
    for (int i = 0; i < (a.vocab + columns - 1) / columns; ++i) others += a.partials[i];
    a.confidence[a.step] = static_cast<float>(-log(max(others, 1e-12)));
    a.support[static_cast<size_t>(a.step) * a.supportStride] = winner;
    a.probability[static_cast<size_t>(a.step) * a.supportStride] = 1.f;
    a.proposals[a.step] = winner;
}

/** @brief Add one kernel of `*count` CTAs, or of a fixed grid when any row exists, to @p chain or record it alone. */
template <class... Args>
void deferNextN(cudaStream_t stream, llaminar2::deepseek4::CUDACountedLaunches *chain, const std::int32_t *count, int capacity, unsigned fixed, void *kernel, const Args &...args)
{
    llaminar2::deepseek4::CUDACountedLaunches alone;
    (chain ? *chain : alone).add(kernel, {.count = count, .capacity = capacity, .kept = capacity, .fixed = fixed}, kNextNThreads, 0u, args...);
    if (!chain) alone.record(stream);
}

/** @brief Require a complete, distinct row list. */
void requireRows(const CUDANextNRows &r)
{
    requireNextN(r.counts && r.tokens && r.positions && r.residuals && r.tokens != r.positions && r.tokens != r.residuals &&
        r.positions != r.residuals && r.counts != r.tokens, "row list is incomplete or aliased");
}
} // namespace

namespace llaminar2::deepseek4
{
void recordCUDANextNCommittedRows(const CUDANextNCommittedSource &s, CUDANextNRows rows, int hc, void *exactStream)
{
    requireRows(rows);
    requireNextN(s.count && s.tokens && s.positions && s.capacity > 0 && s.window > 0 && s.contextLimit >= s.window &&
        s.vocab > 0 && hc > 0 && s.window <= INT32_MAX / hc, "committed source is incomplete");
    nextNCommittedRowsKernel<<<1, kNextNThreads, 0, nextNStream(exactStream)>>>(s, rows, hc);
    checkNextN(cudaGetLastError(), "committed rows");
}

void recordCUDANextNStepRow(const CUDANextNStepSource &s, CUDANextNRows rows, int hc, void *exactStream)
{
    requireRows(rows);
    requireNextN(s.frontier && s.anchor && s.proposals && s.step >= 0 && s.contextLimit > s.step && s.vocab > 0 && hc > 0,
        "step source is incomplete");
    nextNStepRowKernel<<<1, 1, 0, nextNStream(exactStream)>>>(s, rows, hc);
    checkNextN(cudaGetLastError(), "step row");
}

void recordCUDANextNJoin(const CUDANextNJoin &a, void *exactStream, CUDACountedLaunches *chain)
{
    const auto stream = nextNStream(exactStream);
    requireRows(a.rows);
    requireNextN(a.capacity > 0 && a.hidden > 0 && a.hc > 0 && a.capacity <= INT32_MAX / a.hc && a.vocab > 0 &&
        std::isfinite(a.normEps) && a.normEps > 0 && a.embeddingSource && a.leading && a.residuals && a.embeddingGain &&
        a.hiddenGain && a.output && a.output != a.residuals && a.output != a.leading, "join operands are incomplete");
    const auto submit = [&]<TensorType Format>() -> cudaError_t {
        if (a.counted)
        {
            deferNextN(stream, chain, a.rows.counts + 1, a.capacity * a.hc, 0u, reinterpret_cast<void *>(nextNJoinKernel<Format>), a);
            return cudaSuccess;
        }
        nextNJoinKernel<Format><<<a.capacity * a.hc, kNextNThreads, 0, stream>>>(a);
        return cudaGetLastError();
    };
    switch (a.sourceType)
    {
    case TensorType::FP32: checkNextN(submit.template operator()<TensorType::FP32>(), "join"); return;
    case TensorType::FP16: checkNextN(submit.template operator()<TensorType::FP16>(), "join"); return;
    case TensorType::BF16: checkNextN(submit.template operator()<TensorType::BF16>(), "join"); return;
    default: break;
    }
    requireNextN(a.packedLayout.source_type == a.sourceType, "join lost the target's prepared codebook");
    checkNextN(dispatchNativeSource(a.sourceType, [&]<TensorType Format>() {
        return validatesNativeSource<Format>(a.hidden, a.vocab, a.packedLayout, a.tables)
            ? submit.template operator()<Format>() : cudaErrorInvalidValue;
    }), "join");
}

void recordCUDANextNCarry(const std::int32_t *count, int capacity, const float *residuals, float *carry, std::size_t width,
    void *exactStream, CUDACountedLaunches *chain)
{
    requireNextN(count && capacity > 0 && residuals && carry && residuals != carry && width > 0, "carry operands are incomplete");
    const auto blocks = static_cast<unsigned>((width + kNextNThreads - 1) / kNextNThreads);
    deferNextN(nextNStream(exactStream), chain, count, capacity, blocks, reinterpret_cast<void *>(nextNCarryKernel),
        count, residuals, carry, width);
}

void recordCUDANextNRingCopy(const void *ring, void *pending, std::size_t bytes, void *exactStream)
{
    requireNextN(ring && pending && ring != pending && bytes > 0 && bytes % 4 == 0, "ring copy operands are incomplete");
    const auto words = bytes / 4;
    nextNRingCopyKernel<<<static_cast<unsigned>((words + kNextNThreads - 1) / kNextNThreads), kNextNThreads, 0, nextNStream(exactStream)>>>(
        static_cast<const std::uint32_t *>(ring), static_cast<std::uint32_t *>(pending), words);
    checkNextN(cudaGetLastError(), "ring copy");
}

void recordCUDANextNSeatRingCopy(const void *rings, const std::uint32_t *seat, std::size_t ringBytes,
    void *ringOut, void *pendingOut, std::size_t stageBytes, void *exactStream,
    const std::int32_t *liveCount)
{
    requireNextN(rings && seat && ringOut && ringBytes > 0 && ringBytes % 4 == 0 &&
        (!pendingOut || (stageBytes > 0 && stageBytes <= ringBytes && stageBytes % 4 == 0)),
        "seat ring copy operands are incomplete");
    const auto ringWords = ringBytes / 4;
    const auto stageWords = stageBytes / 4;
    nextNSeatRingCopyKernel<<<static_cast<unsigned>((ringWords + kNextNThreads - 1) / kNextNThreads), kNextNThreads, 0, nextNStream(exactStream)>>>(
        static_cast<const std::uint32_t *>(rings), seat, ringWords,
        static_cast<std::uint32_t *>(ringOut), static_cast<std::uint32_t *>(pendingOut), stageWords, liveCount);
    checkNextN(cudaGetLastError(), "seat ring copy");
}

void recordCUDANextNSeatRingStore(const void *ringIn, std::size_t ringBytes,
    void *rings, const std::uint32_t *seat, void *exactStream, const std::int32_t *liveCount)
{
    requireNextN(ringIn && rings && seat && ringBytes > 0 && ringBytes % 4 == 0, "seat ring store operands are incomplete");
    const auto ringWords = ringBytes / 4;
    nextNSeatRingStoreKernel<<<static_cast<unsigned>((ringWords + kNextNThreads - 1) / kNextNThreads), kNextNThreads, 0, nextNStream(exactStream)>>>(
        static_cast<const std::uint32_t *>(ringIn), static_cast<std::uint32_t *>(rings), seat, ringWords, liveCount);
    checkNextN(cudaGetLastError(), "seat ring store");
}

void recordCUDANextNServingSlice(const std::uint32_t *settledCount, const std::uint32_t *settleRow,
    const std::uint32_t *settleSeat, const std::uint32_t *settleWidth, const std::uint32_t *windowPositions,
    const std::int32_t *windowTokens, const float *windowResiduals, std::uint32_t requestIndex,
    int maxWidth, int totalRows, std::size_t hcWidth, CUDANextNServingSlice out, void *exactStream)
{
    requireNextN(settledCount && settleRow && settleSeat && settleWidth && windowPositions && windowTokens && windowResiduals &&
        out.count && out.tokens && out.positions && out.seat && out.residuals &&
        maxWidth > 0 && totalRows > 0 && hcWidth > 0, "serving slice operands are incomplete");
    const size_t total = static_cast<size_t>(maxWidth) * hcWidth;
    const auto blocks = static_cast<unsigned>((total + kNextNThreads - 1) / kNextNThreads);
    nextNServingSliceKernel<<<blocks, kNextNThreads, 0, nextNStream(exactStream)>>>(
        settledCount, settleRow, settleSeat, settleWidth, windowPositions, windowTokens, windowResiduals,
        requestIndex, maxWidth, totalRows, hcWidth, out);
    checkNextN(cudaGetLastError(), "serving slice");
}

void recordCUDANextNProposal(const CUDANextNProposal &a, void *exactStream)
{
    const auto stream = nextNStream(exactStream);
    requireNextN(a.step >= 0 && a.vocab > 1 && a.supportStride > 0 && a.logits && a.winner && a.winnerLogit && a.partials &&
        a.support && a.proposals && a.probability && a.confidence, "proposal operands are incomplete");
    nextNPartialMassKernel<<<a.partialCount(), kNextNThreads, 0, stream>>>(a);
    checkNextN(cudaGetLastError(), "proposal mass");
    nextNPublishProposalKernel<<<1, 1, 0, stream>>>(a);
    checkNextN(cudaGetLastError(), "proposal");
}
} // namespace llaminar2::deepseek4

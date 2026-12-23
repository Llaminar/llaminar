/**
 * @file CPUDeepSeekV4Kernels.cpp
 * @brief CPU DeepSeek-V4 primitives: hyper-connections, compressor, indexer,
 *        sparse sink attention, grouped projection and sqrt-softplus routing.
 *
 * Every kernel distributes independent rows (or row x head tasks) through
 * nested-safe OpenMP worksharing; per-row arithmetic is sequential and fixed,
 * so results do not depend on worker count. Persistent attention state is
 * read from and written to packed records (DeepSeekV4KVFormat.h); the
 * current chunk's projections are read from its scratch, so only O(window)
 * raw rows and O(ratio) compressor state persist besides the pools. The
 * only heap use is the indexer's per-row (visible blocks) score vector.
 */
#include "../../deepseek4/DeepSeekV4Kernels.h"
#include "../../deepseek4/DeepSeekV4DSparkKernels.h"
#include "../../deepseek4/DeepSeekV4Math.h"
#include "../../deepseek4/DeepSeekV4VerifierCompressor.h"
#include "../../deepseek4/DeepSeekV4VerifierIndexer.h"
#include "../../deepseek4/DeepSeekV4NextNKernels.h"
#include "../../deepseek4/DeepSeekV4VerifierSparseAttention.h"
#include "../gemm/CPUSerialColumnDot.h"
#include "../../../utils/OpenMPUtils.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace llaminar2::deepseek4
{
namespace
{
using namespace math;

/** @brief Throw a fatal configuration diagnostic. */
void require(bool condition, const char *message)
{
    if (!condition) throw std::invalid_argument(std::string("DeepSeekV4 CPU: ") + message);
}

/** @brief Validated host live row count. */
int liveRows(RowExtent extent)
{
    const int count = extent.liveRows ? *extent.liveRows : extent.rows;
    require(count >= 0 && count <= extent.rows, "live rows exceed admitted capacity");
    return count;
}

/** @brief Run @p function(task) for task in [0, count) with nested-safe worksharing. */
template <class Function>
void forTasks(int count, Function function)
{
    auto work = [&]() {
#pragma omp for schedule(static)
        for (int task = 0; task < count; ++task) function(task);
    };
    OMP_WORKSHARE_REGION(work);
}

/**
 * @brief First position of a chunk whose live rows carry contiguous positions.
 * @details Chunk-scratch readers address position p as row p - start; any
 * other row/position mapping is a fatal graph-construction defect.
 */
int contiguousStart(const std::int32_t *positions, int rows)
{
    const int start = positions[0];
    require(start >= 0, "positions must be non-negative");
    for (int r = 1; r < rows; ++r) require(positions[r] == start + r, "chunk positions must be contiguous");
    return start;
}

/** @brief Validate a quantization post-operation against the head geometry. */
void requireQuant(ActivationQuant quant, int headDim, int ropeDim)
{
    if (quant == ActivationQuant::FP8NopeBF16Rope)
        require(PackedKVEntryFormat{headDim, ropeDim}.valid(), "FP8 QAT requires nope width divisible by 64");
    else if (quant == ActivationQuant::HadamardE4M3)
        throw std::invalid_argument("DeepSeek-V4 E4M3 index queries require Hopper");
    else if (quant == ActivationQuant::HadamardFP4)
        require(PackedIndexerKeyFormat{headDim}.valid(), "Hadamard FP4 QAT requires a power-of-two width >= 32");
}

/** @brief Exact E4M3 decode table (256 codes). */
const float *e4m3Table()
{
    static const auto table = [] {
        std::array<float, 256> values{};
        for (int code = 0; code < 256; ++code) values[code] = qat::decodeE4M3(static_cast<std::uint8_t>(code));
        return values;
    }();
    return table.data();
}

/** @brief Decode one packed KV record into @p out (exactly qat::decodeKVChannel for every channel). */
void decodeKVEntry(const PackedKVEntryFormat &format, const std::uint8_t *entry, float *out)
{
    const float *table = e4m3Table();
    const int nope = format.nopeDim();
    for (int b = 0; b < format.scaleCount(); ++b)
    {
        const float scale = qat::exp2i(static_cast<int>(entry[format.scaleOffset() + b]) - 127);
        for (int i = b * kFP8BlockSize; i < (b + 1) * kFP8BlockSize; ++i) out[i] = table[entry[i]] * scale;
    }
    for (int c = 0; c < format.ropeDim; ++c)
    {
        const int at = format.ropeOffset() + 2 * c;
        out[nope + c] = qat::decodeBF16(static_cast<std::uint16_t>(entry[at] | (entry[at + 1] << 8)));
    }
}

/** @brief One head's fixed-order online softmax, seeded with a zero-valued sink. */
class SinkAttentionFold
{
public:
    /** @brief Bind one query and zero its output, with denominator initially equal to one. */
    SinkAttentionFold(const float *query, float *output, int dim, float scale, float sink)
        : query_(query), out_(output), dim_(dim), scale_(scale), maximum_(sink)
    {
        std::fill_n(out_, dim_, 0.0f);
    }

    /** @brief Accumulate one shared key/value in the caller's required key order. */
    void add(const float *key)
    {
        float dot = 0.0f;
        for (int c = 0; c < dim_; ++c) dot += query_[c] * key[c];
        const float logit = dot * scale_;
        const float mNew = std::max(maximum_, logit);
        const float correction = expf(maximum_ - mNew);
        const float p = expf(logit - mNew);
        denominator_ = denominator_ * correction + p;
        for (int c = 0; c < dim_; ++c) out_[c] = out_[c] * correction + p * key[c];
        maximum_ = mNew;
    }

    /** @brief Apply the sink-inclusive denominator and inverse rotation exactly once. */
    void finish(RopePolicy rope, int position)
    {
        for (int c = 0; c < dim_; ++c) out_[c] /= denominator_;
        rotateTail(out_, dim_, rope, position, true);
    }

private:
    const float *query_;
    float *out_;
    int dim_;
    float scale_, maximum_;
    float denominator_ = 1.0f;
};

/** @brief Check typed source/output spans as complete half-open byte ranges before a workshare. */
bool overlaps(std::span<const std::byte> x, std::span<const std::byte> y)
{
    const std::less<const void *> before;
    return !x.empty() && !y.empty() && before(x.data(), y.data() + y.size()) && before(y.data(), x.data() + x.size());
}

/**
 * @brief Pool one original compressed block, keeping the arithmetic independent of its storage owner.
 * @details A regular decode reader and the speculative bank reader differ only
 * in address translation. Preserve the literal serial channel loop, skip the
 * nonexistent left block of the first CSA record, and use one QAT/pack.
 */
template <class KV, class Score>
void writeCompressedRecord(const CompressorGeometry &g, int block, RopePolicy rope, float eps,
                            const float *gain, KV kvAt, Score scoreAt, std::uint8_t *entry)
{
    float out[kMaxHeadDim];
    const int d = g.headDim, first = block * g.ratio, entries = g.overlap() ? 2 * g.ratio : g.ratio;
    for (int c = 0; c < d; ++c)
    {
        // Entries: [previous block, first half] (overlap) then [this block, own half].
        float m = -std::numeric_limits<float>::infinity();
        for (int e = 0; e < entries; ++e)
        {
            const bool prev = g.overlap() && e < g.ratio;
            const int p = prev ? first - g.ratio + e : first + (g.overlap() ? e - g.ratio : e);
            if (p < 0) continue;
            m = std::max(m, scoreAt(p, prev ? c : (g.overlap() ? d + c : c)));
        }
        float sum = 0.0f, acc = 0.0f;
        for (int e = 0; e < entries; ++e)
        {
            const bool prev = g.overlap() && e < g.ratio;
            const int p = prev ? first - g.ratio + e : first + (g.overlap() ? e - g.ratio : e);
            if (p < 0) continue;
            const int channel = prev ? c : (g.overlap() ? d + c : c);
            const float w = expf(scoreAt(p, channel) - m);
            sum += w;
            acc += w * kvAt(p, channel);
        }
        out[c] = acc / sum;
    }
    double ss = 0.0;
    for (int c = 0; c < d; ++c) ss += static_cast<double>(out[c]) * out[c];
    const float inv = 1.0f / sqrtf(static_cast<float>(ss / d) + eps);
    for (int c = 0; c < d; ++c) out[c] = out[c] * inv * gain[c];
    rotateTail(out, d, rope, first, false);
    if (g.stream == CompressedStream::Attention)
        qat::packKVEntry({d, g.ropeDim}, out, entry);
    else
    {
        qat::hadamard(out, d);
        qat::packIndexerKey({d}, out, entry);
    }
}

/** @return Original indexer score: one E2M1 decode, independent exact per-head dot and ordered FMA fold. */
float scorePackedIndexerKey(PackedIndexerKeyFormat format, const std::uint8_t *entry, const float *query,
                           const float *weights, int heads, float weightScale)
{
    const int dim = format.headDim, blocks = format.scaleCount();
    float key[kMaxHeadDim], scale[kMaxHeadDim / kFP4BlockSize];
    for (int c = 0; c < dim; c += 2)
    {
        key[c] = qat::decodeE2M1(static_cast<std::uint8_t>(entry[c / 2] & 0xFu));
        key[c + 1] = qat::decodeE2M1(static_cast<std::uint8_t>(entry[c / 2] >> 4));
    }
    for (int j = 0; j < blocks; ++j)
        scale[j] = qat::exp2i(static_cast<int>(entry[format.scaleOffset() + j]) - 127);
    float score = 0.0f;
    for (int h = 0; h < heads; ++h)
    {
        const float *qh = query + static_cast<std::size_t>(h) * dim;
        float dot = 0.0f;
        for (int j = 0; j < blocks; ++j)
        {
            float partial = 0.0f;
            for (int i = j * kFP4BlockSize; i < (j + 1) * kFP4BlockSize; ++i)
                partial = qat::fmaRn(qh[i], key[i], partial);
            dot = qat::fmaRn(partial, scale[j], dot);
        }
        score = qat::indexerAccumulate(score, dot, weights[h], weightScale);
    }
    return score;
}

/** @return True when a key sorts before the other in the ordinary CPU indexer. */
bool betterIndexerKey(float left, int leftId, float right, int rightId) noexcept
{
    return left > right || (left == right && leftId < rightId);
}

/** @brief Keep the worst of a row's selected set at the root of a borrowed, bounded heap. */
class VerifierIndexerHeap
{
public:
    /** @brief The caller binds two exclusive equally sized arrays, already admitted for this row. */
    VerifierIndexerHeap(float *scores, std::int32_t *ids, int capacity)
        : scores_(scores), ids_(ids), capacity_(static_cast<std::size_t>(capacity)) {}

    /** @brief Insert one scored original block or replace the worst selected block, without allocation. */
    void consider(float score, int id)
    {
        if (count_ < capacity_)
        {
            auto at = count_++;
            scores_[at] = score; ids_[at] = id;
            while (at > 0)
            {
                const auto parent = (at - 1) / 2;
                if (!better(parent, at)) break;
                swap(parent, at);
                at = parent;
            }
            return;
        }
        if (!betterIndexerKey(score, id, scores_[0], ids_[0])) return;
        scores_[0] = score; ids_[0] = id;
        std::size_t at = 0;
        while (at < count_ / 2)
        {
            auto child = 2 * at + 1;
            if (child + 1 < count_ && better(child, child + 1)) ++child;
            if (!better(at, child)) break;
            swap(at, child);
            at = child;
        }
    }

    /** @brief Retire heap ordering and publish ascending original block IDs and required sentinel slots. */
    void publish()
    {
        std::sort(ids_, ids_ + count_);
        std::fill(ids_ + count_, ids_ + capacity_, -1);
    }

private:
    /** @return Score/ID ordering of two entries already in the heap. */
    bool better(std::size_t a, std::size_t b) const noexcept
    { return betterIndexerKey(scores_[a], ids_[a], scores_[b], ids_[b]); }

    /** @brief Move the score and original identity together. */
    void swap(std::size_t a, std::size_t b) noexcept
    {
        std::swap(scores_[a], scores_[b]); std::swap(ids_[a], ids_[b]);
    }

    float *scores_;
    std::int32_t *ids_;
    std::size_t capacity_, count_ = 0;
};

/**
 * @brief Project every live row with the serial chain of one output, several outputs at a time.
 * @details A task owns one tile of adjacent outputs of one group and computes it for all rows, so grouped verifier rows
 * share one read of the weights. Every product is rounded before it is added, as in the loop this replaced.
 */
template <cpu_serial_columns::Weight Format>
void projectGroups(const GroupedProjectionArgs &a)
{
    namespace columns = cpu_serial_columns;
    const auto isa = activeISALevel();
    const int rows = liveRows(a.extent), lanes = columns::lanes(isa), tiles = (a.rank + lanes - 1) / lanes;
    if (rows == 0) return;
    const auto outputs = static_cast<std::size_t>(a.groups) * a.rank;
    const auto stride = columns::rowBytes<Format>(a.groupWidth);
    forTasks(a.groups * tiles, [&](int task) {
        const int group = task / tiles, first = (task % tiles) * lanes;
        const auto output = static_cast<std::size_t>(group) * a.rank + first;
        const auto *weights = static_cast<const std::uint8_t *>(a.weight) + output * stride;
        for (int r = 0; r < rows; r += columns::kMaxRows)
            columns::dot<Format, columns::Step::Separate>(isa, a.input + (static_cast<std::size_t>(r) * a.groups + group) * a.groupWidth,
                static_cast<std::size_t>(a.groups) * a.groupWidth, std::min(columns::kMaxRows, rows - r), weights, stride,
                std::min(lanes, a.rank - first), a.groupWidth, a.output + r * outputs + output, outputs);
    });
}

class CPUDeepSeekV4Kernels final : public IDeepSeekV4Kernels
{
public:
    void hcRead(const HCReadArgs &a, void *) const override
    {
        require(a.trunk && a.mixes && a.scale && a.base && a.output && a.hidden > 0 && a.hc > 0,
                "hcRead requires trunk, mixes, scale, base and output");
        require(a.head || (a.post && a.comb), "hcRead block site requires post and comb outputs");
        const int rows = liveRows(a.extent);
        const int hc = a.hc;
        const int width = hc * a.hidden;
        const int mixWidth = a.head ? hc : (2 + hc) * hc;
        forTasks(rows, [&](int r) {
            const float *x = a.trunk + static_cast<std::size_t>(r) * width;
            double ss = 0.0;
            for (int i = 0; i < width; ++i) ss += static_cast<double>(x[i]) * x[i];
            const float rs = 1.0f / sqrtf(static_cast<float>(ss / width) + a.normEps);
            const float *m = a.mixes + static_cast<std::size_t>(r) * mixWidth;
            float pre[16];
            for (int j = 0; j < hc; ++j) pre[j] = sigmoid(m[j] * rs * a.scale[0] + a.base[j]) + a.hcEps;
            if (!a.head)
            {
                float *post = a.post + static_cast<std::size_t>(r) * hc;
                for (int j = 0; j < hc; ++j)
                    post[j] = 2.0f * sigmoid(m[hc + j] * rs * a.scale[1] + a.base[hc + j]);
                float *comb = a.comb + static_cast<std::size_t>(r) * hc * hc;
                for (int i = 0; i < hc * hc; ++i)
                    comb[i] = m[2 * hc + i] * rs * a.scale[2] + a.base[2 * hc + i];
                sinkhorn(comb, hc, a.sinkhornIters, a.hcEps);
            }
            float *out = a.output + static_cast<std::size_t>(r) * a.hidden;
            for (int d = 0; d < a.hidden; ++d)
            {
                float y = 0.0f;
                for (int j = 0; j < hc; ++j) y += pre[j] * x[static_cast<std::size_t>(j) * a.hidden + d];
                out[d] = y;
            }
            if (a.mixed)
                std::copy(out, out + a.hidden, a.mixed + static_cast<std::size_t>(r) * a.hidden);
            if (a.gain)
            {
                double s2 = 0.0;
                for (int d = 0; d < a.hidden; ++d) s2 += static_cast<double>(out[d]) * out[d];
                const float inv = 1.0f / sqrtf(static_cast<float>(s2 / a.hidden) + a.outputEps);
                for (int d = 0; d < a.hidden; ++d) out[d] = out[d] * inv * a.gain[d];
            }
        });
    }

    void hcWrite(const HCWriteArgs &a, void *) const override
    {
        require(a.block && a.post && a.comb && a.trunk && a.output && a.hc > 0 && a.hc <= 16,
                "hcWrite requires block, post, comb, trunk and output");
        const int rows = liveRows(a.extent);
        const int hc = a.hc;
        forTasks(rows, [&](int r) {
            const std::size_t base = static_cast<std::size_t>(r) * hc * a.hidden;
            const float *post = a.post + static_cast<std::size_t>(r) * hc;
            const float *comb = a.comb + static_cast<std::size_t>(r) * hc * hc;
            const float *block = a.block + static_cast<std::size_t>(r) * a.hidden;
            for (int d = 0; d < a.hidden; ++d)
            {
                float in[16];
                for (int j = 0; j < hc; ++j) in[j] = a.trunk[base + static_cast<std::size_t>(j) * a.hidden + d];
                for (int k = 0; k < hc; ++k)
                {
                    float y = post[k] * block[d];
                    for (int j = 0; j < hc; ++j) y += comb[j * hc + k] * in[j];
                    a.output[base + static_cast<std::size_t>(k) * a.hidden + d] = y;
                }
            }
        });
    }

    void hcExpand(const HCExpandArgs &a, void *) const override
    {
        require(a.input && a.output && a.input != a.output && a.image.valid(), "hcExpand requires valid, distinct operands");
        const int rows = liveRows(a.extent);
        forTasks(rows, [&](int r) {
            const int mapped = a.image.enabled() ? a.image.sourceRow(r) : 0;
            require(mapped >= 0, "image sentinel lies outside the admitted map or bank");
            const float *in = mapped ? a.image.bank + static_cast<std::size_t>(mapped - 1) * a.hidden :
                a.input + static_cast<std::size_t>(r) * a.hidden;
            float *out = a.output + static_cast<std::size_t>(r) * a.hc * a.hidden;
            for (int j = 0; j < a.hc; ++j) std::copy(in, in + a.hidden, out + static_cast<std::size_t>(j) * a.hidden);
        });
    }

    void headNormRope(const HeadNormRopeArgs &a, void *) const override
    {
        require(a.data && (a.positions || a.rope.ropeDim == 0) && a.headDim >= a.rope.ropeDim &&
                    a.rope.ropeDim % 2 == 0,
                "headNormRope requires data, positions (when rotating) and headDim >= ropeDim");
        requireQuant(a.quant, a.headDim, a.rope.ropeDim);
        const int rows = liveRows(a.extent);
        forTasks(rows * a.heads, [&](int task) {
            const int r = task / a.heads;
            float *v = a.data + static_cast<std::size_t>(task) * a.headDim;
            if (a.normalize)
            {
                double ss = 0.0;
                for (int d = 0; d < a.headDim; ++d) ss += static_cast<double>(v[d]) * v[d];
                const float inv = 1.0f / sqrtf(static_cast<float>(ss / a.headDim) + a.eps);
                for (int d = 0; d < a.headDim; ++d) v[d] = v[d] * inv * (a.gain ? a.gain[d] : 1.0f);
            }
            if (a.rope.ropeDim > 0) rotateTail(v, a.headDim, a.rope, a.positions[r], a.inverse);
            qat::apply(a.quant, v, a.headDim, a.rope.ropeDim);
        });
    }

    void compressorStore(const CompressorStoreArgs &a, void *) const override
    {
        const auto &g = a.geometry;
        require(a.positions && a.kv && a.score && a.ape && a.stateKV && a.stateScore,
                "compressorStore requires positions, projections, ape and state");
        const int rows = liveRows(a.extent);
        if (rows == 0) return;
        const int start = contiguousStart(a.positions, rows);
        const int width = g.projectionWidth();
        const int states = g.stateRows();
        const int last = start + rows - 1;
        // Only the final stateRows() positions survive; each slot has one writer.
        forTasks(rows, [&](int r) {
            const int pos = start + r;
            if (pos <= last - states) return;
            const std::size_t slot = static_cast<std::size_t>(pos % states) * width;
            const float *kv = a.kv + static_cast<std::size_t>(r) * width;
            const float *sc = a.score + static_cast<std::size_t>(r) * width;
            const float *ape = a.ape + static_cast<std::size_t>(pos % g.ratio) * width;
            for (int c = 0; c < width; ++c)
            {
                a.stateKV[slot + c] = kv[c];
                a.stateScore[slot + c] = sc[c] + ape[c];
            }
        });
    }

    void compressorPool(const CompressorPoolArgs &a, void *) const override
    {
        const auto &g = a.geometry;
        require(a.positions && a.kv && a.score && a.ape && a.stateKV && a.stateScore && a.gain && a.pool,
                "compressorPool requires operands");
        require(g.headDim <= kMaxHeadDim && (g.stream == CompressedStream::Indexer
                    ? g.indexerStorage == IndexerStorage::MXFP4 && PackedIndexerKeyFormat{g.headDim}.valid()
                    : PackedKVEntryFormat{g.headDim, g.ropeDim}.valid() && g.ropeDim == a.rope.ropeDim),
                "compressorPool record geometry is not representable");
        const int rows = liveRows(a.extent);
        if (rows == 0) return;
        const int start = contiguousStart(a.positions, rows);
        const int width = g.projectionWidth();
        const int states = g.stateRows();
        const int d = g.headDim;
        const std::size_t entryBytes = static_cast<std::size_t>(g.entryBytes());
        // Projection of position p: the chunk scratch, else the carried state.
        const auto kvAt = [&](int p, int channel) {
            return p >= start ? a.kv[static_cast<std::size_t>(p - start) * width + channel]
                              : a.stateKV[static_cast<std::size_t>(p % states) * width + channel];
        };
        const auto scoreAt = [&](int p, int channel) {
            return p >= start ? a.score[static_cast<std::size_t>(p - start) * width + channel] +
                                    a.ape[static_cast<std::size_t>(p % g.ratio) * width + channel]
                              : a.stateScore[static_cast<std::size_t>(p % states) * width + channel];
        };
        forTasks(rows, [&](int r) {
            const int pos = start + r;
            if ((pos + 1) % g.ratio != 0) return;
            const int block = pos / g.ratio;
            require(block < g.poolRows, "compressed pool capacity exceeded");
            float out[kMaxHeadDim];
            const int first = block * g.ratio;
            const int entries = g.overlap() ? 2 * g.ratio : g.ratio;
            for (int c = 0; c < d; ++c)
            {
                // Entries: [previous block, first half] (overlap) then [this block, own half].
                float m = -std::numeric_limits<float>::infinity();
                for (int e = 0; e < entries; ++e)
                {
                    const bool prev = g.overlap() && e < g.ratio;
                    const int p = prev ? first - g.ratio + e : first + (g.overlap() ? e - g.ratio : e);
                    if (p < 0) continue;
                    m = std::max(m, scoreAt(p, prev ? c : (g.overlap() ? d + c : c)));
                }
                float sum = 0.0f, acc = 0.0f;
                for (int e = 0; e < entries; ++e)
                {
                    const bool prev = g.overlap() && e < g.ratio;
                    const int p = prev ? first - g.ratio + e : first + (g.overlap() ? e - g.ratio : e);
                    if (p < 0) continue;
                    const int channel = prev ? c : (g.overlap() ? d + c : c);
                    const float w = expf(scoreAt(p, channel) - m);
                    sum += w;
                    acc += w * kvAt(p, channel);
                }
                out[c] = acc / sum;
            }
            double ss = 0.0;
            for (int c = 0; c < d; ++c) ss += static_cast<double>(out[c]) * out[c];
            const float inv = 1.0f / sqrtf(static_cast<float>(ss / d) + a.eps);
            for (int c = 0; c < d; ++c) out[c] = out[c] * inv * a.gain[c];
            rotateTail(out, d, a.rope, block * g.ratio, false);
            std::uint8_t *entry = a.pool + static_cast<std::size_t>(block) * entryBytes;
            if (g.stream == CompressedStream::Attention)
                qat::packKVEntry({d, g.ropeDim}, out, entry);
            else
            {
                qat::hadamard(out, d);
                qat::packIndexerKey({d}, out, entry);
            }
        });
    }

    void rawStore(const RawStoreArgs &a, void *) const override
    {
        require(a.positions && a.kv && a.ring && a.window > 0 && a.format.valid(), "rawStore requires operands");
        const int rows = liveRows(a.extent);
        if (rows == 0) return;
        const int start = contiguousStart(a.positions, rows);
        const int last = start + rows - 1;
        const std::size_t entryBytes = static_cast<std::size_t>(a.format.entryBytes());
        forTasks(rows, [&](int r) {
            const int pos = start + r;
            if (pos <= last - a.window) return;
            qat::packKVEntry(a.format, a.kv + static_cast<std::size_t>(r) * a.format.headDim,
                             a.ring + static_cast<std::size_t>(pos % a.window) * entryBytes);
        });
    }

    void indexerTopK(const IndexerTopKArgs &a, void *) const override
    {
        require(a.positions && a.query && a.weights && a.pool && a.selected && a.topK > 0 && a.format.valid() && !a.format.fp8(),
                "indexerTopK requires operands");
        const int rows = liveRows(a.extent);
        // The CPU bundle scores every row at once; an optional score publication
        // (diagnostics / cross-backend proof) therefore needs one row per live row.
        require(!a.scores || a.scoreRows >= rows, "CPU indexer score publication needs scoreRows >= live rows");
        const int dim = a.format.headDim;
        const int blocks = a.format.scaleCount();
        const std::size_t entryBytes = static_cast<std::size_t>(a.format.entryBytes());
        forTasks(rows, [&](int r) {
            const int visible = std::min((a.positions[r] + 1) / a.ratio, a.poolRows);
            std::vector<std::pair<float, int>> scored(static_cast<std::size_t>(visible));
            const float *q = a.query + static_cast<std::size_t>(r) * a.heads * dim;
            const float *w = a.weights + static_cast<std::size_t>(r) * a.heads;
            float key[kMaxHeadDim];
            float scale[kMaxHeadDim / kFP4BlockSize];
            for (int b = 0; b < visible; ++b)
            {
                // Decode the key once (unscaled E2M1 values + block scales);
                // the per-head arithmetic below is qat::indexerDot's order.
                const std::uint8_t *entry = a.pool + static_cast<std::size_t>(b) * entryBytes;
                for (int c = 0; c < dim; c += 2)
                {
                    key[c] = qat::decodeE2M1(static_cast<std::uint8_t>(entry[c / 2] & 0xFu));
                    key[c + 1] = qat::decodeE2M1(static_cast<std::uint8_t>(entry[c / 2] >> 4));
                }
                for (int j = 0; j < blocks; ++j)
                    scale[j] = qat::exp2i(static_cast<int>(entry[a.format.scaleOffset() + j]) - 127);
                // Exactly qat::indexerDot / indexerAccumulate's operation sequence.
                float score = 0.0f;
                for (int h = 0; h < a.heads; ++h)
                {
                    const float *qh = q + static_cast<std::size_t>(h) * dim;
                    float dot = 0.0f;
                    for (int j = 0; j < blocks; ++j)
                    {
                        float partial = 0.0f;
                        for (int i = j * kFP4BlockSize; i < (j + 1) * kFP4BlockSize; ++i)
                            partial = qat::fmaRn(qh[i], key[i], partial);
                        dot = qat::fmaRn(partial, scale[j], dot);
                    }
                    score = qat::indexerAccumulate(score, dot, w[h], a.weightScale);
                }
                scored[b] = {score, b};
                if (a.scores) a.scores[static_cast<std::size_t>(r) * a.poolRows + b] = score;
            }
            const int keep = std::min(a.topK, visible);
            std::partial_sort(scored.begin(), scored.begin() + keep, scored.end(),
                              [](const auto &x, const auto &y) {
                                  return x.first > y.first || (x.first == y.first && x.second < y.second);
                              });
            // Publish the selected set in ascending block order: attention is
            // order-independent and the GPU radix selection yields the same set.
            std::int32_t *out = a.selected + static_cast<std::size_t>(r) * a.topK;
            for (int i = 0; i < a.topK; ++i) out[i] = i < keep ? scored[i].second : -1;
            std::sort(out, out + keep);
        });
    }

    void sparseAttention(const SparseAttentionArgs &a, void *) const override
    {
        require(a.positions && a.query && a.chunkKV && a.rawRing && a.sinks && a.output && a.window > 0 &&
                    a.format.valid() && a.format.headDim <= kMaxHeadDim && a.format.ropeDim == a.rope.ropeDim,
                "sparseAttention requires operands and a representable record format");
        require(a.access == CompressedAccess::None || (a.pool && a.ratio > 0),
                "compressed access requires a pool and ratio");
        require(a.access != CompressedAccess::Selected || (a.selected && a.topK > 0),
                "selected access requires indexer output");
        const int rows = liveRows(a.extent);
        if (rows == 0) return;
        const int start = contiguousStart(a.positions, rows);
        const int dim = a.format.headDim;
        const std::size_t entryBytes = static_cast<std::size_t>(a.format.entryBytes());
        forTasks(rows * a.heads, [&](int task) {
            const int r = task / a.heads;
            const int h = task % a.heads;
            const int pos = start + r;
            const float *q = a.query + static_cast<std::size_t>(task) * dim;
            float *out = a.output + static_cast<std::size_t>(task) * dim;
            float decoded[kMaxHeadDim];
            // Online softmax seeded with the sink: m = sink, l = exp(sink - m) = 1.
            float m = a.sinks[h], l = 1.0f;
            std::fill(out, out + dim, 0.0f);
            const auto attend = [&](const float *key) {
                float dot = 0.0f;
                for (int c = 0; c < dim; ++c) dot += q[c] * key[c];
                const float logit = dot * a.scale;
                const float mNew = std::max(m, logit);
                const float correction = expf(m - mNew);
                const float p = expf(logit - mNew);
                l = l * correction + p;
                for (int c = 0; c < dim; ++c) out[c] = out[c] * correction + p * key[c];
                m = mNew;
            };
            const auto attendPacked = [&](const std::uint8_t *entry) {
                decodeKVEntry(a.format, entry, decoded);
                attend(decoded);
            };
            // Image spans widen the raw window to the whole span (both
            // directions); span keys are in this chunk (spans never straddle).
            const auto span = imageSpanExtent(a.tokens, rows, r, a.imageIds);
            const int first = std::max(0, pos - std::max(a.window - 1, span.left));
            for (int p = first; p <= pos + span.right; ++p)
            {
                if (p >= start) attend(a.chunkKV + static_cast<std::size_t>(p - start) * dim);
                else attendPacked(a.rawRing + static_cast<std::size_t>(p % a.window) * entryBytes);
            }
            if (a.access == CompressedAccess::All)
            {
                const int visible = (pos + 1) / a.ratio;
                for (int b = 0; b < visible; ++b) attendPacked(a.pool + static_cast<std::size_t>(b) * entryBytes);
            }
            else if (a.access == CompressedAccess::Selected)
            {
                const std::int32_t *sel = a.selected + static_cast<std::size_t>(r) * a.topK;
                for (int i = 0; i < a.topK; ++i)
                    if (sel[i] >= 0) attendPacked(a.pool + static_cast<std::size_t>(sel[i]) * entryBytes);
            }
            for (int c = 0; c < dim; ++c) out[c] /= l;
            rotateTail(out, dim, a.rope, pos, true);
        });
    }

    void groupedProjection(const GroupedProjectionArgs &a, void *) const override
    {
        require(a.weight && a.input && a.output && a.groups > 0 && a.rank > 0 && a.groupWidth > 0,
                "groupedProjection requires operands");
        require(a.format != WeightFormat::Q8_0 || a.groupWidth % 32 == 0, "Q8_0 group width must be a multiple of 32");
        switch (a.format)
        {
        case WeightFormat::FP32: return projectGroups<cpu_serial_columns::Weight::FP32>(a);
        case WeightFormat::BF16: return projectGroups<cpu_serial_columns::Weight::BF16>(a);
        case WeightFormat::Q8_0: return projectGroups<cpu_serial_columns::Weight::Q8_0>(a);
        }
        require(false, "groupedProjection has an unknown weight format");
    }

    void route(const SqrtSoftplusRouteArgs &a, void *) const override
    {
        require(a.logits && a.ids && a.weights && a.topK > 0 && a.topK <= a.experts,
                "route requires logits, ids, weights and 0 < topK <= experts");
        require(a.hashTable ? (a.tokens && a.vocab > 0) : a.bias != nullptr,
                "score routing requires bias; hash routing requires tokens and table");
        const int rows = liveRows(a.extent);
        forTasks(rows, [&](int r) {
            const float *logit = a.logits + static_cast<std::size_t>(r) * a.experts;
            std::int32_t *ids = a.ids + static_cast<std::size_t>(r) * a.topK;
            float *w = a.weights + static_cast<std::size_t>(r) * a.topK;
            if (a.hashTable)
            {
                const int token = a.tokens[r];
                require(token >= 0 && token < a.vocab, "hash routing token out of range");
                for (int i = 0; i < a.topK; ++i)
                {
                    ids[i] = a.hashTable[static_cast<std::size_t>(token) * a.topK + i];
                    require(ids[i] >= 0 && ids[i] < a.experts, "hash routing expert id out of range");
                }
            }
            else
            {
                std::vector<std::pair<float, int>> biased(static_cast<std::size_t>(a.experts));
                for (int e = 0; e < a.experts; ++e) biased[e] = {sqrtSoftplus(logit[e]) + a.bias[e], e};
                std::partial_sort(biased.begin(), biased.begin() + a.topK, biased.end(),
                                  [](const auto &x, const auto &y) {
                                      return x.first > y.first || (x.first == y.first && x.second < y.second);
                                  });
                for (int i = 0; i < a.topK; ++i) ids[i] = biased[i].second;
            }
            float sum = 0.0f;
            for (int i = 0; i < a.topK; ++i)
            {
                w[i] = sqrtSoftplus(logit[ids[i]]);
                sum += w[i];
            }
            for (int i = 0; i < a.topK; ++i) w[i] = w[i] / sum * a.routeScale;
        });
    }

    void zeroBank(void *destination, std::size_t bytes, void *) const override
    {
        require(destination && bytes % 4 == 0, "zeroBank requires 4-byte aligned host storage");
        std::memset(destination, 0, bytes);
    }
};
} // namespace

void runCPUDeepSeekV4VerifierCompressor(const DeepSeekV4CPUVerifierCompressor &a)
{
    const auto in = a.frame.inputs();
    const auto &g = a.geometry;
    require(a.frame.valid() && (g.ratio == 4 || g.ratio == 128) && g.headDim > 0 && g.headDim <= kMaxHeadDim &&
            (g.stream == CompressedStream::Attention ? PackedKVEntryFormat{g.headDim, g.ropeDim}.valid() && g.ropeDim == a.rope.ropeDim
                : g.stream == CompressedStream::Indexer && g.ratio == 4 && g.indexerStorage == IndexerStorage::MXFP4 &&
                  PackedIndexerKeyFormat{g.headDim}.valid()),
            "verifier compressor has foreign stream, input extent or packed geometry");
    const auto completed = a.frame.pendingPoolRows(g.ratio, in.size());
    const int width = g.projectionWidth();
    const auto bytes = static_cast<std::size_t>(g.entryBytes());
    const auto projected = static_cast<std::size_t>(in.size()) * width;
    const auto carry = static_cast<std::size_t>(g.stateRows()) * width;
    require(completed.end <= g.poolRows && a.pendingPool.size() == static_cast<std::size_t>(completed.size()) * bytes &&
            a.gain.size() == static_cast<std::size_t>(g.headDim) && a.ape.size() == static_cast<std::size_t>(g.ratio) * width &&
            a.pendingKV.size() == projected && a.pendingScore.size() == projected &&
            a.committedKV.size() == carry && a.committedScore.size() == carry,
            "verifier compressor needs exact disjoint carry, projection and completed-pool views");
    const auto scores = std::as_bytes(a.pendingScore), records = std::as_bytes(a.pendingPool);
    require(!overlaps(scores, records), "verifier compressor score and pool outputs alias");
    for (const auto source : {std::as_bytes(a.pendingKV), std::as_bytes(a.ape), std::as_bytes(a.gain),
            std::as_bytes(a.committedKV), std::as_bytes(a.committedScore)})
        require(!overlaps(source, scores) && !overlaps(source, records), "verifier compressor output aliases a read owner");
    // The projected KV already lives in pending backing. Materialize score +
    // APE exactly once, in the slot that the accepted-prefix copier will read.
    forTasks(in.size(), [&](int row) {
        float *score = a.pendingScore.data() + static_cast<std::size_t>(row) * width;
        const float *ape = a.ape.data() + static_cast<std::size_t>((in.begin + row) % g.ratio) * width;
        for (int c = 0; c < width; ++c) score[c] = score[c] + ape[c];
    });
    // Unlike ordinary chunk pooling, no tasks run for incomplete blocks. A
    // block can read past any number of previous tentative input rows without
    // the original ring having advanced or been shadow-copied.
    if (completed.size() == 0) return;
    forTasks(completed.size(), [&](int i) {
        const int block = completed.begin + i;
        const auto read = [&](std::span<const float> committed, std::span<const float> pending, int p, int c) {
            const auto address = a.frame.compressorInput(g.ratio, block, p);
            const auto owner = address.bank == DeepSeekV4VerifierBank::Committed ? committed : pending;
            return owner[static_cast<std::size_t>(address.row) * width + c];
        };
        const auto kvAt = [&](int p, int c) { return read(a.committedKV, a.pendingKV, p, c); };
        const auto scoreAt = [&](int p, int c) { return read(a.committedScore, a.pendingScore, p, c); };
        writeCompressedRecord(g, block, a.rope, a.eps, a.gain.data(), kvAt, scoreAt,
                              a.pendingPool.data() + static_cast<std::size_t>(i) * bytes);
    });
}

void runCPUDeepSeekV4VerifierIndexer(const DeepSeekV4CPUVerifierIndexer &a)
{
    constexpr int ratio = 4;
    const auto in = a.frame.inputs();
    require(a.frame.valid() && a.heads > 0 && a.topK > 0 && in.size() <= std::numeric_limits<int>::max() / a.heads &&
            a.format.valid() && !a.format.fp8() && a.format.headDim <= kMaxHeadDim, "verifier indexer requires exact rows, heads and key format");
    const auto completed = a.frame.pendingPoolRows(ratio, in.size());
    const auto entry = static_cast<std::size_t>(a.format.entryBytes());
    const auto queryHeads = static_cast<std::size_t>(in.size()) * a.heads;
    const auto candidates = static_cast<std::size_t>(in.size()) * a.topK;
    require(a.weights.size() == queryHeads && a.queries.size() == queryHeads * a.format.headDim &&
            a.topScores.size() == candidates && a.selected.size() == candidates &&
            a.pool.committed.size() == static_cast<std::size_t>(completed.begin) * entry &&
            a.pool.pending.size() == static_cast<std::size_t>(completed.size()) * entry,
            "verifier indexer needs exact live sources and bounded per-row selection storage");
    const auto ids = std::as_bytes(a.selected), heap = std::as_bytes(a.topScores);
    require(!overlaps(ids, heap) && !overlaps(std::as_bytes(a.pool.committed), std::as_bytes(a.pool.pending)),
            "verifier indexer has aliased physical owners");
    for (const auto source : {std::as_bytes(a.weights), std::as_bytes(a.queries),
            std::as_bytes(a.pool.committed), std::as_bytes(a.pool.pending)})
        require(!overlaps(ids, source) && !overlaps(heap, source), "verifier indexer selection aliases a read owner");
    forTasks(in.size(), [&](int r) {
        const int position = in.begin + r;
        const auto firstHead = static_cast<std::size_t>(r) * a.heads;
        const auto offset = static_cast<std::size_t>(r) * a.topK;
        const auto *q = a.queries.data() + firstHead * a.format.headDim;
        const auto *w = a.weights.data() + firstHead;
        VerifierIndexerHeap selected(a.topScores.data() + offset, a.selected.data() + offset, a.topK);
        for (int block = 0; block < (position + 1) / ratio; ++block)
        {
            const auto address = a.frame.pool(ratio, position, block);
            const auto owner = address.bank == DeepSeekV4VerifierBank::Committed ? a.pool.committed : a.pool.pending;
            const auto *key = owner.data() + static_cast<std::size_t>(address.row) * entry;
            selected.consider(scorePackedIndexerKey(a.format, key, q, w, a.heads, a.weightScale), block);
        }
        selected.publish();
    });
}

void runCPUDeepSeekV4VerifierPackRaw(DeepSeekV4VerifierFrame frame, PackedKVEntryFormat format,
    std::span<const float> currentKeys, std::span<std::uint8_t> pendingRaw)
{
    const int rows = frame.inputs().size();
    require(frame.valid() && format.valid() && format.headDim <= kMaxHeadDim,
            "verifier raw packing requires exact live rows and original packed format");
    const auto stride = static_cast<std::size_t>(format.entryBytes());
    require(currentKeys.size() == static_cast<std::size_t>(rows) * format.headDim &&
            pendingRaw.size() == static_cast<std::size_t>(rows) * stride &&
            !overlaps(std::as_bytes(currentKeys), std::as_bytes(pendingRaw)),
            "verifier raw packing needs distinct rows, never a committed-ring view");
    forTasks(rows, [&](int row) {
        qat::packKVEntry(format, currentKeys.data() + static_cast<std::size_t>(row) * format.headDim,
                        pendingRaw.data() + static_cast<std::size_t>(row) * stride);
    });
}

void runCPUDeepSeekV4VerifierSparseAttention(const DeepSeekV4CPUVerifierSparseAttention &a)
{
    const auto in = a.frame.inputs();
    require(a.frame.valid() && a.heads > 0 && in.size() <= std::numeric_limits<int>::max() / a.heads &&
            a.format.valid() && a.format.headDim <= kMaxHeadDim && a.format.ropeDim == a.rope.ropeDim,
            "verifier sparse attention requires exact rows, heads and native key geometry");
    require((a.ratio == 0 || a.ratio == 4 || a.ratio == 128) &&
            (a.ratio == 4 ? a.topK > 0 : a.topK == 0), "verifier sparse attention has a foreign mask policy");
    const auto product = [](std::size_t x, std::size_t y) {
        require(y == 0 || x <= std::numeric_limits<std::size_t>::max() / y,
                "verifier sparse attention operand extent overflow");
        return x * y;
    };
    const int dim = a.format.headDim, tasks = in.size() * a.heads;
    const auto values = product(tasks, dim), entry = static_cast<std::size_t>(a.format.entryBytes());
    const auto completed = a.frame.pendingPoolRows(a.ratio, in.size());
    require(a.queries.size() == values && a.output.size() == values &&
            a.currentKeys.size() == product(in.size(), dim) && a.sinks.size() == static_cast<std::size_t>(a.heads) &&
            a.selected.size() == product(in.size(), a.topK) && a.raw.committed.size() == product(a.frame.rawWindow(), entry) &&
            a.raw.pending.size() == product(in.size() - 1, entry) &&
            a.pool.committed.size() == product(completed.begin, entry) && a.pool.pending.size() == product(completed.size(), entry),
            "verifier sparse attention must bind both original and exact pending key views");
    const auto target = std::as_bytes(a.output);
    for (const auto source : {std::as_bytes(a.queries), std::as_bytes(a.currentKeys), std::as_bytes(a.sinks),
            std::as_bytes(a.raw.committed), std::as_bytes(a.raw.pending), std::as_bytes(a.pool.committed),
            std::as_bytes(a.pool.pending), std::as_bytes(a.selected)})
        require(!overlaps(source, target), "verifier sparse attention output aliases a read owner");
    require(!overlaps(std::as_bytes(a.raw.committed), std::as_bytes(a.raw.pending)) &&
            !overlaps(std::as_bytes(a.pool.committed), std::as_bytes(a.pool.pending)),
            "verifier sparse attention pending keys may not borrow committed storage");
    // Validate CSA selection once per slot, not once per head; no worker may
    // throw from inside the OpenMP team or address an uncompleted pool row.
    if (a.ratio == 4)
        for (int r = 0; r < in.size(); ++r)
        {
            int previous = -1;
            bool padding = false;
            for (const int block : a.selected.subspan(static_cast<std::size_t>(r) * a.topK, a.topK))
            {
                if (block == -1) { padding = true; continue; }
                require(!padding && block > previous && block < (in.begin + r + 1) / a.ratio,
                        "verifier sparse attention selection is not the original sorted visible set");
                previous = block;
            }
        }
    forTasks(tasks, [&](int task) {
        const int row = task / a.heads, head = task % a.heads, position = in.begin + row;
        const auto offset = static_cast<std::size_t>(task) * dim;
        float decoded[kMaxHeadDim];
        SinkAttentionFold fold(a.queries.data() + offset, a.output.data() + offset, dim, a.scale, a.sinks[head]);
        const auto attend = [&](DeepSeekV4VerifierRowAddress address, DeepSeekV4VerifierPackedKeys banks) {
            const auto bank = address.bank == DeepSeekV4VerifierBank::Committed ? banks.committed : banks.pending;
            decodeKVEntry(a.format, bank.data() + static_cast<std::size_t>(address.row) * entry, decoded);
            fold.add(decoded);
        };
        // Exact ordinary M=1 order: chronological packed history, own
        // current unmaterialized key, then original compressed pool order.
        const auto past = a.frame.rawPositions(position);
        for (int p = past.begin; p < position; ++p) attend(a.frame.raw(position, p), a.raw);
        fold.add(a.currentKeys.data() + static_cast<std::size_t>(row) * dim);
        if (a.ratio == 128)
            for (int block = 0; block < (position + 1) / a.ratio; ++block)
                attend(a.frame.pool(a.ratio, position, block), a.pool);
        else if (a.ratio == 4)
            for (const int block : a.selected.subspan(static_cast<std::size_t>(row) * a.topK, a.topK))
            {
                if (block < 0) break;
                attend(a.frame.pool(a.ratio, position, block), a.pool);
            }
        fold.finish(a.rope, position);
    });
}

void runCPUDeepSeekV4DSparkBlockAttention(const DSparkBlockAttentionArgs &a, std::span<float> decodedContext)
{
    require(a.blockRows > 0 && a.heads > 0 && a.window > 0 && a.format.valid() &&
            a.format.headDim <= kMaxHeadDim && a.format.ropeDim == a.rope.ropeDim &&
            a.blockRows <= std::numeric_limits<int>::max() / a.heads,
            "DSpark block attention geometry");
    require(a.positions && a.query && a.blockKV && a.ring && a.sinks && a.output && a.output != a.query,
            "DSpark block attention requires bound ring and distinct query/output operands");
    require(a.positions[0] >= 0 && a.positions[0] <= std::numeric_limits<int>::max() - (a.blockRows - 1),
            "DSpark block attention position overflow");
    const auto frontier = contiguousStart(a.positions, a.blockRows);
    const int live = std::min(frontier, a.window);
    const int dim = a.format.headDim;
    require(decodedContext.size() >= static_cast<std::size_t>(live) * dim,
            "DSpark block attention scratch does not cover live context");
    const auto stride = static_cast<std::size_t>(a.format.entryBytes());
    // The fold order is physical, even after wrap. Decode each retained key
    // once (not once per query/head); inactive slots are never read.
    if (live != 0)
        forTasks(live, [&](int slot) {
            decodeKVEntry(a.format, a.ring + slot * stride, decodedContext.data() + static_cast<std::size_t>(slot) * dim);
        });
    forTasks(a.blockRows * a.heads, [&](int task) {
        const int row = task / a.heads;
        const int head = task % a.heads;
        const auto offset = static_cast<std::size_t>(task) * dim;
        SinkAttentionFold fold(a.query + offset, a.output + offset, dim, a.scale, a.sinks[head]);
        for (int slot = 0; slot < live; ++slot)
            fold.add(decodedContext.data() + static_cast<std::size_t>(slot) * dim);
        // Unlike target attention, even the first query sees the last draft row.
        for (int key = 0; key < a.blockRows; ++key)
            fold.add(a.blockKV + static_cast<std::size_t>(key) * dim);
        fold.finish(a.rope, frontier + row);
    });
}

void runCPUDeepSeekV4DSparkHCCapture(const DSparkHCCaptureArgs &a)
{
    require(a.rows >= 0 && a.hc > 0 && a.hidden > 0 && a.captures > 0 && a.capture >= 0 &&
            a.capture < a.captures && a.rows <= std::numeric_limits<int>::max() / a.hidden,
            "DSpark target capture geometry");
    if (a.rows == 0) return;
    require(a.trunk && a.output && a.trunk != a.output, "DSpark target capture requires distinct operands");
    forTasks(a.rows * a.hidden, [&](int task) {
        const int row = task / a.hidden, column = task % a.hidden;
        const auto start = static_cast<std::size_t>(row) * a.hc * a.hidden + column;
        float value = a.trunk[start];
        for (int copy = 1; copy < a.hc; ++copy) value += a.trunk[start + static_cast<std::size_t>(copy) * a.hidden];
        a.output[(static_cast<std::size_t>(row) * a.captures + a.capture) * a.hidden + column] =
            value / static_cast<float>(a.hc);
    });
}

void runCPUDeepSeekV4NextNJoin(const NextNJoinArgs &a)
{
    require(a.rows > 0 && a.hc > 0 && a.hidden > 0 && a.rows <= std::numeric_limits<int>::max() / a.hc && a.positions &&
            a.embedding && (a.leading || a.residuals) && (a.rows == 1 || a.residuals) && a.embeddingGain && a.hiddenGain && a.output,
            "NextN input join requires complete rows and gains");
    const auto normalize = [&](const float *in, const float *gain, float *out) {
        double ss = 0.0;
        for (int d = 0; d < a.hidden; ++d) ss += static_cast<double>(in[d]) * in[d];
        const float inv = 1.0f / sqrtf(static_cast<float>(ss / a.hidden) + a.normEps);
        for (int d = 0; d < a.hidden; ++d) out[d] = in[d] * inv * gain[d];
    };
    forTasks(a.rows, [&](int row) {
        const auto width = static_cast<std::size_t>(a.hidden);
        float *const out = a.output + static_cast<std::size_t>(row) * a.hc * 2 * width;
        const int source = a.leading ? row - 1 : row;
        const float *residual = source < 0 ? a.leading : a.residuals + static_cast<std::size_t>(source) * a.hc * width;
        normalize(a.embedding + static_cast<std::size_t>(row) * width, a.embeddingGain, out);
        if (a.positions[row] < 0)
        {
            // No residual precedes the first token. This row is never stored; its
            // embedding fills both halves so output checks still catch dead rows.
            for (int part = 1; part < 2 * a.hc; ++part) std::copy_n(out, width, out + static_cast<std::size_t>(part) * width);
            return;
        }
        for (int stream = 0; stream < a.hc; ++stream)
        {
            float *const joined = out + static_cast<std::size_t>(stream) * 2 * width;
            if (stream) std::copy_n(out, width, joined);
            normalize(residual + static_cast<std::size_t>(stream) * width, a.hiddenGain, joined + width);
        }
    });
}

void runCPUDeepSeekV4NextNStore(const NextNStoreArgs &a)
{
    require(a.rows > 0 && a.rows <= a.window && a.format.valid() && a.format.headDim <= kMaxHeadDim && a.positions &&
            a.latent && a.ring, "NextN store requires at most one window of exact rows");
    const int first = a.positions[0];
    require(first >= -1 && first <= std::numeric_limits<int>::max() - a.rows, "NextN store position range");
    for (int row = 1; row < a.rows; ++row) require(a.positions[row] == first + row, "NextN store rows must be contiguous");
    const auto stride = static_cast<std::size_t>(a.format.entryBytes());
    forTasks(a.rows, [&](int row) {
        const int position = a.positions[row];
        if (position < 0) return;
        qat::packKVEntry(a.format, a.latent + static_cast<std::size_t>(row) * a.format.headDim,
                         a.ring + static_cast<std::size_t>(position % a.window) * stride);
    });
}

void runCPUDeepSeekV4NextNAttention(const NextNAttentionArgs &a, std::span<float> decoded)
{
    require(a.heads > 0 && a.window > 1 && a.format.valid() && a.format.headDim <= kMaxHeadDim &&
            a.format.ropeDim == a.rope.ropeDim && a.step >= 0 && a.step < a.window && a.position >= a.step,
            "NextN attention geometry");
    require(a.query && a.key && a.ring && a.pending && a.sinks && a.output && a.output != a.query,
            "NextN attention requires bound context and distinct query/output operands");
    const int dim = a.format.headDim, committed = a.position - a.step;
    const int first = std::max(0, a.position - a.window + 1), live = a.position - first;
    require(decoded.size() >= static_cast<std::size_t>(live) * dim, "NextN attention scratch does not cover its window");
    const auto stride = static_cast<std::size_t>(a.format.entryBytes());
    // Same chronological key order as the target's own decode row. A proposal
    // record replaces the ring slot it would occupy without writing there.
    if (live != 0)
        forTasks(live, [&](int i) {
            const int key = first + i;
            const auto *record = key < committed ? a.ring + static_cast<std::size_t>(key % a.window) * stride
                                                 : a.pending + static_cast<std::size_t>(key - committed) * stride;
            decodeKVEntry(a.format, record, decoded.data() + static_cast<std::size_t>(i) * dim);
        });
    forTasks(a.heads, [&](int head) {
        const auto offset = static_cast<std::size_t>(head) * dim;
        SinkAttentionFold fold(a.query + offset, a.output + offset, dim, a.scale, a.sinks[head]);
        for (int i = 0; i < live; ++i) fold.add(decoded.data() + static_cast<std::size_t>(i) * dim);
        fold.add(a.key);
        fold.finish(a.rope, a.position);
    });
    qat::packKVEntry(a.format, a.key, a.pending + static_cast<std::size_t>(a.step) * stride);
}

std::unique_ptr<IDeepSeekV4Kernels> createCPUDeepSeekV4Kernels()
{
    return std::make_unique<CPUDeepSeekV4Kernels>();
}
} // namespace llaminar2::deepseek4

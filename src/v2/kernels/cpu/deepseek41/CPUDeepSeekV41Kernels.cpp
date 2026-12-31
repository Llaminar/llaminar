/**
 * @file CPUDeepSeekV41Kernels.cpp
 * @brief CPU DeepSeek-V4.1 primitives.
 *
 * Arithmetic per row is sequential and fixed. Attention and index scoring reuse the DeepSeek-V4 key tiles, whose
 * lanes each run the serial chain of one key, so neither the instruction set nor the worker count changes a bit.
 */
#include "kernels/deepseek41/DeepSeekV41Kernels.h"

#include "kernels/cpu/deepseek4/CPUPackedKeys.h"
#include "kernels/cpu/deepseek4/CPUResidualStreams.h"
#include "kernels/deepseek4/DeepSeekV4Math.h"
#include "utils/OpenMPUtils.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace llaminar2::deepseek41
{
namespace
{
namespace math = deepseek4::math;
namespace keys = deepseek4::cpu_keys;
constexpr int kStreams = 4, kMaxDim = deepseek4::kMaxHeadDim;
static_assert(IndexKeyFormat{128}.bytes() == deepseek4::PackedIndexerKeyFormat{128}.entryBytes() &&
              IndexKeyFormat{128}.scaleOffset() == deepseek4::PackedIndexerKeyFormat{128}.scaleOffset(),
              "the shared index tile reads the DeepSeek-V4 key layout");

void require(bool condition, const char *message)
{
    if (!condition) throw std::invalid_argument(std::string("DeepSeek-V4.1 CPU: ") + message);
}

template <class Function> void forTasks(int count, Function function)
{
    auto work = [&]() {
#pragma omp for schedule(static)
        for (int task = 0; task < count; ++task) function(task);
    };
    OMP_WORKSHARE_REGION(work);
}

std::size_t at(int row, std::size_t width) { return static_cast<std::size_t>(row) * width; }

float inverseRms(const float *x, int count, float eps)
{
    double sum = 0;
    for (int i = 0; i < count; ++i) sum += static_cast<double>(x[i]) * x[i];
    return 1.0f / sqrtf(static_cast<float>(sum / count) + eps);
}

void normalize(float *x, int dim, float eps, const float *gain)
{
    const float inverse = inverseRms(x, dim, eps);
    for (int c = 0; c < dim; ++c) x[c] = x[c] * inverse * gain[c];
}

/** @brief Replace values by what their record would return. */
template <class Format> void roundThrough(Format format, float *x)
{
    std::uint8_t record[kMaxDim + kMaxDim / 16];
    format.pack(x, record);
    for (int c = 0; c < format.dim; ++c) x[c] = format.value(record, c);
}

void decode(WindowKVFormat format, const std::uint8_t *record, float *out)
{
    const float *table = keys::e4m3Values();
    for (int b = 0; b < format.dim / format.kBlock; ++b)
    {
        const float scale = v4qat::exp2i(static_cast<int>(record[format.scaleOffset() + b]) - 127);
        for (int i = b * format.kBlock; i < (b + 1) * format.kBlock; ++i) out[i] = table[record[i]] * scale;
    }
}

void decode(CompressedKVFormat format, const std::uint8_t *record, float *out)
{
    static constexpr float kValue[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};
    const float *table = keys::e4m3Values();
    for (int b = 0; b < format.dim / format.kBlock; ++b)
    {
        const float scale = table[record[format.scaleOffset() + b]];
        const std::uint8_t *codes = record + b * format.kBlock / 2;
        for (int i = 0; i < format.kBlock / 2; ++i)
        {
            out[b * format.kBlock + 2 * i] = kValue[codes[i] & 15] * scale;
            out[b * format.kBlock + 2 * i + 1] = kValue[codes[i] >> 4] * scale;
        }
    }
}

bool validHead(int dim, const RopePolicy &rope)
{
    return dim > 0 && dim <= kMaxDim && dim % 32 == 0 && rope.ropeDim >= 0 && rope.ropeDim <= dim;
}
/** @brief One output of the mixer product. The lanes are part of the arithmetic, so every instruction set gives the same bits. */
float mixerDot(const float *x, const float *weight, int count)
{
    alignas(64) float lanes[kMixLanes] = {};
    int k = 0;
    for (; k + kMixLanes <= count; k += kMixLanes)
#pragma omp simd
        for (int lane = 0; lane < kMixLanes; ++lane) lanes[lane] = std::fma(x[k + lane], weight[k + lane], lanes[lane]);
    for (int lane = 0; k < count; ++k, ++lane) lanes[lane] = std::fma(x[k], weight[k], lanes[lane]);
    for (int half = kMixLanes / 2; half > 0; half /= 2)
        for (int lane = 0; lane < half; ++lane) lanes[lane] += lanes[lane + half];
    return lanes[0];
}
} // namespace

void cpuHCMix(const HCMixArgs &a)
{
    require(a.rows >= 0 && a.hidden > 0 && a.sinkhornIters > 0 && a.trunk && a.weight && a.mixes && a.scale && a.base && a.nextPre && a.post && a.comb,
            "the mixer needs every operand");
    const int width = kStreams * a.hidden;
    // By output, then row: one weight row serves all rows of the chunk.
    forTasks(24 * a.rows, [&](int task) {
        const int output = task / a.rows, r = task % a.rows;
        a.mixes[at(r, 24) + output] = mixerDot(a.trunk + at(r, width), a.weight + at(output, width), width);
    });
    forTasks(a.rows, [&](int r) {
        const float inverse = inverseRms(a.trunk + at(r, width), width, a.normEps);
        const float *m = a.mixes + at(r, 24);
        float *pre = a.nextPre + at(r, 4), *post = a.post + at(r, 4), *comb = a.comb + at(r, 16);
        for (int j = 0; j < 4; ++j) pre[j] = math::sigmoid(m[j] * inverse * a.scale[0] + a.base[j]) + a.hcEps;
        for (int j = 0; j < 4; ++j) post[j] = 2.0f * math::sigmoid(m[4 + j] * inverse * a.scale[1] + a.base[4 + j]);
        for (int i = 0; i < 16; ++i) comb[i] = m[8 + i] * inverse * a.scale[2] + a.base[8 + i];
        math::sinkhorn(comb, kStreams, a.sinkhornIters, a.hcEps);
    });
}

void cpuHCRead(const HCReadArgs &a)
{
    require(a.rows >= 0 && a.hidden > 0 && a.trunk && a.pre && a.gain && a.output, "the stream read needs every operand");
    const auto isa = activeISALevel();
    forTasks(a.rows, [&](int r) {
        float *out = a.output + at(r, a.hidden);
        deepseek4::cpu_streams::mix(isa, a.trunk + at(r, kStreams * a.hidden), kStreams, a.hidden, a.pre + at(r, 4), out);
        normalize(out, a.hidden, a.eps, a.gain);
    });
}

void cpuEngramWrite(const EngramWriteArgs &a)
{
    require(a.rows >= 0 && a.hidden > 0 && a.projected && a.weight && a.trunk, "the Engram write needs every operand");
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(a.hidden)));
    forTasks(a.rows, [&](int r) {
        if (a.enabled && !a.enabled[r]) return;
        const float *projected = a.projected + at(r, 5 * a.hidden), *value = projected + 4 * a.hidden;
        for (int s = 0; s < kStreams; ++s)
        {
            float *h = a.trunk + at(r, 4 * a.hidden) + s * a.hidden;
            const float *key = projected + s * a.hidden, *weight = a.weight + s * a.hidden;
            double dot = 0;
            for (int c = 0; c < a.hidden; ++c) dot += static_cast<double>(h[c] * weight[c]) * key[c];
            const float match = static_cast<float>(dot) * (inverseRms(h, a.hidden, a.eps) * inverseRms(key, a.hidden, a.eps)) * scale;
            const float gate = math::sigmoid(std::copysign(sqrtf(std::max(std::fabs(match), 1e-6f)), match));
            for (int c = 0; c < a.hidden; ++c) h[c] = h[c] + gate * value[c];
        }
    });
}

void cpuHeads(const HeadArgs &a)
{
    require(a.span.first >= 0 && a.span.rows >= 0 && a.heads > 0 && a.data && (!a.normalize || a.gain), "head operands are incomplete");
    require(a.rounding == HeadRounding::None || validHead(a.dim, a.rope), "head width has no stored format");
    forTasks(a.span.rows * a.heads, [&](int task) {
        float *x = a.data + at(task, a.dim);
        if (a.normalize) normalize(x, a.dim, a.eps, a.gain);
        if (a.rope.ropeDim > 0) deepseek41::rotateTail(x, a.dim, a.rope, a.span.first + task / a.heads, false);
        if (a.rounding == HeadRounding::WindowKV) roundThrough(WindowKVFormat{a.dim}, x);
        if (a.rounding == HeadRounding::IndexKey) roundThrough(IndexKeyFormat{a.dim}, x);
    });
}

void cpuCompress(const CompressArgs &a)
{
    require(a.span.first >= 0 && a.span.rows >= 0 && a.ratio > 0 && a.dim > 0 && a.kv && a.gain && a.latent, "compressor operands are incomplete");
    require(a.ratio == 1 || (a.score && a.carryKV && a.carryScore), "a pooling compressor needs scores and its open group");
    const int first = a.span.firstGroup(a.ratio), groups = a.span.endGroup(a.ratio) - first;
    forTasks(groups, [&](int g) {
        float *out = a.latent + at(g, a.dim);
        if (a.ratio == 1)
            std::copy_n(a.kv + at(g, a.dim), a.dim, out);
        else
        {
            const int begin = (first + g) * a.ratio;
            const auto row = [&](const float *chunk, const float *carry, int p) {
                return p >= a.span.first ? chunk + at(p - a.span.first, a.dim) : carry + at(p % a.ratio, a.dim);
            };
            for (int c = 0; c < a.dim; ++c)
            {
                float top = -std::numeric_limits<float>::infinity(), sum = 0, total = 0;
                for (int p = begin; p < begin + a.ratio; ++p) top = std::max(top, row(a.score, a.carryScore, p)[c]);
                for (int p = begin; p < begin + a.ratio; ++p)
                {
                    const float weight = expf(row(a.score, a.carryScore, p)[c] - top);
                    sum += weight;
                    total += weight * row(a.kv, a.carryKV, p)[c];
                }
                out[c] = total / sum;
            }
        }
        normalize(out, a.dim, a.eps, a.gain);
    });
    if (a.ratio == 1) return;
    for (int p = std::max(a.span.first, a.span.endGroup(a.ratio) * a.ratio); p < a.span.end(); ++p)
    {
        std::copy_n(a.kv + at(p - a.span.first, a.dim), a.dim, a.carryKV + at(p % a.ratio, a.dim));
        std::copy_n(a.score + at(p - a.span.first, a.dim), a.dim, a.carryScore + at(p % a.ratio, a.dim));
    }
}

void cpuPublish(const PublishArgs &a)
{
    require(a.span.first >= 0 && a.span.rows >= 0 && a.ratio > 0 && validHead(a.dim, a.rope) && a.values && a.pool, "record operands are incomplete");
    require(a.span.endGroup(a.ratio) <= a.poolRows, "compressed pool capacity exceeded");
    const int first = a.span.firstGroup(a.ratio);
    forTasks(a.span.endGroup(a.ratio) - first, [&](int g) {
        float x[kMaxDim];
        std::copy_n(a.values + at(g, a.dim), a.dim, x);
        if (a.gain) normalize(x, a.dim, a.eps, a.gain);
        if (a.rope.ropeDim > 0) deepseek41::rotateTail(x, a.dim, a.rope, (first + g) * a.ratio, false);
        if (a.record == PublishArgs::Record::CompressedKV)
            CompressedKVFormat{a.dim}.pack(x, a.pool + at(first + g, CompressedKVFormat{a.dim}.bytes()));
        else
            IndexKeyFormat{a.dim}.pack(x, a.pool + at(first + g, IndexKeyFormat{a.dim}.bytes()));
    });
}

void cpuShortlist(const ShortlistArgs &a)
{
    const bool twoLevel = a.use != CandidateUse::None;
    require(a.span.first >= 0 && a.span.rows >= 0 && a.heads > 0 && a.ratio > 0 && a.topK > 0 && a.scoreRows > 0 && a.query && a.weights &&
                a.pool && a.scores && a.selected && validHead(a.dim, {.ropeDim = 0}),
            "shortlist operands are incomplete");
    require(a.span.endGroup(a.ratio) <= a.poolRows, "index pool capacity exceeded");
    require(!twoLevel || (a.candidates && a.blockSize > 0 && (a.candidateBlocks - 1) * static_cast<std::int64_t>(a.blockSize) + 1 >= a.topK),
            "candidate blocks cannot fill the shortlist");
    constexpr int tileKeys = keys::kTileKeys;
    const auto isa = activeISALevel();
    const deepseek4::PackedIndexerKeyFormat format{a.dim};
    const auto bytes = static_cast<std::size_t>(format.entryBytes());
    const auto stride = a.scoreStride();
    for (int pass = 0; pass < a.span.rows; pass += a.scoreRows)
    {
        const int rows = std::min(a.scoreRows, a.span.rows - pass);
        const auto visible = [&](int r) { return (a.span.first + pass + r + 1) / a.ratio; };
        const auto kept = [&](int r) { return a.candidates + at(pass + r, a.candidateBlocks); };
        // Entries a row scores, in ascending order. All blocks but the newest are full.
        const auto extent = [&](int r) {
            if (a.use != CandidateUse::Restrict) return visible(r);
            const auto *const end = std::find(kept(r), kept(r) + a.candidateBlocks, -1);
            const int blocks = static_cast<int>(end - kept(r));
            return blocks == 0 ? 0 : (blocks - 1) * a.blockSize + std::min(a.blockSize, visible(r) - end[-1] * a.blockSize);
        };
        const auto entry = [&](int r, int i) {
            return a.use == CandidateUse::Restrict ? kept(r)[i / a.blockSize] * a.blockSize + i % a.blockSize : i;
        };
        int most = 0;
        for (int r = 0; r < rows; ++r) most = std::max(most, extent(r));
        const int tiles = (most + tileKeys - 1) / tileKeys;
        const int workers = llaminar::v2::inLexicalWorkshare() ? omp_get_num_threads() : omp_get_max_threads();
        const int width = keys::unitsPerTask(rows, std::max(tiles, 1), std::max(tiles, 1), 0, workers), parts = (tiles + width - 1) / width;
        forTasks(rows * parts, [&](int task) {
            const int r = task / parts, begin = task % parts * width * tileKeys, end = std::min(begin + width * tileKeys, extent(r));
            const auto head = at(pass + r, a.heads);
            keys::IndexTile tile;
            for (int i = begin; i < end; i += tileKeys)
            {
                const int count = std::min(tileKeys, end - i);
                const std::uint8_t *records[tileKeys];
                for (int k = 0; k < count; ++k) records[k] = a.pool + at(entry(r, i + k), bytes);
                keys::gather(isa, format, records, count, tile);
                keys::scores(isa, a.query + head * a.dim, a.weights + head, a.heads, a.weightScale, a.dim, tile, count, a.scores + r * stride + i);
            }
        });
        forTasks(rows, [&](int r) {
            float *scores = a.scores + static_cast<std::size_t>(r) * stride;
            std::int32_t *selected = a.selected + at(pass + r, a.topK);
            const int count = extent(r);
            keys::selectBest(scores, count, a.topK, selected);
            if (a.use == CandidateUse::Restrict)
                for (int i = 0; i < std::min(count, a.topK); ++i) selected[i] = entry(r, selected[i]);
            if (a.use != CandidateUse::Publish) return;
            // Fold every block into its first score; the shortlist no longer needs them.
            const int blocks = (count + a.blockSize - 1) / a.blockSize;
            for (int b = 0; b < blocks; ++b)
                scores[b] = b + 1 == blocks ? std::numeric_limits<float>::infinity()
                                            : *std::max_element(scores + b * a.blockSize, scores + (b + 1) * a.blockSize);
            keys::selectBest(scores, blocks, a.candidateBlocks, kept(r));
        });
    }
}

void cpuAttention(const AttentionArgs &a)
{
    require(a.queries.rows >= 0 && a.keys.first >= 0 && a.queries.first >= a.keys.first && a.queries.end() == a.keys.end() && a.heads > 0 &&
                a.window > 0 && validHead(a.dim, a.rope) && a.query && a.chunkKV && a.ring && a.sinks && a.output,
            "attention operands are incomplete");
    require(a.topK == 0 || (a.pool && a.selected), "a shortlist needs its compressed KV");
    if (a.queries.rows == 0) return;
    const auto isa = activeISALevel();
    const WindowKVFormat window{a.dim};
    const CompressedKVFormat compressed{a.dim};
    const int workers = llaminar::v2::inLexicalWorkshare() ? omp_get_num_threads() : omp_get_max_threads();
    const int width = keys::unitsPerTask(a.queries.rows, a.heads, keys::kTaskHeads, 2, workers), groups = (a.heads + width - 1) / width;
    forTasks(a.queries.rows * groups, [&](int task) {
        const int row = task / groups, head = task % groups * width, heads = std::min(width, a.heads - head);
        const int position = a.queries.first + row, first = std::max(0, position - a.window + 1), raw = position + 1 - first;
        const std::int32_t *chosen = a.topK ? a.selected + at(row, a.topK) : nullptr;
        const int picked = a.topK ? static_cast<int>(std::find(chosen, chosen + a.topK, -1) - chosen) : 0;
        const auto offset = (at(row, a.heads) + head) * a.dim;
        keys::attend(isa, a.query + offset, a.sinks + head, heads, a.dim, a.scale, raw + picked,
            [&](int i, float *buffer) -> const float * {
                if (i < raw && first + i >= a.keys.first) return a.chunkKV + at(first + i - a.keys.first, a.dim);
                if (i < raw) decode(window, a.ring + at((first + i) % a.window, window.bytes()), buffer);
                else decode(compressed, a.pool + at(chosen[i - raw], compressed.bytes()), buffer);
                return buffer;
            }, a.output + offset);
        for (int h = 0; h < heads; ++h)
        {
            float *out = a.output + offset + at(h, a.dim);
            if (a.rope.ropeDim > 0) deepseek41::rotateTail(out, a.dim, a.rope, position, true);
            roundThrough(window, out);
        }
    });
}

void cpuWindowStore(const WindowStoreArgs &a)
{
    require(a.span.first >= 0 && a.span.rows >= 0 && a.window > 0 && validHead(a.dim, {.ropeDim = 0}) && a.kv && a.ring, "window operands are incomplete");
    const WindowKVFormat format{a.dim};
    const int skip = std::max(0, a.span.rows - a.window);
    forTasks(a.span.rows - skip, [&](int i) {
        const int row = skip + i;
        format.pack(a.kv + at(row, a.dim), a.ring + at((a.span.first + row) % a.window, format.bytes()));
    });
}
} // namespace llaminar2::deepseek41

/**
 * @file DeepSeekV4VerifierRowSlices.h
 * @brief Row r of the operands of a grouped target forward, in the form of the operands of one decode row.
 *
 * The verifier binds every activation as a [rows, width] bank. The decode programs take one row. A slice keeps weights, policies and
 * scratch, moves every activation pointer to its row and names the position word of that row. Nothing is copied.
 */
#pragma once
#ifdef HAVE_CUDA
#include "kernels/cuda/deepseek4/CUDADeepSeekV4DecodeIngress.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4DecodeOutput.h"

#include <stdexcept>

namespace llaminar2::deepseek4::verifier_rows
{
    inline constexpr RowExtent kOneRow{1, nullptr};

    template <class T> [[nodiscard]] inline T *at(T *base, std::size_t row, std::size_t width) { return base ? base + row * width : nullptr; }

    [[nodiscard]] inline cuda::DecodeProjectionOutput slice(cuda::DecodeProjectionOutput p, std::size_t row)
    {
        p.output = at(p.output, row, static_cast<std::size_t>(p.columns));
        return p;
    }
    [[nodiscard]] inline HeadNormRopeArgs slice(HeadNormRopeArgs a, std::size_t row)
    {
        a.extent = kOneRow;
        a.positions = at(a.positions, row, 1u);
        a.data = at(a.data, row, static_cast<std::size_t>(a.heads) * a.headDim);
        return a;
    }
    /** @param mixWidth Columns of the mixer result of this read. */
    [[nodiscard]] inline HCReadArgs slice(HCReadArgs a, std::size_t row, std::size_t mixWidth)
    {
        const auto hc = static_cast<std::size_t>(a.hc), hidden = static_cast<std::size_t>(a.hidden);
        a.extent = kOneRow;
        a.trunk = at(a.trunk, row, hc * hidden);
        a.mixes = at(a.mixes, row, mixWidth);
        a.mixed = at(a.mixed, row, hidden);
        a.output = at(a.output, row, hidden);
        a.post = at(a.post, row, hc);
        a.comb = at(a.comb, row, hc * hc);
        return a;
    }
    [[nodiscard]] inline HCWriteArgs slice(HCWriteArgs a, std::size_t row)
    {
        const auto hc = static_cast<std::size_t>(a.hc), hidden = static_cast<std::size_t>(a.hidden);
        a.extent = kOneRow;
        a.block = at(a.block, row, hidden);
        a.post = at(a.post, row, hc);
        a.comb = at(a.comb, row, hc * hc);
        a.trunk = at(a.trunk, row, hc * hidden);
        a.output = at(a.output, row, hc * hidden);
        return a;
    }
    /** @throws std::invalid_argument For a preceding FFN that arrives through a collective inside the kernel: rows receive complete blocks. */
    [[nodiscard]] inline cuda::IngressFFN slice(cuda::IngressFFN f, std::size_t row)
    {
        if (f.sum.endpoints || f.cohort.present()) throw std::invalid_argument("DeepSeek-V4 verifier rows read the preceding FFN as complete rows only");
        const auto hidden = static_cast<std::size_t>(f.write.hidden);
        f.write = slice(f.write, row);
        f.routed = at(f.routed, row, hidden);
        return f;
    }
    /**
     * @brief Projections and finishes of row @p row. The caller adds the committed state of the compressors, which the verifier binds elsewhere.
     */
    [[nodiscard]] inline cuda::DecodeIngressBinding slice(const cuda::DecodeIngressBinding &all, std::size_t row)
    {
        cuda::DecodeIngressBinding one = all;
        one.mixes = slice(all.mixes, row);
        one.read = slice(all.read, row, static_cast<std::size_t>(all.mixes.columns));
        one.queryA = slice(all.queryA, row);
        one.queryBottleneck = slice(all.queryBottleneck, row);
        one.queryB = slice(all.queryB, row);
        one.queryFinish = slice(all.queryFinish, row);
        one.rawKV = slice(all.rawKV, row);
        one.rawFinish = slice(all.rawFinish, row);
        if (all.compressor) one.compressor = cuda::DecodeCompressorInputs{slice(all.compressor->kv, row), slice(all.compressor->score, row), std::nullopt};
        if (all.indexer)
            one.indexer = cuda::DecodeIndexerInputs{{slice(all.indexer->compressor.kv, row), slice(all.indexer->compressor.score, row), std::nullopt},
                slice(all.indexer->weights, row), slice(all.indexer->query, row), slice(all.indexer->queryFinish, row)};
        if (all.priorFFN) one.priorFFN = slice(*all.priorFFN, row);
        return one;
    }
    /** @brief The output projection of row @p row. The caller names the raw retirement of that row. */
    [[nodiscard]] inline cuda::AttentionOutputPartialBinding slice(const cuda::AttentionOutputPartialBinding &all, std::size_t row)
    {
        if (all.sum.endpoints) throw std::invalid_argument("DeepSeek-V4 verifier rows publish complete partial rows, not an inline sum");
        cuda::AttentionOutputPartialBinding one = all;
        const auto columns = static_cast<std::size_t>(all.columns);
        if (all.partial.size() < (row + 1u) * columns) throw std::invalid_argument("DeepSeek-V4 verifier rows: the output partial has fewer rows");
        one.lowRank.extent = kOneRow;
        one.lowRank.input = at(all.lowRank.input, row, static_cast<std::size_t>(all.lowRank.groups) * all.lowRank.groupWidth);
        one.lowRank.output = at(all.lowRank.output, row, static_cast<std::size_t>(all.lowRank.groups) * all.lowRank.rank);
        one.partial = all.partial.subspan(row * columns, columns);
        one.raw.reset();
        return one;
    }
}
#endif

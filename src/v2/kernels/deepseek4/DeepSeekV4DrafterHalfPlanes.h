/** @file DeepSeekV4DrafterHalfPlanes.h
 * @brief FP8 operands of one drafter stage for one of two tensor-parallel participants.
 *
 * A drafter stage has the matrices of a target layer without compression, but every participant loads them whole. The decode dataflows compute
 * the half of a participant: 32 of 64 heads, 4 of 8 output groups, 1024 of 2048 middle columns of the shared expert. This file cuts these halves
 * from the BF16 source and packs them in the encoding of the target planes (DeepSeekV4ProjectionFP8Planes.h, DeepSeekV4SharedFP8Geometry.h).
 *
 * The cuts lie on borders of the 128 x 128 blocks that share an exponent, so a packed half is the same cut of the packed whole. Packing throws
 * when a weight is not exactly representable: such a drafter keeps the programs that read its own format.
 */
#pragma once
#include "kernels/deepseek4/DeepSeekV4DecodeFlow.h"
#include "kernels/deepseek4/DeepSeekV4SharedFP8WeightEncoding.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace llaminar2::deepseek4
{
/** @brief Order of the packed operands. Gate and Up of the shared expert are one interleaved operand. */
enum class DrafterHalfPlane : std::uint8_t { QueryA, KV, QueryB, OutputA, OutputB, SharedGateUp, SharedDown, Count };

/** @brief Matrix [rows, width] of the source and the part that one participant computes. */
struct DrafterHalfCut
{
    unsigned rows, width;             ///< Whole matrix.
    unsigned firstRow, partRows, firstColumn, partWidth;
    [[nodiscard]] constexpr std::size_t cells() const noexcept { return std::size_t(partRows) * partWidth; }
};

/** @brief Offsets of all operands of one stage in one allocation. The shapes are those of the published DeepSeek-V4 drafters. */
struct DrafterHalfLayout
{
    static constexpr unsigned kHidden = 4096, kLatent = 512, kQueryRank = 1024, kQueryWidth = 32768, kOutputWidth = 8192, kMiddle = 2048;
    static constexpr unsigned kParticipants = 2;
    static constexpr std::size_t kAlignment = 256, kPlanes = static_cast<std::size_t>(DrafterHalfPlane::Count);

    /** @throws std::invalid_argument For a third participant or an unknown operand. */
    [[nodiscard]] static constexpr DrafterHalfCut cut(DrafterHalfPlane plane, unsigned half)
    {
        if (half >= kParticipants) throw std::invalid_argument("DeepSeek-V4 drafter halves exist for two participants");
        const auto byRows = [&](unsigned rows, unsigned width) { return DrafterHalfCut{rows, width, half * rows / 2u, rows / 2u, 0u, width}; };
        const auto byColumns = [&](unsigned rows, unsigned width) { return DrafterHalfCut{rows, width, 0u, rows, half * width / 2u, width / 2u}; };
        switch (plane)
        {
        case DrafterHalfPlane::QueryA: return {kQueryRank, kHidden, 0u, kQueryRank, 0u, kHidden}; // Every participant needs the whole rank.
        case DrafterHalfPlane::KV: return {kLatent, kHidden, 0u, kLatent, 0u, kHidden};
        case DrafterHalfPlane::QueryB: return byRows(kQueryWidth, kQueryRank);
        case DrafterHalfPlane::OutputA: return byRows(kOutputWidth, kHidden);
        case DrafterHalfPlane::OutputB: return byColumns(kHidden, kOutputWidth);
        case DrafterHalfPlane::SharedGateUp: return byRows(kMiddle, kHidden); // Gate and Up each.
        case DrafterHalfPlane::SharedDown: return byColumns(kHidden, kMiddle);
        case DrafterHalfPlane::Count: break;
        }
        throw std::invalid_argument("DeepSeek-V4 drafter: unknown FP8 operand");
    }
    /** @return Codes followed by the exponents of the operand. */
    [[nodiscard]] static constexpr SharedFP8Geometry::WeightPlane plane(DrafterHalfPlane which)
    {
        const auto c = cut(which, 0u);
        return which == DrafterHalfPlane::SharedGateUp ? SharedFP8Geometry::pairedGateUpPlane() : SharedFP8Geometry::weightPlane(c.partRows, c.partWidth);
    }
    [[nodiscard]] static constexpr std::size_t offset(DrafterHalfPlane which)
    {
        std::size_t at = 0;
        for (std::size_t i = 0; i < static_cast<std::size_t>(which); ++i)
            at += (plane(static_cast<DrafterHalfPlane>(i)).bytes() + kAlignment - 1u) / kAlignment * kAlignment;
        return at;
    }
    /** @return Bytes of one stage. */
    [[nodiscard]] static constexpr std::size_t bytes() { return offset(DrafterHalfPlane::Count); }
    /** @return Operand of the decode dataflow in the uploaded allocation. Not for the shared expert, which has its own prepared view. */
    [[nodiscard]] static decode_flow::ExactMatrix matrix(const std::uint8_t *base, DrafterHalfPlane which)
    {
        if (which >= DrafterHalfPlane::SharedGateUp) throw std::invalid_argument("DeepSeek-V4 drafter: the shared expert is no plain FP8 matrix");
        return {base + offset(which), base + offset(which) + plane(which).codes};
    }
};
static_assert(DrafterHalfLayout::kMiddle / 2u == SharedFP8Geometry::intermediate && DrafterHalfLayout::kHidden == SharedFP8Geometry::hidden);

/** @brief The BF16 sources of one stage. Every span is a whole matrix, rows by width as in DrafterHalfLayout::cut(). */
struct DrafterHalfSources
{
    std::span<const std::uint16_t> queryA, kv, queryB, outputA, outputB, sharedGate, sharedUp, sharedDown;
};

/** @return BF16 words of scratch that packDrafterHalfPlane() needs for one operand. */
[[nodiscard]] constexpr std::size_t drafterHalfScratchWords(DrafterHalfPlane which)
{
    if (which == DrafterHalfPlane::SharedGateUp) return (SharedFP8Geometry::packStagingBytes() + 1u) / 2u;
    const auto c = DrafterHalfLayout::cut(which, 0u);
    return c.partWidth == c.width ? 0u : c.cells();
}

/**
 * @brief Pack one operand of a stage for one participant.
 * @param output DrafterHalfLayout::plane(which).bytes() bytes: codes, then exponents.
 * @param scratch drafterHalfScratchWords(which) words.
 * @throws std::invalid_argument For wrong extents, or for a weight that FP8 does not hold exactly.
 */
inline void packDrafterHalfPlane(const DrafterHalfSources &s, unsigned half, DrafterHalfPlane which, std::span<std::uint8_t> output,
    std::span<std::uint16_t> scratch)
{
    using P = DrafterHalfPlane;
    using L = DrafterHalfLayout;
    const auto c = L::cut(which, half);
    const auto plane = L::plane(which);
    if (output.size() != plane.bytes() || scratch.size() != drafterHalfScratchWords(which))
        throw std::invalid_argument("DeepSeek-V4 drafter FP8 halves: wrong output or scratch size");
    const auto whole = [&](std::span<const std::uint16_t> source) {
        if (source.size() != std::size_t(c.rows) * c.width) throw std::invalid_argument("DeepSeek-V4 drafter FP8 halves: wrong source size");
        return source;
    };
    const auto rows = [&](std::span<const std::uint16_t> source) { return whole(source).subspan(std::size_t(c.firstRow) * c.width, c.cells()); };
    if (which == P::SharedGateUp)
    {
        const std::span staging(reinterpret_cast<std::uint8_t *>(scratch.data()), SharedFP8Geometry::packStagingBytes());
        SharedFP8WeightEncoding::packGateUp(rows(s.sharedGate), rows(s.sharedUp), output, staging);
        return;
    }
    const auto source = [&] {
        switch (which)
        {
        case P::QueryA: return s.queryA;
        case P::KV: return s.kv;
        case P::QueryB: return s.queryB;
        case P::OutputA: return s.outputA;
        case P::OutputB: return s.outputB;
        case P::SharedDown: return s.sharedDown;
        default: throw std::invalid_argument("DeepSeek-V4 drafter: unknown FP8 operand");
        }
    }();
    std::span<const std::uint16_t> part;
    if (c.partWidth == c.width) part = rows(source);
    else // A cut by columns is no interval of the source.
    {
        for (unsigned row = 0; row < c.partRows; ++row)
            std::copy_n(whole(source).begin() + std::ptrdiff_t(std::size_t(c.firstRow + row) * c.width + c.firstColumn), c.partWidth,
                scratch.begin() + std::ptrdiff_t(std::size_t(row) * c.partWidth));
        part = scratch;
    }
    SharedFP8WeightEncoding::packLosslessly(part, c.partRows, c.partWidth, output.first(plane.codes), output.last(plane.scales));
}

/** @brief Pack all operands of a stage into one image of DrafterHalfLayout::bytes() bytes. Gaps between the operands are cleared. */
inline void packDrafterHalf(const DrafterHalfSources &s, unsigned half, std::span<std::uint8_t> output)
{
    using L = DrafterHalfLayout;
    if (output.size() != L::bytes()) throw std::invalid_argument("DeepSeek-V4 drafter FP8 halves: wrong output size");
    std::fill(output.begin(), output.end(), std::uint8_t{0});
    for (std::size_t i = 0; i < L::kPlanes; ++i)
    {
        const auto which = static_cast<DrafterHalfPlane>(i);
        std::vector<std::uint16_t> scratch(drafterHalfScratchWords(which));
        packDrafterHalfPlane(s, half, which, output.subspan(L::offset(which), L::plane(which).bytes()), scratch);
    }
}
} // namespace llaminar2::deepseek4

/** @file Test__DeepSeekV4DrafterHalfPlanes.cpp
 * @brief The packed half of a drafter matrix is the same cut of the packed whole, and weights that FP8 does not hold are refused.
 */
#include "kernels/deepseek4/DeepSeekV4DrafterHalfPlanes.h"
#include "models/deepseek4/DeepSeekV4DrafterHalfLoad.h"

#include <gtest/gtest.h>
#include <bit>
#include <random>

using namespace llaminar2::deepseek4;
namespace
{
using P = DrafterHalfPlane;
using L = DrafterHalfLayout;
using Encoding = SharedFP8WeightEncoding;

/** Random weights as an FP8 checkpoint has them: one power of two per block of 128 x 128. */
std::vector<std::uint16_t> weights(unsigned rows, unsigned width, unsigned seed)
{
    std::mt19937 random(seed);
    std::vector<std::uint8_t> exponents(std::size_t(rows / 128u) * (width / 128u));
    for (auto &e : exponents) e = static_cast<std::uint8_t>(112u + random() % 6u);
    std::vector<std::uint16_t> out(std::size_t(rows) * width);
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned k = 0; k < width; ++k)
        {
            const auto bits = random();
            const auto code = static_cast<std::uint8_t>((bits & 128u) | (bits >> 8) % 127u);
            const float v = Encoding::decode(code, exponents[std::size_t(r / 128u) * (width / 128u) + k / 128u]);
            out[std::size_t(r) * width + k] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(v) >> 16);
        }
    return out;
}
struct Stage
{
    std::vector<std::uint16_t> queryA = weights(1024, 4096, 1), kv = weights(512, 4096, 2), queryB = weights(32768, 1024, 3), outputA = weights(8192, 4096, 4),
        outputB = weights(4096, 8192, 5), gate = weights(2048, 4096, 6), up = weights(2048, 4096, 7), down = weights(4096, 2048, 8);
    DrafterHalfSources sources() const { return {queryA, kv, queryB, outputA, outputB, gate, up, down}; }
};
}

TEST(DeepSeekV4DrafterHalfPlanes, EveryHalfDecodesToItsCutOfTheSource)
{
    const Stage stage;
    const auto s = stage.sources();
    std::vector<std::uint8_t> packed(L::bytes());
    for (unsigned half : {0u, 1u})
    {
        SCOPED_TRACE(half);
        std::fill(packed.begin(), packed.end(), 0xa5); // Old contents must not survive.
        packDrafterHalf(s, half, packed);
        const auto check = [&](std::span<const std::uint16_t> source, P which, auto physicalRow, unsigned exponentRows) {
            const auto c = L::cut(which, half);
            const auto *const codes = packed.data() + L::offset(which), *const exponents = codes + L::plane(which).codes;
            std::size_t wrong = 0;
            for (unsigned r = 0; r < c.partRows; ++r)
                for (unsigned k = 0; k < c.partWidth; ++k)
                {
                    const std::size_t row = physicalRow(r);
                    const float v = Encoding::decode(codes[row * c.partWidth + k], exponents[row / exponentRows * (c.partWidth / 128u) + k / 128u]);
                    wrong += std::bit_cast<std::uint32_t>(v) != std::uint32_t(source[std::size_t(c.firstRow + r) * c.width + c.firstColumn + k]) << 16;
                }
            EXPECT_EQ(wrong, 0u) << "operand " << int(which);
        };
        const auto same = [](unsigned r) { return r; };
        check(s.queryA, P::QueryA, same, 128u);
        check(s.kv, P::KV, same, 128u);
        check(s.queryB, P::QueryB, same, 128u);
        check(s.outputA, P::OutputA, same, 128u);
        check(s.outputB, P::OutputB, same, 128u);
        check(s.sharedDown, P::SharedDown, same, 128u);
        check(s.sharedGate, P::SharedGateUp, [](unsigned r) { return SharedFP8Geometry::pairedRow(r, false); }, 64u);
        check(s.sharedUp, P::SharedGateUp, [](unsigned r) { return SharedFP8Geometry::pairedRow(r, true); }, 64u);
    }
}

TEST(DeepSeekV4DrafterHalfPlanes, OperandsAreAlignedAndDisjoint)
{
    std::size_t end = 0;
    for (std::size_t i = 0; i < L::kPlanes; ++i)
    {
        const auto which = static_cast<P>(i);
        EXPECT_EQ(L::offset(which) % L::kAlignment, 0u);
        EXPECT_GE(L::offset(which), end);
        end = L::offset(which) + L::plane(which).bytes();
        const auto a = L::cut(which, 0u), b = L::cut(which, 1u);
        const bool whole = which == P::QueryA || which == P::KV;
        EXPECT_EQ(a.cells() + (whole ? 0u : b.cells()), std::size_t(a.rows) * a.width) << "the halves must cover the matrix once";
    }
    EXPECT_LE(end, L::bytes());
    EXPECT_THROW((void)L::cut(P::QueryB, 2u), std::invalid_argument);
    EXPECT_THROW((void)L::matrix(nullptr, P::SharedDown), std::invalid_argument);
}

TEST(DeepSeekV4DrafterHalfPlanes, RefusesWeightsThatFP8DoesNotHold)
{
    Stage stage;
    std::vector<std::uint8_t> packed(L::bytes());
    stage.outputB[4096] = 0x3f81u; // 1.0078125 needs seven bits of mantissa. First column of the second half.
    EXPECT_NO_THROW(packDrafterHalf(stage.sources(), 0u, packed));
    EXPECT_THROW(packDrafterHalf(stage.sources(), 1u, packed), std::invalid_argument);
    auto s = stage.sources();
    s.kv = s.kv.first(s.kv.size() - 1u);
    EXPECT_THROW(packDrafterHalf(s, 0u, packed), std::invalid_argument);
    EXPECT_THROW(packDrafterHalf(stage.sources(), 0u, std::span{packed}.first(1u)), std::invalid_argument);
}

TEST(DeepSeekV4DrafterHalfPlanes, QuoteChargesEveryStageAndTheLargestScratch)
{
    using namespace llaminar2;
    std::size_t payload = 0, largest = 0, scratch = 0;
    for (std::size_t i = 0; i < L::kPlanes; ++i)
    {
        const auto which = static_cast<P>(i);
        payload += L::plane(which).bytes();
        largest = std::max(largest, L::plane(which).bytes());
        scratch = std::max(scratch, drafterHalfScratchWords(which) * sizeof(std::uint16_t));
    }
    // Half of 256 experts with three matrices of 4096 x 2048 weights in FP4 with one exponent byte per 32: 1.7 GB a stage, not 3.4.
    constexpr int experts = 256;
    payload += std::size_t(experts) * 3u * 4096u * 1024u / 32u * 17u;
    const auto one = quoteDrafterHalves(1u, experts, DeviceId::cuda(0)), three = quoteDrafterHalves(3u, experts, DeviceId::cuda(1));
    EXPECT_GE(one.retainedBytes, payload);
    EXPECT_GE(three.retainedBytes, 3u * payload);
    EXPECT_LE(three.retainedBytes, 3u * payload + 3u * (L::kPlanes + 2u * kDrafterExpertMatrices) * 4096u); // Nothing but alignment beside the payload.
    EXPECT_GE(one.staging.staging_slot_bytes, largest); // An operand is packed into one slot.
    EXPECT_EQ(one.hostStagingBytes, one.staging.host_staging_bytes + scratch);
    EXPECT_EQ(three.hostStagingBytes, one.hostStagingBytes); // Stages are packed one after the other.
}

/** @test Any split of the upload yields the same bytes, and the two participants together have every byte of the source once. */
TEST(DeepSeekV4DrafterHalfPlanes, ExpertHalvesJoinToTheWholeTensorInEveryUploadSize)
{
    constexpr std::size_t rows = 6, columns = 4, experts = 3, block = 17; // Small matrices in the layout of the file: [expert][row][block].
    std::vector<std::byte> whole(experts * rows * columns * block);
    for (std::size_t i = 0; i < whole.size(); ++i) whole[i] = static_cast<std::byte>((i * 131u + i / 251u) & 255u);
    for (const bool byRows : {true, false})
    {
        const std::size_t run = byRows ? rows / 2 * columns * block : columns / 2 * block;
        std::vector<std::byte> joined(whole.size());
        for (unsigned half = 0; half < 2u; ++half)
        {
            std::vector<std::byte> once(whole.size() / 2);
            copyDrafterExpertHalves(whole, run, half, 0, once);
            for (std::size_t expert = 0, at = 0; expert < experts; ++expert)
                for (std::size_t row = byRows ? half * rows / 2 : 0; row < (byRows ? (half + 1) * rows / 2 : rows); ++row)
                    for (std::size_t b = byRows ? 0 : half * columns / 2; b < (byRows ? columns : (half + 1) * columns / 2); ++b)
                        for (std::size_t i = 0; i < block; ++i, ++at)
                        {
                            const std::size_t source = ((expert * rows + row) * columns + b) * block + i;
                            ASSERT_EQ(once[at], whole[source]) << at;
                            joined[source] = once[at];
                        }
            for (const std::size_t step : {std::size_t(1), std::size_t(7), run, run + 5, once.size()})
            {
                std::vector<std::byte> parts(once.size());
                for (std::size_t at = 0; at < parts.size(); at += step)
                    copyDrafterExpertHalves(whole, run, half, at, std::span(parts).subspan(at, std::min(step, parts.size() - at)));
                EXPECT_EQ(parts, once) << step;
            }
        }
        EXPECT_EQ(joined, whole);
    }
    std::vector<std::byte> out(2);
    EXPECT_THROW(copyDrafterExpertHalves(whole, block, 2u, 0, out), std::invalid_argument);
    EXPECT_THROW(copyDrafterExpertHalves(whole, block, 0u, whole.size() / 2 - 1, out), std::invalid_argument);
    EXPECT_THROW(copyDrafterExpertHalves(std::span(whole).first(block * 3), block, 0u, 0, out), std::invalid_argument);
}

TEST(DeepSeekV4DrafterHalfPlanes, OneOperandNeedsItsExactScratch)
{
    const Stage stage;
    std::vector<std::uint8_t> output(L::plane(P::OutputB).bytes());
    std::vector<std::uint16_t> scratch(drafterHalfScratchWords(P::OutputB) - 1u);
    EXPECT_THROW(packDrafterHalfPlane(stage.sources(), 0u, P::OutputB, output, scratch), std::invalid_argument);
    EXPECT_EQ(drafterHalfScratchWords(P::QueryB), 0u); // A cut by rows is read in place.
}

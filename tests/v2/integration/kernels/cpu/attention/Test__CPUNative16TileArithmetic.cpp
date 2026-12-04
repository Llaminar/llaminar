/**
 * @file Test__CPUNative16TileArithmetic.cpp
 * @brief The shared pre-widened FP16 value tile must reproduce native-row bytes.
 *
 * The shared CPU attention traversal widens each four-token FP16 value group
 * once and lets every query row of the KV head consume it. A regression found
 * during slice 3.1 showed why this needs a pinned contract: accumulating the
 * widened FP32 tile through a float-typed instantiation of the native
 * accumulator let GCC (-ffp-contract=fast) contract the coordinate tail
 * `w0*a + w1*b + w2*c + w3*e` differently, so non-16-multiple widths changed
 * output bytes. A restated fused order did not fix it either: the 781449d14
 * native body associates the tail around an out-of-line FP16 conversion, and
 * a source-level order cannot reproduce every compiler decision.
 *
 * The tile therefore covers only full vector lanes, with the native explicit
 * FMA order, and hands every remaining coordinate to the native accumulator
 * body itself. This test pins that native rows and the tile produce identical
 * bytes for every width from 1 to 80 plus 128 and 256, under the runtime ISA
 * of the process. CMake registers one test per native ISA cell of the
 * compiled envelope plus scalar, each selecting its ISA through
 * LLAMINAR_ISA_LEVEL; an unavailable registered ISA fails admission rather
 * than skipping.
 */

#include <gtest/gtest.h>

#include "kernels/cpu/attention/CPUFlashAttentionKernelT.h"
#include "tensors/FP16Utils.h"
#include "utils/CPUFeatures.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

using namespace llaminar2;

/** @brief Friend of the CPU attention kernel; compares its native and tile V programs. */
class CPUNative16TileArithmeticTest : public ::testing::Test
{
protected:
    using Kernel = CPUFlashAttentionKernelT<ActivationPrecision::FP32>;
    using Format = Kernel::Native16BitKVFormat;

    /** @brief Compare native FP16 rows with the shared tile at every width under the active ISA. */
    static void expectTileMatchesNativeRows()
    {
        std::mt19937 rng(20261201u);
        std::uniform_real_distribution<float> distribution(-0.35f, 0.35f);
        std::vector<int> widths;
        for (int width = 1; width <= 80; ++width) widths.push_back(width);
        widths.push_back(128);
        widths.push_back(256);
        Kernel::FP16ValueTile tile;
        for (const int width : widths)
        {
            for (int trial = 0; trial < 64; ++trial)
            {
                alignas(64) std::uint16_t native[4][256];
                for (int row = 0; row < 4; ++row)
                    for (int d = 0; d < width; ++d)
                        native[row][d] = fp32_to_fp16(distribution(rng));
                float weights[4];
                for (float &weight : weights) weight = std::abs(distribution(rng)) * 3.0f;
                alignas(64) float from_native[256];
                alignas(64) float from_tile[256];
                for (int d = 0; d < width; ++d) from_native[d] = from_tile[d] = distribution(rng);

                Kernel::accum_native16_4row<Format::FP16>(from_native, native[0], weights[0], native[1],
                    weights[1], native[2], weights[2], native[3], weights[3], width);
                Kernel::widenFP16ValueTile({native[0], native[1], native[2], native[3]}, tile, width);
                Kernel::accumulateFP16Tile4Row(from_tile, tile, weights, width);
                ASSERT_EQ(std::memcmp(from_native, from_tile, sizeof(float) * width), 0)
                    << "ISA=" << static_cast<int>(activeISALevel()) << " width=" << width
                    << " trial=" << trial;
            }
        }
    }
};

TEST_F(CPUNative16TileArithmeticTest, SharedFP16TileMatchesNativeRowsAtEveryWidth)
{
    expectTileMatchesNativeRows();
}

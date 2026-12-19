/**
 * @file CPUNativeMXFP4GroupedAVX512.h
 * @brief Register-stationary eight-row microtile for host-served MXFP4 prefill.
 */
#pragma once

#include "CPUNativeQuantisedGemv.h"

#include <algorithm>

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
namespace llaminar2::cpu::native_quantised
{
    inline constexpr int kMXFP4GroupedAVX512Rows = 8;

    /**
     * @brief Execute eight live gathered router rows against one prepared 64-column chunk.
     * @details Each integer weight vector is decoded once for eight rows. Process
     * one ZMM output stripe and one admitted K partition at a time to keep the
     * integer and FP32 chains in registers. A partition's first result is stored
     * in the caller's strip; subsequent results fold into that same hot strip in
     * increasing partition order, exactly as the serial and four-row paths do.
     * A live route tail is owned by the caller's original narrower tile entries.
     */
    template<CPUProjectionNumericalPolicy Policy>
    [[gnu::noinline]] inline void groupedMXFP4RowsAVX512(
        const CPUNativeQuantisedPackedWeights &packed, const Q8_1Block *const *activation,
        float (*output)[64], int chunk, int blocks, int partitions, int blocksPerPartition, __m512i table)
    {
        constexpr int rows = kMXFP4GroupedAVX512Rows;
        constexpr int bias = nibbleWeightBias(kNativeQuantisedMXFP4Codebook);
        const auto mask = _mm512_set1_epi8(15);
        for (int partition = 0; partition < partitions; ++partition)
        {
            const int begin = partition * blocksPerPartition;
            const int end = std::min(begin + blocksPerPartition, blocks);
            for (int stripe = 0; stripe < 4; ++stripe)
            {
                __m512 accumulators[rows]{};
                for (int kb = begin; kb < end; ++kb)
                {
                    const auto *const unit = packed.admittedBlockUnit(chunk, kb);
                    __m512i dots[rows]{};
#pragma GCC unroll 1
                    for (int group = 0; group < 4; ++group)
                    {
                        const auto codes = _mm512_loadu_si512(unit + group * 256 + stripe * 64);
                        const auto low = decode_low_nibbles_avx512_static<NibbleDecodeKind::LUT>(codes, table, mask);
                        const auto high = decode_high_nibbles_avx512_static<NibbleDecodeKind::LUT>(codes, table, mask);
#pragma GCC unroll 8
                        for (int row = 0; row < rows; ++row)
                        {
                            const Q8_1Block &a = activation[row][kb];
                            dots[row] = _mm512_dpbusd_epi32(dots[row], low, _mm512_set1_epi32(nativeActivationWord(a, group * 4)));
                            dots[row] = _mm512_dpbusd_epi32(dots[row], high, _mm512_set1_epi32(nativeActivationWord(a, group * 4 + 16)));
                        }
                    }
                    const auto factors = loadNibbleFactors512(packed, chunk, kb, stripe * 16);
#pragma GCC unroll 8
                    for (int row = 0; row < rows; ++row)
                    {
                        const Q8_1Block &a = activation[row][kb];
                        const auto dot = correctNibbleDot512(dots[row], a, bias);
                        accumulators[row] = accumulateSingleScaleBlockAVX512(accumulators[row], dot, factors.primary,
                            nativeQuantisedFP16ScaleToFP32(a.d), Policy);
                    }
                }
#pragma GCC unroll 8
                for (int row = 0; row < rows; ++row)
                {
                    float *const destination = output[row] + stripe * 16;
                    const auto result = partition == 0 ? accumulators[row]
                        : _mm512_add_ps(_mm512_loadu_ps(destination), accumulators[row]);
                    _mm512_storeu_ps(destination, result);
                }
            }
        }
    }
}
#endif

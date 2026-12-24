/**
 * @file CPULMHeadShadowScreen.cpp
 * @brief CPU AVX-512/AVX2/NEON/Scalar Q4_0 shadow-screened LMHead & compact verifier argmax.
 */

#include "CPULMHeadShadowScreen.h"

#include "kernels/common/LMHeadShadowScreenContract.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedDecode.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedFP16.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemv.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedMultiScaleKernels.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedScalarReference.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedTileConfig.h"
#include "kernels/cpu/gemm/CPUProjectionQ8Publication.h"
#include "tensors/FP16Utils.h"
#include "backends/CPUExecutionGeometry.h"
#include "kernels/common/DeviceFP32NumericalContract.h"
#include "utils/PerfStatsCollector.h"
#include "utils/Logger.h"
#include "utils/OpenMPUtils.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <unordered_map>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace llaminar2::cpu::lm_head_shadow
{
namespace
{
    using native_quantised::CPUNativeQuantisedPackedWeights;

    constexpr std::size_t alignUp64(std::size_t v) noexcept { return (v + 63u) & ~std::size_t(63u); }
    constexpr std::size_t alignUp32(std::size_t v) noexcept { return (v + 31u) & ~std::size_t(31u); }

    /** @brief Convert non-negative double radius outward (toward +inf) to IEEE-754 FP16. */
    [[nodiscard]] std::uint16_t doubleToFP16RoundUp(double v) noexcept
    {
        if (!(v > 0.0))
            return 0u;
        if (!std::isfinite(v) || v > 65504.0)
            return 0x7C00u; // +inf guarantees upper-bound soundness if radius exceeds FP16 range
        float f = static_cast<float>(v);
        if (static_cast<double>(f) < v)
            f = std::nextafter(f, std::numeric_limits<float>::infinity());
        std::uint16_t h = fp32_to_fp16(f);
        if (static_cast<double>(fp16_to_fp32(h)) < v && h < 0x7BFFu)
            ++h;
        if (static_cast<double>(fp16_to_fp32(h)) < v)
            return 0x7C00u; // +inf guarantees upper-bound soundness
        return h;
    }

    /** @brief Reconstruct exact 32 FP32 weights for one prepared block across ALL 18 codebooks. */
    void dequantizePreparedBlockToFP32(
        const CPUNativeQuantisedPackedWeights &packed,
        int chunk,
        int kb,
        int n_local,
        float out[32])
    {
        if (packed.usesCompactMultiScale())
        {
            std::uint8_t payload[20]{};
            std::int8_t values[32];
            native_quantised::compactColumnPayload(packed.blockUnit(chunk, kb), packed.codebook_id, n_local, payload);
            native_quantised_superblock::restoreCodedPayload(packed.codebook_id, payload);
            native_quantised::decode_native_block(packed.codebook_id, payload, values);
            const float scale0 = packed.blockScale(chunk, kb, n_local);
            const float scale1 = packed.blockMin(chunk, kb, n_local);
            if (native_quantised::multi_scale::isSingleScaleCompactCodebook(packed.codebook_id))
            {
                const float add = (packed.codebook_id == 16 || packed.codebook_id == 7) ? scale1 : 0.0f;
                for (int i = 0; i < 32; ++i)
                    out[i] = static_cast<float>(values[i]) * scale0 + add;
                return;
            }
            float add0 = 0.0f, add1 = 0.0f, add2 = 0.0f, add3 = 0.0f;
            if (packed.codebook_id == 10)
            {
                const std::uint32_t bits = packed.codedBlockMetadata(chunk, kb, n_local).emin;
                const float min0 = fp16_to_fp32(static_cast<std::uint16_t>(bits));
                const float min1 = fp16_to_fp32(static_cast<std::uint16_t>(bits >> 16));
                add0 = add1 = min0;
                add2 = add3 = min1;
            }
            else if (packed.codebook_id == 17)
            {
                const float d0 = (payload[4] & 8) ? -0.125f : 0.125f;
                const float d1 = (payload[4] & 128) ? -0.125f : 0.125f;
                const float d2 = (payload[5] & 8) ? -0.125f : 0.125f;
                const float d3 = (payload[5] & 128) ? -0.125f : 0.125f;
                add0 = d0 * scale0;
                add1 = d1 * scale0;
                add2 = d2 * scale1;
                add3 = d3 * scale1;
            }
            for (int i = 0; i < 8; ++i)
                out[i] = static_cast<float>(values[i]) * scale0 + add0;
            for (int i = 8; i < 16; ++i)
                out[i] = static_cast<float>(values[i]) * scale0 + add1;
            for (int i = 16; i < 24; ++i)
                out[i] = static_cast<float>(values[i]) * scale1 + add2;
            for (int i = 24; i < 32; ++i)
                out[i] = static_cast<float>(values[i]) * scale1 + add3;
            return;
        }

        if (packed.usesQ6KNativeDualScale())
        {
            const int z = n_local / 16;
            const int lane = n_local % 16;
            const float s_lo = packed.blockScale(chunk, kb, n_local);
            const float s_hi = packed.blockMin(chunk, kb, n_local);
            for (int group = 0; group < 4; ++group)
            {
                const std::uint8_t *const inter = packed.interleavedB(chunk, kb, group, z) + lane * 4;
                std::uint64_t lo0 = 0, lo1 = 0, hi0 = 0, hi1 = 0;
                const std::uint8_t *const lbp = packed.q6KHighBitplanes(chunk, kb, group, z);
                const std::uint8_t *const hbp = packed.q6KHighBitplanes(chunk, kb, group + 4, z);
                std::memcpy(&lo0, lbp, 8);
                std::memcpy(&lo1, lbp + 8, 8);
                std::memcpy(&hi0, hbp, 8);
                std::memcpy(&hi1, hbp + 8, 8);
                for (int idx = 0; idx < 4; ++idx)
                {
                    const int bit = lane * 4 + idx;
                    const int lh = static_cast<int>((lo0 >> bit) & 1u) | (static_cast<int>((lo1 >> bit) & 1u) << 1);
                    const int hh = static_cast<int>((hi0 >> bit) & 1u) | (static_cast<int>((hi1 >> bit) & 1u) << 1);
                    const int wl = static_cast<int>(inter[idx] & 0x0F) | (lh << 4);
                    const int wh = static_cast<int>(inter[idx] >> 4) | (hh << 4);
                    out[group * 4 + idx] = static_cast<float>(wl - 32) * s_lo;
                    out[group * 4 + idx + 16] = static_cast<float>(wh - 32) * s_hi;
                }
            }
            return;
        }

        std::int8_t b_vals[32];
        if (packed.encoding == native_quantised::CPUNativeQuantisedEncoding::Q5NativeSingleScale)
        {
            const auto *unit = packed.interleavedBase() + packed.blockOffset(chunk, kb);
            const int bias = packed.is_asymmetric ? 0 : 16;
            for (int group = 0; group < 4; ++group)
            {
                const auto *low = unit + native_quantised::Q5NativePayload::nibbleOffset(group, n_local);
                const unsigned fifth = unit[native_quantised::Q5NativePayload::fifthOffset(group, n_local)];
                for (int i = 0; i < 4; ++i)
                {
                    b_vals[group * 4 + i] = static_cast<std::int8_t>((low[i] & 15) + 16 * ((fifth >> i) & 1) - bias);
                    b_vals[group * 4 + 16 + i] = static_cast<std::int8_t>((low[i] >> 4) + 16 * ((fifth >> (i + 4)) & 1) - bias);
                }
            }
        }
        else if (packed.usesNibbleLUT())
        {
            std::uint8_t payload[16]{};
            const int z = n_local / 16;
            const int lane = n_local % 16;
            const int groups = packed.data_stride / 256;
            for (int group = 0; group < groups; ++group)
            {
                const auto *src = packed.interleavedB(chunk, kb, group, z);
                std::memcpy(payload + group * 4, src + lane * 4, 4);
            }
            native_quantised::decode_native_block(packed.codebook_id, payload, b_vals);
        }
        else
        {
            const int z = n_local / 16;
            const int lane = n_local % 16;
            for (int group = 0; group < 8; ++group)
            {
                const auto *src = packed.interleavedB(chunk, kb, group, z);
                std::memcpy(b_vals + group * 4, src + lane * 4, 4);
            }
        }
        const float b_scale = packed.blockScale(chunk, kb, n_local);
        const float b_min = packed.is_asymmetric ? packed.blockMin(chunk, kb, n_local) : 0.0f;
        for (int i = 0; i < 32; ++i)
            out[i] = static_cast<float>(b_vals[i]) * b_scale + b_min;
    }

    /** @brief Build a 16-row transposed contiguous linear-stream Q4_0 shadow slab + Track 70 radii in parallel. */
    std::shared_ptr<CPULMHeadShadowSlab> buildShadowSlab(const CPUNativeQuantisedPackedWeights &packed)
    {
        auto slab = std::make_shared<CPULMHeadShadowSlab>();
        if (packed.N <= 0 || packed.K <= 0 || (packed.K & 31) != 0 || !packed.hasInterleavedData())
            return nullptr;

        slab->N = packed.N;
        slab->K = packed.K;
        slab->blocks_per_row = packed.blocks_per_row;
        slab->tiles16 = (packed.N + 15) / 16;
        slab->tile_stride_bytes =
            static_cast<std::size_t>(packed.blocks_per_row) * CPULMHeadShadowSlab::kTile16BlockBytes;

        slab->q4_tiles.resize(static_cast<std::size_t>(slab->tiles16) * slab->tile_stride_bytes, 0u);
        slab->radii.resize(static_cast<std::size_t>(slab->N), 0u);

        const int N = slab->N;
        const int bpr = slab->blocks_per_row;
        const int tiles16 = slab->tiles16;
        const std::size_t tile_stride = slab->tile_stride_bytes;
        std::uint8_t *tiles_base = slab->q4_tiles.data();
        std::uint16_t *rad_base = slab->radii.data();

        auto build_tiles = [&]() {
#pragma omp for schedule(static)
            for (int t = 0; t < tiles16; ++t)
            {
                std::uint8_t *tile_dst = tiles_base + static_cast<std::size_t>(t) * tile_stride;
                const int r0 = t * 16;
                const int r_end = std::min(16, N - r0);
                for (int r_in = 0; r_in < r_end; ++r_in)
                {
                    const int col = r0 + r_in;
                    const int chunk = col >> 6;
                    const int n_local = col & 63;

                    double err_sq = 0.0;
                    double w_sq = 0.0;
                    double q_sq = 0.0;
                    float w[32];

                    for (int kb = 0; kb < bpr; ++kb)
                    {
                        dequantizePreparedBlockToFP32(packed, chunk, kb, n_local, w);

                        float amax = 0.0f;
                        for (int j = 0; j < 32; ++j)
                        {
                            const float a = std::fabs(w[j]);
                            if (a > amax)
                                amax = a;
                        }
                        const float d_init = amax > 0.0f ? (amax / 7.0f) : 0.0f;
                        const std::uint16_t d_h = fp32_to_fp16(d_init);
                        const float d = fp16_to_fp32(d_h);
                        const float inv_d = d > 0.0f ? (1.0f / d) : 0.0f;

                        std::uint8_t *blk_dst =
                            tile_dst + static_cast<std::size_t>(kb) * CPULMHeadShadowSlab::kTile16BlockBytes;
                        std::uint8_t blk_qs[16];
                        for (int j = 0; j < 16; ++j)
                        {
                            const int q0 = std::clamp(static_cast<int>(std::lround(w[j] * inv_d)), -8, 7);
                            const int q1 = std::clamp(static_cast<int>(std::lround(w[j + 16] * inv_d)), -8, 7);
                            const std::uint8_t u0 = static_cast<std::uint8_t>(q0 + 8);
                            const std::uint8_t u1 = static_cast<std::uint8_t>(q1 + 8);
                            blk_qs[j] = static_cast<std::uint8_t>((u0 & 0x0Fu) | ((u1 & 0x0Fu) << 4));

                            const double w0 = static_cast<double>(w[j]);
                            const double w1 = static_cast<double>(w[j + 16]);
                            const double dq0 = static_cast<double>(q0) * static_cast<double>(d);
                            const double dq1 = static_cast<double>(q1) * static_cast<double>(d);
                            const double e0 = w0 - dq0;
                            const double e1 = w1 - dq1;
                            err_sq += e0 * e0 + e1 * e1;
                            w_sq += w0 * w0 + w1 * w1;
                            q_sq += dq0 * dq0 + dq1 * dq1;
                        }
                        for (int j4 = 0; j4 < 4; ++j4)
                        {
                            std::memcpy(blk_dst + static_cast<std::size_t>(j4) * 64u + static_cast<std::size_t>(r_in) * 4u,
                                        blk_qs + j4 * 4, 4u);
                        }
                        auto *ds_dst = reinterpret_cast<std::uint16_t *>(blk_dst + 256u);
                        ds_dst[r_in] = d_h;
                    }
                    const double r_f64 =
                        std::sqrt(err_sq) +
                        static_cast<double>(bpr + 4) * 2.0e-7 * (std::sqrt(w_sq) + std::sqrt(q_sq));
                    rad_base[col] = doubleToFP16RoundUp(r_f64);
                }
            }
        };

        OMP_WORKSHARE_REGION(build_tiles);
        return slab;
    }

    struct SlabCacheKey
    {
        const std::uint8_t *interleaved_ptr = nullptr;
        std::size_t prepared_bytes = 0;
        int N = 0;
        int K = 0;
        std::uint8_t codebook_id = 0;

        bool operator==(const SlabCacheKey &) const = default;
    };

    struct SlabCacheKeyHash
    {
        std::size_t operator()(const SlabCacheKey &k) const noexcept
        {
            std::size_t h = reinterpret_cast<std::uintptr_t>(k.interleaved_ptr);
            auto mix = [&](std::size_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
            mix(k.prepared_bytes);
            mix(static_cast<std::size_t>(k.N));
            mix(static_cast<std::size_t>(k.K));
            mix(static_cast<std::size_t>(k.codebook_id));
            return h;
        }
    };

    /** @brief Quantize & repack one FP32 hidden vector into L1d-hot Q4_0 shadow activation view. */
    void packActivationForShadow(
        const float *hidden,
        int K,
        CPUProjectionNumericalPolicy policy,
        Q8_1Block *q8_out,
        std::int8_t *a_lo,
        std::int8_t *a_hi,
        float *da_out,
        float *neg8_da_sumqs_out,
        int bpr,
        int bpr_pad4,
        float *anorm_out) noexcept
    {
        if ((K & 63) == 0)
        {
            const int pairs = bpr / 2;
            for (int p = 0; p < pairs; ++p)
            {
                const int kb = p * 2;
                native_quantised::quantizeTwoActivationBlocks(
                    hidden + static_cast<std::size_t>(kb) * 32u, q8_out[kb], q8_out[kb + 1], policy);
            }
        }
        else
        {
            for (int kb = 0; kb < bpr; ++kb)
            {
                const int off = kb * 32;
                native_quantised::quantizeActivationBlock(
                    hidden + off, q8_out[kb], std::min(32, K - off), policy);
            }
        }

        double anorm_sq = 0.0;
        for (int kb = 0; kb < bpr; ++kb)
        {
            const Q8_1Block &blk = q8_out[kb];
            const float d = fp16_to_fp32(blk.d);
            da_out[kb] = d;
            neg8_da_sumqs_out[kb] = -8.0f * d * static_cast<float>(blk.sum_qs);
            std::memcpy(a_lo + static_cast<std::size_t>(kb) * 16u, blk.qs, 16u);
            std::memcpy(a_hi + static_cast<std::size_t>(kb) * 16u, blk.qs + 16, 16u);
            if (anorm_out)
            {
                std::int64_t qsq = 0;
                for (int j = 0; j < 32; ++j)
                {
                    const std::int32_t q = blk.qs[j];
                    qsq += static_cast<std::int64_t>(q) * static_cast<std::int64_t>(q);
                }
                const double dd = static_cast<double>(d);
                anorm_sq += static_cast<double>(qsq) * (dd * dd);
            }
        }
        for (int kb = bpr; kb < bpr_pad4; ++kb)
        {
            da_out[kb] = 0.0f;
            neg8_da_sumqs_out[kb] = 0.0f;
            std::memset(a_lo + static_cast<std::size_t>(kb) * 16u, 0, 16u);
            std::memset(a_hi + static_cast<std::size_t>(kb) * 16u, 0, 16u);
        }
        if (anorm_out)
        {
            const double norm_f64 = std::sqrt(anorm_sq);
            float f = static_cast<float>(norm_f64);
            if (static_cast<double>(f) < norm_f64)
                f = std::nextafter(f, std::numeric_limits<float>::infinity());
            *anorm_out = f;
        }
    }

    // =========================================================================
    // ISA-Specialized 16/32-Row Linear-Stream & Single-Row Q4_0 Shadow Kernels
    // =========================================================================

    /** @brief Single-row portable scalar/NEON dot directly from `q4_tiles` (sparse extra cols + fallback). */
    [[nodiscard]] inline float dotQ4ShadowSingleRow(
        const CPULMHeadShadowSlab &slab,
        const std::int8_t *a_lo,
        const std::int8_t *a_hi,
        const float *da,
        const float *neg8_da_sumqs,
        int col,
        ISALevel isa) noexcept
    {
        const int t = col >> 4;
        const int lane = col & 15;
        const int bpr = slab.blocks_per_row;
        const std::uint8_t *tile = slab.q4_tiles.data() + static_cast<std::size_t>(t) * slab.tile_stride_bytes;
        const std::size_t lane_off = static_cast<std::size_t>(lane) * 4u;
        float acc = 0.0f;

#if defined(__aarch64__) && defined(__ARM_NEON)
        if (isa >= ISALevel::NEON)
        {
            const uint8x16_t mask0f = vdupq_n_u8(0x0F);
            const int8x16_t eight = vdupq_n_s8(8);
            for (int kb = 0; kb < bpr; ++kb)
            {
                const std::uint8_t *blk = tile + static_cast<std::size_t>(kb) * CPULMHeadShadowSlab::kTile16BlockBytes;
                alignas(16) std::uint8_t q16[16];
                for (int j4 = 0; j4 < 4; ++j4)
                    std::memcpy(q16 + j4 * 4, blk + static_cast<std::size_t>(j4) * 64u + lane_off, 4u);
                const uint8x16_t raw = vld1q_u8(q16);
                const int8x16_t qlo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask0f)), eight);
                const int8x16_t qhi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), eight);
                const int8x16_t alo = vld1q_s8(a_lo + static_cast<std::size_t>(kb) * 16u);
                const int8x16_t ahi = vld1q_s8(a_hi + static_cast<std::size_t>(kb) * 16u);
#if defined(__ARM_FEATURE_DOTPROD)
                int32x4_t d = vdotq_s32(vdupq_n_s32(0), qlo, alo);
                d = vdotq_s32(d, qhi, ahi);
                const std::int32_t dot = vaddvq_s32(d);
#else
                int16x8_t p0 = vmull_s8(vget_low_s8(qlo), vget_low_s8(alo));
                p0 = vmlal_s8(p0, vget_high_s8(qlo), vget_high_s8(alo));
                int16x8_t p1 = vmull_s8(vget_low_s8(qhi), vget_low_s8(ahi));
                p1 = vmlal_s8(p1, vget_high_s8(qhi), vget_high_s8(ahi));
                const std::int32_t dot = vaddvq_s32(vaddl_s16(vget_low_s16(p0), vget_high_s16(p0))) +
                                         vaddvq_s32(vaddl_s16(vget_low_s16(p1), vget_high_s16(p1)));
#endif
                const auto *ds = reinterpret_cast<const std::uint16_t *>(blk + 256u);
                const float dw = fp16_to_fp32(ds[lane]);
                acc += static_cast<float>(dot) * (dw * da[kb]);
            }
            (void)neg8_da_sumqs;
            return acc;
        }
#else
        (void)isa;
#endif
        for (int kb = 0; kb < bpr; ++kb)
        {
            const std::uint8_t *blk = tile + static_cast<std::size_t>(kb) * CPULMHeadShadowSlab::kTile16BlockBytes;
            const std::int8_t *alo = a_lo + static_cast<std::size_t>(kb) * 16u;
            const std::int8_t *ahi = a_hi + static_cast<std::size_t>(kb) * 16u;
            std::int32_t dot = 0;
            for (int j4 = 0; j4 < 4; ++j4)
            {
                const std::uint8_t *q4 = blk + static_cast<std::size_t>(j4) * 64u + lane_off;
                const int j0 = j4 * 4;
                for (int b = 0; b < 4; ++b)
                {
                    const std::uint8_t qb = q4[b];
                    dot += static_cast<int>(qb & 0x0Fu) * static_cast<int>(alo[j0 + b]) +
                           static_cast<int>(qb >> 4) * static_cast<int>(ahi[j0 + b]);
                }
            }
            const auto *ds = reinterpret_cast<const std::uint16_t *>(blk + 256u);
            const float dw = fp16_to_fp32(ds[lane]);
            acc = std::fma(dw, std::fma(static_cast<float>(dot), da[kb], neg8_da_sumqs[kb]), acc);
        }
        return acc;
    }

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    /** @brief Single-stream AVX-512 VNNI 16-row tile kernel (zero horizontal reductions). */
    inline void dotQ4ShadowTile16AVX512(
        const std::uint8_t *tile,
        const std::int32_t *a_lo32,
        const std::int32_t *a_hi32,
        const float *da,
        const float *neg8_da_sumqs,
        int bpr,
        float out[16]) noexcept
    {
        const __m512i mask0f = _mm512_set1_epi8(0x0F);
        __m512 acc = _mm512_setzero_ps();
        for (int kb = 0; kb < bpr; ++kb)
        {
            const std::uint8_t *p = tile + static_cast<std::size_t>(kb) * CPULMHeadShadowSlab::kTile16BlockBytes;
            __m512i dot = _mm512_setzero_si512();
            const int base4 = kb * 4;
            for (int j4 = 0; j4 < 4; ++j4)
            {
                const __m512i raw = _mm512_loadu_si512(p + static_cast<std::size_t>(j4) * 64u);
                const __m512i lo = _mm512_and_si512(raw, mask0f);
                const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask0f);
                dot = _mm512_dpbusd_epi32(dot, lo, _mm512_set1_epi32(a_lo32[base4 + j4]));
                dot = _mm512_dpbusd_epi32(dot, hi, _mm512_set1_epi32(a_hi32[base4 + j4]));
            }
            const __m512 dw = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + 256u)));
            const __m512 inner = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(dot), _mm512_set1_ps(da[kb]), _mm512_set1_ps(neg8_da_sumqs[kb]));
            acc = _mm512_fmadd_ps(dw, inner, acc);
        }
        _mm512_storeu_ps(out, acc);
    }

    /** @brief Dual-tile (32-row) AVX-512 VNNI kernel with 2x activation broadcast reuse & linear prefetch. */
    inline void dotQ4ShadowTile32AVX512(
        const std::uint8_t *tile0,
        const std::uint8_t *tile1,
        const std::int32_t *a_lo32,
        const std::int32_t *a_hi32,
        const float *da,
        const float *neg8_da_sumqs,
        int bpr,
        float out[32]) noexcept
    {
        const __m512i mask0f = _mm512_set1_epi8(0x0F);
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        for (int kb = 0; kb < bpr; ++kb)
        {
            const std::size_t off = static_cast<std::size_t>(kb) * CPULMHeadShadowSlab::kTile16BlockBytes;
            const std::uint8_t *p0 = tile0 + off;
            const std::uint8_t *p1 = tile1 + off;
            if (kb + 2 < bpr)
            {
                const std::size_t pf_off = static_cast<std::size_t>(kb + 2) * CPULMHeadShadowSlab::kTile16BlockBytes;
                _mm_prefetch(reinterpret_cast<const char *>(tile0 + pf_off), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(tile0 + pf_off + 128u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(tile1 + pf_off), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(tile1 + pf_off + 128u), _MM_HINT_T0);
            }
            __m512i dot0 = _mm512_setzero_si512();
            __m512i dot1 = _mm512_setzero_si512();
            const int base4 = kb * 4;
            for (int j4 = 0; j4 < 4; ++j4)
            {
                const __m512i alo = _mm512_set1_epi32(a_lo32[base4 + j4]);
                const __m512i ahi = _mm512_set1_epi32(a_hi32[base4 + j4]);
                const __m512i raw0 = _mm512_loadu_si512(p0 + static_cast<std::size_t>(j4) * 64u);
                const __m512i raw1 = _mm512_loadu_si512(p1 + static_cast<std::size_t>(j4) * 64u);
                dot0 = _mm512_dpbusd_epi32(dot0, _mm512_and_si512(raw0, mask0f), alo);
                dot0 = _mm512_dpbusd_epi32(dot0, _mm512_and_si512(_mm512_srli_epi16(raw0, 4), mask0f), ahi);
                dot1 = _mm512_dpbusd_epi32(dot1, _mm512_and_si512(raw1, mask0f), alo);
                dot1 = _mm512_dpbusd_epi32(dot1, _mm512_and_si512(_mm512_srli_epi16(raw1, 4), mask0f), ahi);
            }
            const __m512 da_v = _mm512_set1_ps(da[kb]);
            const __m512 n8_v = _mm512_set1_ps(neg8_da_sumqs[kb]);
            const __m512 dw0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0 + 256u)));
            const __m512 dw1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p1 + 256u)));
            acc0 = _mm512_fmadd_ps(dw0, _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot0), da_v, n8_v), acc0);
            acc1 = _mm512_fmadd_ps(dw1, _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot1), da_v, n8_v), acc1);
        }
        _mm512_storeu_ps(out, acc0);
        _mm512_storeu_ps(out + 16, acc1);
    }

    /**
     * @brief Multi-row (`1 <= R <= 8`) AVX-512 VNNI 16-col tile kernel reading `q4_tiles` ONCE
     *        across all `R` verifier rows with zero-GPR-spill EVEX `{1to16}` broadcasts.
     *
     * Produces bit-for-bit identical dot products to `dotQ4ShadowTile16AVX512` for every row.
     */
    template <int R>
    inline void dotQ4ShadowTile16MultiRowAVX512(
        const std::uint8_t *tile,
        const std::int32_t *lo_pack,   // [bpr * 4 * 8]
        const std::int32_t *hi_pack,   // [bpr * 4 * 8]
        const float *da_pack,          // [bpr * 8]
        const float *neg8_pack,        // [bpr * 8]
        int bpr,
        float out[8][16]) noexcept
    {
        static_assert(R >= 1 && R <= 8);
        const __m512i mask0f = _mm512_set1_epi8(0x0F);
        __m512 acc[R];
        for (int r = 0; r < R; ++r)
            acc[r] = _mm512_setzero_ps();

        for (int kb = 0; kb < bpr; ++kb)
        {
            const std::uint8_t *p =
                tile + static_cast<std::size_t>(kb) * CPULMHeadShadowSlab::kTile16BlockBytes;
            if (kb + 2 < bpr)
            {
                const std::uint8_t *pf =
                    tile + static_cast<std::size_t>(kb + 2) * CPULMHeadShadowSlab::kTile16BlockBytes;
                _mm_prefetch(reinterpret_cast<const char *>(pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(pf + 128u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(pf + 256u), _MM_HINT_T0);
            }
            __m512i dot[R];
            for (int r = 0; r < R; ++r)
                dot[r] = _mm512_setzero_si512();
            const std::int32_t *lo_kb = lo_pack + static_cast<std::size_t>(kb) * 32u;
            const std::int32_t *hi_kb = hi_pack + static_cast<std::size_t>(kb) * 32u;
            for (int j4 = 0; j4 < 4; ++j4)
            {
                const __m512i raw = _mm512_loadu_si512(p + static_cast<std::size_t>(j4) * 64u);
                const __m512i lo = _mm512_and_si512(raw, mask0f);
                const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask0f);
                const std::int32_t *lo_j = lo_kb + static_cast<std::size_t>(j4) * 8u;
                const std::int32_t *hi_j = hi_kb + static_cast<std::size_t>(j4) * 8u;
                for (int r = 0; r < R; ++r)
                {
                    dot[r] = _mm512_dpbusd_epi32(dot[r], lo, _mm512_set1_epi32(lo_j[r]));
                    dot[r] = _mm512_dpbusd_epi32(dot[r], hi, _mm512_set1_epi32(hi_j[r]));
                }
            }
            const __m512 dw = _mm512_cvtph_ps(
                _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + 256u)));
            const float *da_kb = da_pack + static_cast<std::size_t>(kb) * 8u;
            const float *n8_kb = neg8_pack + static_cast<std::size_t>(kb) * 8u;
            for (int r = 0; r < R; ++r)
            {
                const __m512 inner = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(dot[r]), _mm512_set1_ps(da_kb[r]), _mm512_set1_ps(n8_kb[r]));
                acc[r] = _mm512_fmadd_ps(dw, inner, acc[r]);
            }
        }
        for (int r = 0; r < R; ++r)
            _mm512_storeu_ps(out[r], acc[r]);
    }
#endif

#if defined(__AVX2__)
    /** @brief Single-stream AVX2 16-row tile kernel (2x8 rows, zero horizontal reductions). */
    inline void dotQ4ShadowTile16AVX2(
        const std::uint8_t *tile,
        const std::int32_t *a_lo32,
        const std::int32_t *a_hi32,
        const float *da,
        const float *neg8_da_sumqs,
        int bpr,
        float out[16]) noexcept
    {
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);
        __m256 acc_lo = _mm256_setzero_ps();
        __m256 acc_hi = _mm256_setzero_ps();
        for (int kb = 0; kb < bpr; ++kb)
        {
            const std::uint8_t *p = tile + static_cast<std::size_t>(kb) * CPULMHeadShadowSlab::kTile16BlockBytes;
            __m256i dot_lo = _mm256_setzero_si256();
            __m256i dot_hi = _mm256_setzero_si256();
            const int base4 = kb * 4;
            for (int j4 = 0; j4 < 4; ++j4)
            {
                const __m256i alo = _mm256_set1_epi32(a_lo32[base4 + j4]);
                const __m256i ahi = _mm256_set1_epi32(a_hi32[base4 + j4]);
                const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + static_cast<std::size_t>(j4) * 64u));
                const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + static_cast<std::size_t>(j4) * 64u + 32u));
                // Max per-pair sum = 2*15*128 + 2*15*128 = 7680 << 32767 (zero int16 saturation!).
                const __m256i s0 = _mm256_add_epi16(
                    _mm256_maddubs_epi16(_mm256_and_si256(r0, mask0f), alo),
                    _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(r0, 4), mask0f), ahi));
                const __m256i s1 = _mm256_add_epi16(
                    _mm256_maddubs_epi16(_mm256_and_si256(r1, mask0f), alo),
                    _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(r1, 4), mask0f), ahi));
                dot_lo = _mm256_add_epi32(dot_lo, _mm256_madd_epi16(s0, ones16));
                dot_hi = _mm256_add_epi32(dot_hi, _mm256_madd_epi16(s1, ones16));
            }
            const __m256 da_v = _mm256_set1_ps(da[kb]);
            const __m256 n8_v = _mm256_set1_ps(neg8_da_sumqs[kb]);
#if defined(__F16C__)
            const __m256 dw_lo = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 256u)));
            const __m256 dw_hi = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 272u)));
#else
            const auto *ds = reinterpret_cast<const std::uint16_t *>(p + 256u);
            const __m256 dw_lo = _mm256_setr_ps(
                fp16_to_fp32(ds[0]), fp16_to_fp32(ds[1]), fp16_to_fp32(ds[2]), fp16_to_fp32(ds[3]),
                fp16_to_fp32(ds[4]), fp16_to_fp32(ds[5]), fp16_to_fp32(ds[6]), fp16_to_fp32(ds[7]));
            const __m256 dw_hi = _mm256_setr_ps(
                fp16_to_fp32(ds[8]), fp16_to_fp32(ds[9]), fp16_to_fp32(ds[10]), fp16_to_fp32(ds[11]),
                fp16_to_fp32(ds[12]), fp16_to_fp32(ds[13]), fp16_to_fp32(ds[14]), fp16_to_fp32(ds[15]));
#endif
            acc_lo = _mm256_fmadd_ps(dw_lo, _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot_lo), da_v, n8_v), acc_lo);
            acc_hi = _mm256_fmadd_ps(dw_hi, _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot_hi), da_v, n8_v), acc_hi);
        }
        _mm256_storeu_ps(out, acc_lo);
        _mm256_storeu_ps(out + 8, acc_hi);
    }

    /** @brief Spill-free 2-row AVX2 16-col tile kernel reading packed 8-row strip activations. */
    inline void dotQ4ShadowTile16PairAVX2(
        const std::uint8_t *tile,
        const std::int32_t *lo_pack,
        const std::int32_t *hi_pack,
        const float *da_pack,
        const float *neg8_pack,
        int bpr,
        int r0_in_strip,
        float out0[16],
        float out1[16]) noexcept
    {
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);
        __m256 acc0_lo = _mm256_setzero_ps(), acc0_hi = _mm256_setzero_ps();
        __m256 acc1_lo = _mm256_setzero_ps(), acc1_hi = _mm256_setzero_ps();
        for (int kb = 0; kb < bpr; ++kb)
        {
            const std::uint8_t *p =
                tile + static_cast<std::size_t>(kb) * CPULMHeadShadowSlab::kTile16BlockBytes;
            __m256i d0_lo = _mm256_setzero_si256(), d0_hi = _mm256_setzero_si256();
            __m256i d1_lo = _mm256_setzero_si256(), d1_hi = _mm256_setzero_si256();
            const std::int32_t *lo_kb = lo_pack + static_cast<std::size_t>(kb) * 32u + r0_in_strip;
            const std::int32_t *hi_kb = hi_pack + static_cast<std::size_t>(kb) * 32u + r0_in_strip;
            for (int j4 = 0; j4 < 4; ++j4)
            {
                const __m256i r0 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i *>(p + static_cast<std::size_t>(j4) * 64u));
                const __m256i r1 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i *>(p + static_cast<std::size_t>(j4) * 64u + 32u));
                const __m256i r0_lo = _mm256_and_si256(r0, mask0f);
                const __m256i r0_hi = _mm256_and_si256(_mm256_srli_epi16(r0, 4), mask0f);
                const __m256i r1_lo = _mm256_and_si256(r1, mask0f);
                const __m256i r1_hi = _mm256_and_si256(_mm256_srli_epi16(r1, 4), mask0f);

                const __m256i a0_lo = _mm256_set1_epi32(lo_kb[j4 * 8]);
                const __m256i a0_hi = _mm256_set1_epi32(hi_kb[j4 * 8]);
                d0_lo = _mm256_add_epi32(d0_lo, _mm256_madd_epi16(
                    _mm256_add_epi16(_mm256_maddubs_epi16(r0_lo, a0_lo), _mm256_maddubs_epi16(r0_hi, a0_hi)), ones16));
                d0_hi = _mm256_add_epi32(d0_hi, _mm256_madd_epi16(
                    _mm256_add_epi16(_mm256_maddubs_epi16(r1_lo, a0_lo), _mm256_maddubs_epi16(r1_hi, a0_hi)), ones16));

                const __m256i a1_lo = _mm256_set1_epi32(lo_kb[j4 * 8 + 1]);
                const __m256i a1_hi = _mm256_set1_epi32(hi_kb[j4 * 8 + 1]);
                d1_lo = _mm256_add_epi32(d1_lo, _mm256_madd_epi16(
                    _mm256_add_epi16(_mm256_maddubs_epi16(r0_lo, a1_lo), _mm256_maddubs_epi16(r0_hi, a1_hi)), ones16));
                d1_hi = _mm256_add_epi32(d1_hi, _mm256_madd_epi16(
                    _mm256_add_epi16(_mm256_maddubs_epi16(r1_lo, a1_lo), _mm256_maddubs_epi16(r1_hi, a1_hi)), ones16));
            }
#if defined(__F16C__)
            const __m256 dw_lo = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 256u)));
            const __m256 dw_hi = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 272u)));
#else
            const auto *ds = reinterpret_cast<const std::uint16_t *>(p + 256u);
            const __m256 dw_lo = _mm256_setr_ps(
                fp16_to_fp32(ds[0]), fp16_to_fp32(ds[1]), fp16_to_fp32(ds[2]), fp16_to_fp32(ds[3]),
                fp16_to_fp32(ds[4]), fp16_to_fp32(ds[5]), fp16_to_fp32(ds[6]), fp16_to_fp32(ds[7]));
            const __m256 dw_hi = _mm256_setr_ps(
                fp16_to_fp32(ds[8]), fp16_to_fp32(ds[9]), fp16_to_fp32(ds[10]), fp16_to_fp32(ds[11]),
                fp16_to_fp32(ds[12]), fp16_to_fp32(ds[13]), fp16_to_fp32(ds[14]), fp16_to_fp32(ds[15]));
#endif
            const float *da_kb = da_pack + static_cast<std::size_t>(kb) * 8u + r0_in_strip;
            const float *n8_kb = neg8_pack + static_cast<std::size_t>(kb) * 8u + r0_in_strip;
            const __m256 da0 = _mm256_set1_ps(da_kb[0]), n80 = _mm256_set1_ps(n8_kb[0]);
            const __m256 da1 = _mm256_set1_ps(da_kb[1]), n81 = _mm256_set1_ps(n8_kb[1]);
            acc0_lo = _mm256_fmadd_ps(dw_lo, _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0_lo), da0, n80), acc0_lo);
            acc0_hi = _mm256_fmadd_ps(dw_hi, _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0_hi), da0, n80), acc0_hi);
            acc1_lo = _mm256_fmadd_ps(dw_lo, _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1_lo), da1, n81), acc1_lo);
            acc1_hi = _mm256_fmadd_ps(dw_hi, _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1_hi), da1, n81), acc1_hi);
        }
        _mm256_storeu_ps(out0, acc0_lo);
        _mm256_storeu_ps(out0 + 8, acc0_hi);
        _mm256_storeu_ps(out1, acc1_lo);
        _mm256_storeu_ps(out1 + 8, acc1_hi);
    }
#endif

    /** @brief Evaluate one 16-row tile using the active ISA (AVX-512 / AVX2 / NEON / Scalar). */
    inline void dispatchDotQ4ShadowTile16(
        const CPULMHeadShadowSlab &slab,
        const std::int8_t *a_lo,
        const std::int8_t *a_hi,
        const float *da,
        const float *neg8_da_sumqs,
        int tile_idx,
        ISALevel isa,
        float out[16]) noexcept
    {
        const std::uint8_t *tile =
            slab.q4_tiles.data() + static_cast<std::size_t>(tile_idx) * slab.tile_stride_bytes;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (isa >= ISALevel::AVX512)
        {
            dotQ4ShadowTile16AVX512(
                tile, reinterpret_cast<const std::int32_t *>(a_lo),
                reinterpret_cast<const std::int32_t *>(a_hi), da, neg8_da_sumqs,
                slab.blocks_per_row, out);
            return;
        }
#endif
#if defined(__AVX2__)
        if (isa >= ISALevel::AVX2)
        {
            dotQ4ShadowTile16AVX2(
                tile, reinterpret_cast<const std::int32_t *>(a_lo),
                reinterpret_cast<const std::int32_t *>(a_hi), da, neg8_da_sumqs,
                slab.blocks_per_row, out);
            return;
        }
#endif
        const int r0 = tile_idx * 16;
        const int r_end = std::min(16, slab.N - r0);
        for (int r = 0; r < r_end; ++r)
            out[r] = dotQ4ShadowSingleRow(slab, a_lo, a_hi, da, neg8_da_sumqs, r0 + r, isa);
        for (int r = r_end; r < 16; ++r)
            out[r] = 0.0f;
    }

    /** @brief Evaluate one 16-col tile across a strip of `strip_rows` (`1..8`) verifier rows. */
    inline void dispatchDotQ4ShadowTile16Strip(
        const CPULMHeadShadowSlab &slab,
        int tile_idx,
        int r_base,
        int strip_rows,
        const std::int32_t *lo_pack,
        const std::int32_t *hi_pack,
        const float *da_pack,
        const float *neg8_pack,
        const std::int8_t *a_lo_all,
        const std::int8_t *a_hi_all,
        const float *da_all,
        const float *neg8_all,
        int bpr_pad4,
        ISALevel isa,
        float out[8][16]) noexcept
    {
        const std::uint8_t *tile =
            slab.q4_tiles.data() + static_cast<std::size_t>(tile_idx) * slab.tile_stride_bytes;
        const int bpr = slab.blocks_per_row;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (isa >= ISALevel::AVX512)
        {
            switch (strip_rows)
            {
            case 8: dotQ4ShadowTile16MultiRowAVX512<8>(tile, lo_pack, hi_pack, da_pack, neg8_pack, bpr, out); return;
            case 7: dotQ4ShadowTile16MultiRowAVX512<7>(tile, lo_pack, hi_pack, da_pack, neg8_pack, bpr, out); return;
            case 6: dotQ4ShadowTile16MultiRowAVX512<6>(tile, lo_pack, hi_pack, da_pack, neg8_pack, bpr, out); return;
            case 5: dotQ4ShadowTile16MultiRowAVX512<5>(tile, lo_pack, hi_pack, da_pack, neg8_pack, bpr, out); return;
            case 4: dotQ4ShadowTile16MultiRowAVX512<4>(tile, lo_pack, hi_pack, da_pack, neg8_pack, bpr, out); return;
            case 3: dotQ4ShadowTile16MultiRowAVX512<3>(tile, lo_pack, hi_pack, da_pack, neg8_pack, bpr, out); return;
            case 2: dotQ4ShadowTile16MultiRowAVX512<2>(tile, lo_pack, hi_pack, da_pack, neg8_pack, bpr, out); return;
            default: dotQ4ShadowTile16MultiRowAVX512<1>(tile, lo_pack, hi_pack, da_pack, neg8_pack, bpr, out); return;
            }
        }
#endif
#if defined(__AVX2__)
        if (isa >= ISALevel::AVX2)
        {
            int sr = 0;
            for (; sr + 2 <= strip_rows; sr += 2)
            {
                dotQ4ShadowTile16PairAVX2(
                    tile, lo_pack, hi_pack, da_pack, neg8_pack, bpr, sr, out[sr], out[sr + 1]);
            }
            if (sr < strip_rows)
            {
                const int r = r_base + sr;
                const std::size_t q_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(bpr_pad4);
                dotQ4ShadowTile16AVX2(
                    tile,
                    reinterpret_cast<const std::int32_t *>(a_lo_all + q_off * 16u),
                    reinterpret_cast<const std::int32_t *>(a_hi_all + q_off * 16u),
                    da_all + q_off, neg8_all + q_off, bpr, out[sr]);
            }
            return;
        }
#endif
        (void)lo_pack;
        (void)hi_pack;
        (void)da_pack;
        (void)neg8_pack;
        const int col0 = tile_idx * 16;
        const int c_end = std::min(16, slab.N - col0);
        for (int sr = 0; sr < strip_rows; ++sr)
        {
            const int r = r_base + sr;
            const std::size_t q_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(bpr_pad4);
            const std::int8_t *alo = a_lo_all + q_off * 16u;
            const std::int8_t *ahi = a_hi_all + q_off * 16u;
            const float *da = da_all + q_off;
            const float *n8 = neg8_all + q_off;
            for (int c = 0; c < c_end; ++c)
                out[sr][c] = dotQ4ShadowSingleRow(slab, alo, ahi, da, n8, col0 + c, isa);
            for (int c = c_end; c < 16; ++c)
                out[sr][c] = 0.0f;
        }
    }

    /** @brief Evaluate one full 64-col chunk (or 16-col Q8_0 subchunk) into `out64` matching production 0-ULP order. */
    void evaluateExactNativeChunk(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *a_q8,
        int chunk,
        int subchunk_z,
        int k_tiles,
        ISALevel isa,
        float out64[64])
    {
        const int k_blocks = packed.blocks_per_row;
        const int eff_kt = std::max(1, k_tiles);
        const int bpt = (k_blocks + eff_kt - 1) / eff_kt;
        const bool q8_direct =
            packed.codebook_id == native_quantised_formats::Q8_0.codebook_id &&
            !packed.is_superblock && !packed.is_asymmetric &&
            packed.usesSignedInt8SingleScale();
        const bool is_nibble = packed.usesNibbleLUT();

        auto eval_interval = [&](int kb0, int kb1, float tmp64[64]) {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            if (isa >= ISALevel::AVX512)
            {
                if (q8_direct && subchunk_z >= 0)
                {
                    native_quantised::gemv_native_quantised_avx512_subchunk_q8(
                        packed, a_q8, tmp64, chunk, subchunk_z, kb0, kb1);
                    return;
                }
                if (is_nibble)
                {
                    const __m512i lut = native_quantised::build_decode_lut(packed.codebook_id);
                    native_quantised::gemv_native_quantised_avx512_chunk_native(
                        packed, a_q8, tmp64, chunk, kb0, kb1, lut);
                }
                else
                {
                    native_quantised::gemv_native_quantised_avx512_chunk_non_nibble(
                        packed, a_q8, tmp64, chunk, kb0, kb1);
                }
                return;
            }
#endif
#if defined(__AVX2__)
            if (isa >= ISALevel::AVX2)
            {
                if (q8_direct && subchunk_z >= 0)
                {
                    native_quantised::gemv_avx2_subchunk_q8(
                        packed, a_q8, tmp64, chunk, subchunk_z, kb0, kb1);
                    return;
                }
                if (is_nibble)
                {
                    const __m256i lut = native_quantised::build_decode_lut_avx2_for_codebook(packed.codebook_id);
                    native_quantised::gemv_avx2_chunk_native(
                        packed, a_q8, tmp64, chunk, kb0, kb1, lut);
                }
                else
                {
                    native_quantised::gemv_avx2_chunk_non_nibble(
                        packed, a_q8, tmp64, chunk, kb0, kb1);
                }
                return;
            }
#endif
            (void)subchunk_z;
            (void)q8_direct;
            (void)is_nibble;
            const int valid_cols = std::min(64, packed.N - chunk * 64);
            native_quantised::gemv_native_quantised_scalar_chunk(
                packed, a_q8, tmp64, chunk, kb0, kb1, valid_cols);
        };

        if (eff_kt <= 1)
        {
            eval_interval(0, k_blocks, out64);
            return;
        }
        const int c_begin = (q8_direct && subchunk_z >= 0) ? (subchunk_z * 16) : 0;
        const int c_end = (q8_direct && subchunk_z >= 0) ? (c_begin + 16) : 64;
        alignas(64) float tmp64[64];
        for (int kt = 0; kt < eff_kt; ++kt)
        {
            const int kb0 = kt * bpt;
            const int kb1 = std::min(kb0 + bpt, k_blocks);
            if (kb0 >= kb1)
                continue;
            eval_interval(kb0, kb1, tmp64);
            if (kt == 0)
            {
                for (int c = c_begin; c < c_end; ++c)
                    out64[c] = tmp64[c];
            }
            else
            {
                for (int c = c_begin; c < c_end; ++c)
                    out64[c] = device_fp32_contract::add(out64[c], tmp64[c]);
            }
        }
    }

    /**
     * @brief Exact 0-ULP single-column native evaluation matching `CPUNativeQuantisedGemmKernel`.
     */
    [[nodiscard]] float evaluateExactNativeCol(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *a_q8,
        int col,
        int k_tiles,
        ISALevel isa)
    {
        const int chunk = col >> 6;
        const int n_local = col & 63;
        const int z = n_local >> 4;
        alignas(64) float tmp64[64];
        evaluateExactNativeChunk(packed, a_q8, chunk, z, k_tiles, isa, tmp64);
        return tmp64[n_local];
    }

    /** @brief Insert `(score, col)` into a small descending-score top-K array (deterministic tie-break).
     *  Fast-rejects below tail in 1 comparison BEFORE any duplicate scan! */
    template <bool CheckDup = true>
    inline void insertTopK(CPULMHeadShadowEngine::ScoredRow *arr, int &count, int cap,
                           float score, std::int32_t col) noexcept
    {
        if (count == cap)
        {
            const auto &tail = arr[cap - 1];
            if (score < tail.score || (score == tail.score && col > tail.col))
                return;
        }
        if constexpr (CheckDup)
        {
            for (int i = 0; i < count; ++i)
            {
                if (arr[i].col == col)
                    return;
            }
        }
        int pos = (count < cap) ? count++ : (cap - 1);
        while (pos > 0)
        {
            const auto &prev = arr[pos - 1];
            if (score > prev.score || (score == prev.score && col < prev.col))
            {
                arr[pos] = prev;
                --pos;
            }
            else
            {
                break;
            }
        }
        arr[pos] = {score, col};
    }

    /** @brief Exact first-token-tie-preserving argmax over `[begin, end)` of one FP32 row. */
    inline void argmaxRangeExact(
        const float *row,
        int begin,
        int end,
        ISALevel isa,
        float &out_val,
        int &out_idx) noexcept
    {
        float best_val = -std::numeric_limits<float>::infinity();
        int best_idx = -1;
        int i = begin;
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512 && end - i >= 16)
        {
            __m512 vmax = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
            __m512i vidx = _mm512_set1_epi32(-1);
            const __m512i step = _mm512_set1_epi32(16);
            __m512i cur = _mm512_add_epi32(
                _mm512_set1_epi32(i),
                _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
            for (; i + 16 <= end; i += 16)
            {
                const __m512 v = _mm512_loadu_ps(row + i);
                // Strict greater-than preserves earliest index on ties.
                const __mmask16 gt = _mm512_cmp_ps_mask(v, vmax, _CMP_GT_OQ);
                vmax = _mm512_mask_mov_ps(vmax, gt, v);
                vidx = _mm512_mask_mov_epi32(vidx, gt, cur);
                cur = _mm512_add_epi32(cur, step);
            }
            alignas(64) float vals[16];
            alignas(64) int idxs[16];
            _mm512_store_ps(vals, vmax);
            _mm512_store_si512(idxs, vidx);
            for (int lane = 0; lane < 16; ++lane)
            {
                if (idxs[lane] >= 0 &&
                    (best_idx < 0 || vals[lane] > best_val ||
                     (vals[lane] == best_val && idxs[lane] < best_idx)))
                {
                    best_val = vals[lane];
                    best_idx = idxs[lane];
                }
            }
        }
#endif
#if defined(__AVX2__)
        if (isa >= ISALevel::AVX2 && end - i >= 8)
        {
            __m256 vmax = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
            __m256i vidx = _mm256_set1_epi32(-1);
            const __m256i step = _mm256_set1_epi32(8);
            __m256i cur = _mm256_add_epi32(
                _mm256_set1_epi32(i),
                _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
            for (; i + 8 <= end; i += 8)
            {
                const __m256 v = _mm256_loadu_ps(row + i);
                const __m256 gt = _mm256_cmp_ps(v, vmax, _CMP_GT_OQ);
                vmax = _mm256_blendv_ps(vmax, v, gt);
                vidx = _mm256_blendv_epi8(vidx, cur, _mm256_castps_si256(gt));
                cur = _mm256_add_epi32(cur, step);
            }
            alignas(32) float vals[8];
            alignas(32) int idxs[8];
            _mm256_store_ps(vals, vmax);
            _mm256_store_si256(reinterpret_cast<__m256i *>(idxs), vidx);
            for (int lane = 0; lane < 8; ++lane)
            {
                if (idxs[lane] >= 0 &&
                    (best_idx < 0 || vals[lane] > best_val ||
                     (vals[lane] == best_val && idxs[lane] < best_idx)))
                {
                    best_val = vals[lane];
                    best_idx = idxs[lane];
                }
            }
        }
#endif
        (void)isa;
        for (; i < end; ++i)
        {
            const float v = row[i];
            if (best_idx < 0 || v > best_val)
            {
                best_val = v;
                best_idx = i;
            }
        }
        out_val = best_val;
        out_idx = best_idx;
    }

} // namespace

std::shared_ptr<const CPULMHeadShadowSlab> getOrBuildCPULMHeadShadowSlab(
    const CPUNativeQuantisedPackedWeights &packed)
{
    if (!packed.hasInterleavedData() || packed.N <= 0 || packed.K <= 0 || (packed.K & 31) != 0)
        return nullptr;

    static std::mutex cache_mutex;
    static std::unordered_map<SlabCacheKey, std::weak_ptr<const CPULMHeadShadowSlab>, SlabCacheKeyHash> cache;

    const SlabCacheKey key{
        .interleaved_ptr = packed.interleavedBase(),
        .prepared_bytes = packed.preparedBytes(),
        .N = packed.N,
        .K = packed.K,
        .codebook_id = packed.codebook_id,
    };

    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        auto it = cache.find(key);
        if (it != cache.end())
        {
            if (auto existing = it->second.lock())
                return existing;
        }
    }

    auto built = buildShadowSlab(packed);
    if (!built || !built->valid())
        return nullptr;

    std::lock_guard<std::mutex> lock(cache_mutex);
    auto &slot = cache[key];
    if (auto existing = slot.lock())
        return existing;
    slot = built;
    return built;
}

float CPULMHeadShadowEngine::dotQ4ShadowRowForTesting(
    const CPULMHeadShadowSlab &slab,
    const Q8_1Block *a_q8,
    int row,
    ISALevel isa)
{
    if (!slab.valid() || !a_q8 || row < 0 || row >= slab.N)
        return 0.0f;
    const int bpr = slab.blocks_per_row;
    const int bpr_pad4 = ((bpr + 3) / 4) * 4;
    AlignedVector<std::int8_t> a_lo(static_cast<std::size_t>(bpr_pad4) * 16u, 0);
    AlignedVector<std::int8_t> a_hi(static_cast<std::size_t>(bpr_pad4) * 16u, 0);
    AlignedVector<float> da(static_cast<std::size_t>(bpr_pad4), 0.0f);
    AlignedVector<float> neg8(static_cast<std::size_t>(bpr_pad4), 0.0f);
    for (int kb = 0; kb < bpr; ++kb)
    {
        const float d = fp16_to_fp32(a_q8[kb].d);
        da[kb] = d;
        neg8[kb] = -8.0f * d * static_cast<float>(a_q8[kb].sum_qs);
        std::memcpy(a_lo.data() + static_cast<std::size_t>(kb) * 16u, a_q8[kb].qs, 16u);
        std::memcpy(a_hi.data() + static_cast<std::size_t>(kb) * 16u, a_q8[kb].qs + 16, 16u);
    }
    alignas(64) float tile_out[16];
    dispatchDotQ4ShadowTile16(slab, a_lo.data(), a_hi.data(), da.data(), neg8.data(), row >> 4, isa, tile_out);
    return tile_out[row & 15];
}

bool CPULMHeadShadowEngine::prepare(
    const CPUNativeQuantisedPackedWeights &packed,
    int max_threads,
    bool allocate_ub_buffer,
    int max_rows)
{
    prepared_ = false;
    slab_ = getOrBuildCPULMHeadShadowSlab(packed);
    if (!slab_ || !slab_->valid())
        return false;

    const int nt = std::clamp(max_threads, 1, kMaxThreads);
    const int mr = std::clamp(max_rows, 1, kMaxMultiRows);
    prepared_max_threads_ = nt;
    prepared_max_rows_ = mr;
    const int bpr = slab_->blocks_per_row;
    const int bpr_pad4 = ((bpr + 3) / 4) * 4;
    act_.bpr = bpr;
    act_.bpr_pad4 = bpr_pad4;
    act_.q8.resize(static_cast<std::size_t>(bpr));
    act_.a_lo.resize(static_cast<std::size_t>(bpr_pad4) * 16u, 0);
    act_.a_hi.resize(static_cast<std::size_t>(bpr_pad4) * 16u, 0);
    act_.da.resize(static_cast<std::size_t>(bpr_pad4), 0.0f);
    act_.neg8_da_sumqs.resize(static_cast<std::size_t>(bpr_pad4), 0.0f);

    thread_topk_.resize(static_cast<std::size_t>(nt) * kMaxRefineTopK);
    thread_topk_counts_.assign(static_cast<std::size_t>(nt), 0);

    if (allocate_ub_buffer && mr == 1)
    {
        ub_.resize(static_cast<std::size_t>(slab_->N), 0.0f);
        thread_survivors_.resize(static_cast<std::size_t>(nt));
        for (auto &v : thread_survivors_)
            v.reserve(256);
        thread_survivor_offsets_.assign(static_cast<std::size_t>(nt) + 1u, 0);
        survivors_.reserve(1024);
        survivor_unit_starts_.reserve(1025);
        refined_vals_.reserve(1024);
    }

    if (mr > 1 || allocate_ub_buffer)
    {
        if (mr > 1)
        {
            const std::size_t mr_sz = static_cast<std::size_t>(mr);
            const std::size_t strips = static_cast<std::size_t>((mr + kMultiRowStripRows - 1) / kMultiRowStripRows);
            mr_act_.q8.resize(mr_sz * static_cast<std::size_t>(bpr));
            mr_act_.a_lo.resize(mr_sz * static_cast<std::size_t>(bpr_pad4) * 16u, 0);
            mr_act_.a_hi.resize(mr_sz * static_cast<std::size_t>(bpr_pad4) * 16u, 0);
            mr_act_.da.resize(mr_sz * static_cast<std::size_t>(bpr_pad4), 0.0f);
            mr_act_.neg8_da_sumqs.resize(mr_sz * static_cast<std::size_t>(bpr_pad4), 0.0f);
            mr_act_.lo_pack.resize(strips * static_cast<std::size_t>(bpr) * 32u, 0);
            mr_act_.hi_pack.resize(strips * static_cast<std::size_t>(bpr) * 32u, 0);
            mr_act_.da_pack.resize(strips * static_cast<std::size_t>(bpr) * 8u, 0.0f);
            mr_act_.neg8_pack.resize(strips * static_cast<std::size_t>(bpr) * 8u, 0.0f);

            mr_ub_.resize(mr_sz * static_cast<std::size_t>(slab_->N), 0.0f);
            mr_thread_topk_.resize(static_cast<std::size_t>(nt) * mr_sz * kMaxMultiRowSeeds);
            mr_thread_topk_counts_.assign(static_cast<std::size_t>(nt) * mr_sz, 0);
            mr_thread_survivors_.resize(static_cast<std::size_t>(nt) * kMaxMultiRows);
            for (int t = 0; t < nt; ++t)
            {
                for (int r = 0; r < mr; ++r)
                    mr_thread_survivors_[static_cast<std::size_t>(t * kMaxMultiRows + r)].reserve(64);
            }
            for (int r = 0; r < mr; ++r)
            {
                mr_survivors_[static_cast<std::size_t>(r)].reserve(512);
                mr_refined_vals_[static_cast<std::size_t>(r)].reserve(512);
            }
            mr_refine_units_.reserve(1024);
        }
    }

    const auto &cache = CPUExecutionGeometry::local().cache;
    const auto cfg = native_quantised::serialTileConfigForPreparedProjection(
        packed.preparedFootprint(), packed.codebook_id, packed.numerical_policy,
        packed.N, packed.K, nt, cache);
    prepared_k_tiles_ = native_quantised::nativeQuantisedUsesKPartitions(cfg.k_tiles) ? cfg.k_tiles : 1;

    resetSparseInitState();
    prepared_ = true;
    return true;
}

bool CPULMHeadShadowEngine::executeInTeam(
    const CPUNativeQuantisedPackedWeights &packed,
    const CPULMHeadShadowRequest &req)
{
    if (!prepared_ || !slab_ || !slab_->valid() || !req.hidden ||
        (!req.local_logits && !req.skip_dense_logits_write) ||
        req.mode == CPULMHeadShadowMode::Disabled)
    {
        return false;
    }

    const int N = slab_->N;
    const int K = slab_->K;
    const int bpr = act_.bpr;
    const int bpr_pad4 = act_.bpr_pad4;
    const ISALevel isa = req.isa_override.value_or(activeISALevel());
    const int tid = omp_get_thread_num();
    const int nt = std::clamp(omp_get_num_threads(), 1, prepared_max_threads_);
    const int refine_k = std::clamp(req.refine_top_k, 1, kMaxRefineTopK);
    const bool need_ub = (req.mode == CPULMHeadShadowMode::ExactCertified);
    const int tp_degree = (req.tp_ctx && req.tp_ctx->degree() > 1) ? req.tp_ctx->degree() : 1;
    const bool use_fast_ag = (tp_degree > 1 && req.tp_ctx && req.tp_ctx->hasFastInTeamShmemAllgather());
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const bool write_local = !req.skip_dense_logits_write && (req.local_logits != nullptr);
    const bool write_gathered =
        !req.skip_dense_logits_write && (req.gathered_logits != nullptr && req.full_vocab > 0);
    const bool main_lm_sub_tag = req.skip_dense_logits_write;

    const bool track_sub = (tid == 0 && PerfStatsCollector::isDomainEnabled("mk_sub"));
    using SteadyClock = std::chrono::steady_clock;
    auto t_mark = track_sub ? SteadyClock::now() : SteadyClock::time_point{};
    auto record_sub = [&](const char *mtp_name, const char *main_name) {
        if (!track_sub)
            return;
        const auto now = SteadyClock::now();
        const uint64_t ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(now - t_mark).count());
        PerfStatsCollector::recordTimingNs(
            "mk_sub", main_lm_sub_tag ? main_name : mtp_name, ns, "decode", "cpu");
        t_mark = now;
    };

    // 1. Parallel `-inf` init of the active terminal logits buffer (vectorized across all threads)
    //    overlapped with L1d activation packing on Thread 0. Skipped when `skip_dense_logits_write`
    //    is true (ordinary greedy M=1 CPU decode reads `compact_result` directly in O(1)).
    const bool need_init_local = write_local && (inited_local_ptr_ != req.local_logits);
    const bool need_init_gathered =
        write_gathered && (req.gathered_logits != req.local_logits) &&
        (inited_gathered_ptr_ != req.gathered_logits);
    auto fill_neg_inf_range = [&](float *dst, int count) {
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512)
        {
            const __m512 vinf = _mm512_set1_ps(neg_inf);
            const int vec16 = count / 16;
#pragma omp for schedule(static) nowait
            for (int i = 0; i < vec16; ++i)
                _mm512_storeu_ps(dst + static_cast<std::size_t>(i) * 16u, vinf);
            if (tid == 0)
            {
                for (int i = vec16 * 16; i < count; ++i)
                    dst[i] = neg_inf;
            }
            return;
        }
#endif
#pragma omp for schedule(static) nowait
        for (int i = 0; i < count; ++i)
            dst[i] = neg_inf;
    };
    if (need_init_local)
        fill_neg_inf_range(req.local_logits, N);
    if (need_init_gathered)
        fill_neg_inf_range(req.gathered_logits, req.full_vocab);

    if (tid == 0)
    {
        team_ok_.store(true, std::memory_order_relaxed);
        packActivationForShadow(
            req.hidden, K, packed.numerical_policy,
            act_.q8.data(), act_.a_lo.data(), act_.a_hi.data(),
            act_.da.data(), act_.neg8_da_sumqs.data(),
            bpr, bpr_pad4, need_ub ? &act_.anorm : nullptr);

        if (write_local && !need_init_local)
        {
            for (int i = 0; i < prev_local_count_; ++i)
                req.local_logits[prev_local_cols_[static_cast<std::size_t>(i)]] = neg_inf;
        }
        prev_local_count_ = 0;

        if (write_gathered && !need_init_gathered)
        {
            for (int i = 0; i < prev_gathered_count_; ++i)
                req.gathered_logits[prev_gathered_cols_[static_cast<std::size_t>(i)]] = neg_inf;
        }
        prev_gathered_count_ = 0;
    }
#pragma omp barrier
    if (tid == 0)
    {
        if (write_local)
            inited_local_ptr_ = req.local_logits;
        if (write_gathered)
            inited_gathered_ptr_ = req.gathered_logits;
    }
    record_sub("mtp0_lm_1_init_pack", "main_lm_shadow_1_init_pack");

    // Stage compact activation arrays into thread-private L1d stack memory when K <= 4096.
    constexpr int kMaxStackBpr = 128; // K <= 4096
    alignas(64) std::int8_t priv_lo[kMaxStackBpr * 16];
    alignas(64) std::int8_t priv_hi[kMaxStackBpr * 16];
    alignas(64) float priv_da[kMaxStackBpr];
    alignas(64) float priv_n8[kMaxStackBpr];
    const std::int8_t *a_lo_ptr = act_.a_lo.data();
    const std::int8_t *a_hi_ptr = act_.a_hi.data();
    const float *da_ptr = act_.da.data();
    const float *n8_ptr = act_.neg8_da_sumqs.data();
    if (bpr_pad4 <= kMaxStackBpr)
    {
        std::memcpy(priv_lo, a_lo_ptr, static_cast<std::size_t>(bpr_pad4) * 16u);
        std::memcpy(priv_hi, a_hi_ptr, static_cast<std::size_t>(bpr_pad4) * 16u);
        std::memcpy(priv_da, da_ptr, static_cast<std::size_t>(bpr_pad4) * sizeof(float));
        std::memcpy(priv_n8, n8_ptr, static_cast<std::size_t>(bpr_pad4) * sizeof(float));
        a_lo_ptr = priv_lo;
        a_hi_ptr = priv_hi;
        da_ptr = priv_da;
        n8_ptr = priv_n8;
    }
    const auto *a_lo32 = reinterpret_cast<const std::int32_t *>(a_lo_ptr);
    const auto *a_hi32 = reinterpret_cast<const std::int32_t *>(a_hi_ptr);
    const std::uint8_t *const tiles_base = slab_->q4_tiles.data();
    const std::size_t tile_stride = slab_->tile_stride_bytes;
    const std::uint16_t *const rad_base = slab_->radii.data();

    // 2. Pass 1 single-stream 32/16-row Q4_0 shadow scan.
    ScoredRow *my_topk = (tid < nt) ? (thread_topk_.data() + static_cast<std::size_t>(tid) * kMaxRefineTopK) : nullptr;
    int my_topk_cnt = 0;

    // Vectorized Top-K threshold fast-filter: >99% of 32-row tiles fail `score >= my_topk[cap-1].score`
    // in two vector compares, eliminating almost all scalar insertTopK calls on the hot bandwidth loop.
    auto filter_insert_topk32 = [&](const float *s, int r0, int cap) {
        if (!my_topk)
            return;
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512 && my_topk_cnt == cap)
        {
            const __m512 vth = _mm512_set1_ps(my_topk[cap - 1].score);
            const __m512 sv0 = _mm512_load_ps(s);
            const __m512 sv1 = _mm512_load_ps(s + 16);
            unsigned m0 = static_cast<unsigned>(_mm512_cmp_ps_mask(sv0, vth, _CMP_GE_OQ));
            unsigned m1 = static_cast<unsigned>(_mm512_cmp_ps_mask(sv1, vth, _CMP_GE_OQ));
            while (m0)
            {
                const int k = std::countr_zero(m0);
                m0 &= m0 - 1u;
                insertTopK<false>(my_topk, my_topk_cnt, cap, s[k], r0 + k);
            }
            while (m1)
            {
                const int k = std::countr_zero(m1);
                m1 &= m1 - 1u;
                insertTopK<false>(my_topk, my_topk_cnt, cap, s[16 + k], r0 + 16 + k);
            }
            return;
        }
#endif
        for (int k = 0; k < 32; ++k)
            insertTopK<false>(my_topk, my_topk_cnt, cap, s[k], r0 + k);
    };

    if (req.mode == CPULMHeadShadowMode::ShortlistQ4Shadow)
    {
        const int prefix_cols = std::clamp(req.prefix_cols, 0, N);
        const std::int32_t *extra_cols = nullptr;
        int extra_cnt = 0;
        if (req.extra_shortlist_buf && req.extra_shortlist_max > 0)
        {
            const int raw_cnt = req.extra_shortlist_buf[0];
            if (raw_cnt > 0)
            {
                extra_cnt = std::min(raw_cnt, req.extra_shortlist_max);
                extra_cols = req.extra_shortlist_buf + 1;
            }
        }
        if (extra_cnt == 0 && !req.fallback_extra_cols.empty())
        {
            extra_cols = req.fallback_extra_cols.data();
            extra_cnt = static_cast<int>(req.fallback_extra_cols.size());
        }

        // 2a. Contiguous prefix [0, prefix_tiles16 * 16) in 32-row (dual-tile) / 16-row linear stream.
        const int prefix_tiles16 = prefix_cols / 16;
        const int prefix_pairs32 = prefix_tiles16 / 2;
#pragma omp for schedule(static) nowait
        for (int p = 0; p < prefix_pairs32; ++p)
        {
            const int t0 = p * 2;
            const int r0 = t0 * 16;
            alignas(64) float s[32];
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            if (isa >= ISALevel::AVX512)
            {
                dotQ4ShadowTile32AVX512(
                    tiles_base + static_cast<std::size_t>(t0) * tile_stride,
                    tiles_base + static_cast<std::size_t>(t0 + 1) * tile_stride,
                    a_lo32, a_hi32, da_ptr, n8_ptr, bpr, s);
            }
            else
#endif
            {
                dispatchDotQ4ShadowTile16(*slab_, a_lo_ptr, a_hi_ptr, da_ptr, n8_ptr, t0, isa, s);
                dispatchDotQ4ShadowTile16(*slab_, a_lo_ptr, a_hi_ptr, da_ptr, n8_ptr, t0 + 1, isa, s + 16);
            }
            filter_insert_topk32(s, r0, refine_k);
        }
        if ((prefix_tiles16 & 1) != 0 && tid == 0)
        {
            const int t_odd = prefix_tiles16 - 1;
            alignas(64) float s[16];
            dispatchDotQ4ShadowTile16(*slab_, a_lo_ptr, a_hi_ptr, da_ptr, n8_ptr, t_odd, isa, s);
            if (my_topk)
            {
                const int r0 = t_odd * 16;
                for (int k = 0; k < 16; ++k)
                    insertTopK<false>(my_topk, my_topk_cnt, refine_k, s[k], r0 + k);
            }
        }
        // 2b. Tail of prefix [prefix_tiles16 * 16, prefix_cols) + sparse extra_cols.
        const int prefix_tail = prefix_cols - prefix_tiles16 * 16;
        const int total_tail = prefix_tail + extra_cnt;
#pragma omp for schedule(static) nowait
        for (int idx = 0; idx < total_tail; ++idx)
        {
            const int col = (idx < prefix_tail)
                ? (prefix_tiles16 * 16 + idx)
                : static_cast<int>(extra_cols[idx - prefix_tail]);
            if (col < 0 || col >= N || (idx >= prefix_tail && col < prefix_cols))
                continue;
            const float sc = dotQ4ShadowSingleRow(*slab_, a_lo_ptr, a_hi_ptr, da_ptr, n8_ptr, col, isa);
            if (my_topk)
                insertTopK<true>(my_topk, my_topk_cnt, refine_k, sc, col);
        }
        if (tid < nt)
            thread_topk_counts_[static_cast<std::size_t>(tid)] = my_topk_cnt;
#pragma omp barrier
        record_sub("mtp0_lm_2_q4_scan", "main_lm_shadow_2_q4_scan");
    }
    else if (req.mode == CPULMHeadShadowMode::UnrefinedQ4Shadow)
    {
        const int full_tiles16 = N / 16;
        const int pairs32 = full_tiles16 / 2;
#pragma omp for schedule(static) nowait
        for (int p = 0; p < pairs32; ++p)
        {
            const int t0 = p * 2;
            const int r0 = t0 * 16;
            alignas(64) float s[32];
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            if (isa >= ISALevel::AVX512)
            {
                dotQ4ShadowTile32AVX512(
                    tiles_base + static_cast<std::size_t>(t0) * tile_stride,
                    tiles_base + static_cast<std::size_t>(t0 + 1) * tile_stride,
                    a_lo32, a_hi32, da_ptr, n8_ptr, bpr, s);
            }
            else
#endif
            {
                dispatchDotQ4ShadowTile16(*slab_, a_lo_ptr, a_hi_ptr, da_ptr, n8_ptr, t0, isa, s);
                dispatchDotQ4ShadowTile16(*slab_, a_lo_ptr, a_hi_ptr, da_ptr, n8_ptr, t0 + 1, isa, s + 16);
            }
            filter_insert_topk32(s, r0, refine_k);
        }
        if ((full_tiles16 & 1) != 0 && tid == 0)
        {
            const int t_odd = full_tiles16 - 1;
            alignas(64) float s[16];
            dispatchDotQ4ShadowTile16(*slab_, a_lo_ptr, a_hi_ptr, da_ptr, n8_ptr, t_odd, isa, s);
            if (my_topk)
            {
                const int r0 = t_odd * 16;
                for (int k = 0; k < 16; ++k)
                    insertTopK<false>(my_topk, my_topk_cnt, refine_k, s[k], r0 + k);
            }
        }
#pragma omp for schedule(static) nowait
        for (int col = full_tiles16 * 16; col < N; ++col)
        {
            const float sc = dotQ4ShadowSingleRow(*slab_, a_lo_ptr, a_hi_ptr, da_ptr, n8_ptr, col, isa);
            if (my_topk)
                insertTopK<false>(my_topk, my_topk_cnt, refine_k, sc, col);
        }
        if (tid < nt)
            thread_topk_counts_[static_cast<std::size_t>(tid)] = my_topk_cnt;
#pragma omp barrier
        record_sub("mtp0_lm_2_q4_scan", "main_lm_shadow_2_q4_scan");
    }
    else // ExactCertified (Track 70 0-ULP certified screen + top-4 seed + chunk-deduped exact refine)
    {
        if (ub_.size() < static_cast<std::size_t>(N))
            return false;
        constexpr int kExactSeedK = 4;
        const float anorm = act_.anorm;
        float *ub_ptr = ub_.data();
        const int full_tiles16 = N / 16;
        const int pairs32 = full_tiles16 / 2;

        // Vectorized outward-safe `nextafter(s + r * anorm, +inf)` + fast Top-K seed filter.
        // Bit-identical to scalar `std::nextafter(s[k] + fp16_to_fp32(rad[col]) * anorm, +inf)`
        // for all finite values and +inf/NaN (eliminates 124,160 libm calls per rank!).
        auto push_ub_16 = [&](const float *s, int r0) {
#if defined(__AVX512F__)
            if (isa >= ISALevel::AVX512)
            {
                const __m512 vanorm = _mm512_set1_ps(anorm);
                const __m512 vzero = _mm512_setzero_ps();
                const __m512i vexp_mask = _mm512_set1_epi32(0x7f800000);
                const __m512i vsign_mask = _mm512_set1_epi32(static_cast<int>(0x80000000u));
                const __m512i vone = _mm512_set1_epi32(1);
                const __m512i vneg_one = _mm512_set1_epi32(-1);
                const __m512 sv = _mm512_load_ps(s);
                const __m256i r16 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(rad_base + r0));
                const __m512 rv = _mm512_cvtph_ps(r16);
                __m512 ub = _mm512_add_ps(sv, _mm512_mul_ps(rv, vanorm));
                ub = _mm512_add_ps(ub, vzero); // Canonicalize -0.0f -> +0.0f (leaves all other values bit-exact).
                const __m512i bits = _mm512_castps_si512(ub);
                const __mmask16 is_finite = _mm512_cmpneq_epi32_mask(_mm512_and_si512(bits, vexp_mask), vexp_mask);
                const __mmask16 is_neg = _mm512_test_epi32_mask(bits, vsign_mask);
                const __m512i delta = _mm512_mask_mov_epi32(vone, is_neg, vneg_one);
                const __m512i next_bits = _mm512_mask_add_epi32(bits, is_finite, bits, delta);
                _mm512_storeu_ps(ub_ptr + r0, _mm512_castsi512_ps(next_bits));
                if (my_topk)
                {
                    if (my_topk_cnt == kExactSeedK)
                    {
                        const __m512 vth = _mm512_set1_ps(my_topk[kExactSeedK - 1].score);
                        unsigned mask = static_cast<unsigned>(_mm512_cmp_ps_mask(sv, vth, _CMP_GE_OQ));
                        while (mask)
                        {
                            const int k = std::countr_zero(mask);
                            mask &= mask - 1u;
                            insertTopK<false>(my_topk, my_topk_cnt, kExactSeedK, s[k], r0 + k);
                        }
                    }
                    else
                    {
                        for (int k = 0; k < 16; ++k)
                            insertTopK<false>(my_topk, my_topk_cnt, kExactSeedK, s[k], r0 + k);
                    }
                }
                return;
            }
#endif
#if defined(__AVX2__) && defined(__F16C__)
            if (isa >= ISALevel::AVX2)
            {
                const __m256 vanorm = _mm256_set1_ps(anorm);
                const __m256 vzero = _mm256_setzero_ps();
                const __m256i vexp_mask = _mm256_set1_epi32(0x7f800000);
                const __m256i vone = _mm256_set1_epi32(1);
                const __m256i vneg_one = _mm256_set1_epi32(-1);
                const __m256i vzero_i = _mm256_setzero_si256();
                for (int half = 0; half < 16; half += 8)
                {
                    const __m256 sv = _mm256_load_ps(s + half);
                    const __m128i r8 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(rad_base + r0 + half));
                    const __m256 rv = _mm256_cvtph_ps(r8);
                    __m256 ub = _mm256_add_ps(sv, _mm256_mul_ps(rv, vanorm));
                    ub = _mm256_add_ps(ub, vzero);
                    const __m256i bits = _mm256_castps_si256(ub);
                    const __m256i is_inf_nan = _mm256_cmpeq_epi32(_mm256_and_si256(bits, vexp_mask), vexp_mask);
                    const __m256i is_neg = _mm256_cmpgt_epi32(vzero_i, bits);
                    const __m256i delta = _mm256_blendv_epi8(vone, vneg_one, is_neg);
                    const __m256i masked_delta = _mm256_andnot_si256(is_inf_nan, delta);
                    const __m256i next_bits = _mm256_add_epi32(bits, masked_delta);
                    _mm256_storeu_ps(ub_ptr + r0 + half, _mm256_castsi256_ps(next_bits));
                }
                if (my_topk)
                {
                    for (int k = 0; k < 16; ++k)
                        insertTopK<false>(my_topk, my_topk_cnt, kExactSeedK, s[k], r0 + k);
                }
                return;
            }
#endif
            for (int k = 0; k < 16; ++k)
            {
                const int col = r0 + k;
                const float r = fp16_to_fp32(rad_base[col]);
                const float ub_raw = s[k] + r * anorm;
                ub_ptr[col] = std::nextafter(ub_raw, std::numeric_limits<float>::infinity());
                if (my_topk)
                    insertTopK<false>(my_topk, my_topk_cnt, kExactSeedK, s[k], col);
            }
        };

#pragma omp for schedule(static) nowait
        for (int p = 0; p < pairs32; ++p)
        {
            const int t0 = p * 2;
            const int r0 = t0 * 16;
            alignas(64) float s[32];
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            if (isa >= ISALevel::AVX512)
            {
                dotQ4ShadowTile32AVX512(
                    tiles_base + static_cast<std::size_t>(t0) * tile_stride,
                    tiles_base + static_cast<std::size_t>(t0 + 1) * tile_stride,
                    a_lo32, a_hi32, da_ptr, n8_ptr, bpr, s);
            }
            else
#endif
            {
                dispatchDotQ4ShadowTile16(*slab_, a_lo_ptr, a_hi_ptr, da_ptr, n8_ptr, t0, isa, s);
                dispatchDotQ4ShadowTile16(*slab_, a_lo_ptr, a_hi_ptr, da_ptr, n8_ptr, t0 + 1, isa, s + 16);
            }
            push_ub_16(s, r0);
            push_ub_16(s + 16, r0 + 16);
        }
        if ((full_tiles16 & 1) != 0 && tid == 0)
        {
            const int t_odd = full_tiles16 - 1;
            alignas(64) float s[16];
            dispatchDotQ4ShadowTile16(*slab_, a_lo_ptr, a_hi_ptr, da_ptr, n8_ptr, t_odd, isa, s);
            push_ub_16(s, t_odd * 16);
        }
#pragma omp for schedule(static) nowait
        for (int col = full_tiles16 * 16; col < N; ++col)
        {
            const float sc = dotQ4ShadowSingleRow(*slab_, a_lo_ptr, a_hi_ptr, da_ptr, n8_ptr, col, isa);
            const float r = fp16_to_fp32(rad_base[col]);
            ub_ptr[col] = std::nextafter(sc + r * anorm, std::numeric_limits<float>::infinity());
            if (my_topk)
                insertTopK<false>(my_topk, my_topk_cnt, kExactSeedK, sc, col);
        }
        if (tid < nt)
            thread_topk_counts_[static_cast<std::size_t>(tid)] = my_topk_cnt;
#pragma omp barrier
        record_sub("mtp0_lm_2_q4_scan", "main_lm_shadow_2_q4_scan");

        // Exact top-4 Seed evaluation (parallel across threads 0..seed_cnt-1!) + optional 8B TP exchange.
        if (tid == 0)
        {
            ScoredRow best_seeds[kExactSeedK];
            int seed_cnt = 0;
            for (int t = 0; t < nt; ++t)
            {
                const int tc = thread_topk_counts_[static_cast<std::size_t>(t)];
                const ScoredRow *src = thread_topk_.data() + static_cast<std::size_t>(t) * kMaxRefineTopK;
                for (int i = 0; i < tc; ++i)
                    insertTopK<false>(best_seeds, seed_cnt, kExactSeedK, src[i].score, src[i].col);
            }
            exact_seed_cnt_ = seed_cnt;
            for (int i = 0; i < seed_cnt; ++i)
                exact_seed_cols_[static_cast<std::size_t>(i)] = best_seeds[i].col;
        }
#pragma omp barrier
        if (nt >= exact_seed_cnt_)
        {
            if (tid < exact_seed_cnt_)
            {
                exact_seed_vals_[static_cast<std::size_t>(tid)] = evaluateExactNativeCol(
                    packed, act_.q8.data(), exact_seed_cols_[static_cast<std::size_t>(tid)],
                    prepared_k_tiles_, isa);
            }
        }
        else if (tid == 0)
        {
            for (int i = 0; i < exact_seed_cnt_; ++i)
            {
                exact_seed_vals_[static_cast<std::size_t>(i)] = evaluateExactNativeCol(
                    packed, act_.q8.data(), exact_seed_cols_[static_cast<std::size_t>(i)],
                    prepared_k_tiles_, isa);
            }
        }
#pragma omp barrier
        if (tid == 0)
        {
            float tau_local = neg_inf;
            int best_seed_col = 0;
            for (int i = 0; i < exact_seed_cnt_; ++i)
            {
                const float exact_v = exact_seed_vals_[static_cast<std::size_t>(i)];
                const int scol = exact_seed_cols_[static_cast<std::size_t>(i)];
                if (exact_v > tau_local || (exact_v == tau_local && scol < best_seed_col))
                {
                    tau_local = exact_v;
                    best_seed_col = scol;
                }
            }
            seed_send_[0] = tau_local;
            seed_send_[1] = std::bit_cast<float>(req.vocab_offset + best_seed_col);
            global_tau_ = tau_local;
            if (tp_degree > 1 && !use_fast_ag && req.tp_ctx)
            {
                if (req.tp_ctx->allgatherFloats(seed_send_.data(), seed_recv_.data(), 2u))
                {
                    float gtau = neg_inf;
                    for (int r = 0; r < tp_degree; ++r)
                        gtau = std::max(gtau, seed_recv_[static_cast<std::size_t>(r) * 2u]);
                    global_tau_ = gtau;
                }
                else
                {
                    team_ok_.store(false, std::memory_order_relaxed);
                }
            }
        }
        if (use_fast_ag)
        {
#pragma omp barrier
            if (!req.tp_ctx->allgatherFloats(seed_send_.data(), seed_recv_.data(), 2u))
            {
                team_ok_.store(false, std::memory_order_relaxed);
            }
            else if (tid == 0)
            {
                float gtau = neg_inf;
                for (int r = 0; r < tp_degree; ++r)
                    gtau = std::max(gtau, seed_recv_[static_cast<std::size_t>(r) * 2u]);
                global_tau_ = gtau;
            }
        }
#pragma omp barrier
        if (!team_ok_.load(std::memory_order_relaxed))
            return false;

        // Compact survivors `{col : !(ub[col] < global_tau_)}` in ascending column order (SIMD vectorized!).
        const float tau = global_tau_;
        if (tid < nt)
        {
            auto &my_surv = thread_survivors_[static_cast<std::size_t>(tid)];
            my_surv.clear();
            const int begin = (tid * N) / nt;
            const int end = ((tid + 1) * N) / nt;
            int col = begin;
#if defined(__AVX512F__)
            if (isa >= ISALevel::AVX512 && end - col >= 16)
            {
                const __m512 vtau = _mm512_set1_ps(tau);
                for (; col + 16 <= end; col += 16)
                {
                    // _CMP_NLT_UQ matches `!(ub < tau)` bit-for-bit (returns true for >= and NaN).
                    unsigned mask = static_cast<unsigned>(
                        _mm512_cmp_ps_mask(_mm512_loadu_ps(ub_ptr + col), vtau, _CMP_NLT_UQ));
                    while (mask)
                    {
                        const int k = std::countr_zero(mask);
                        mask &= mask - 1u;
                        my_surv.push_back(col + k);
                    }
                }
            }
#endif
#if defined(__AVX2__)
            if (isa >= ISALevel::AVX2 && end - col >= 8)
            {
                const __m256 vtau = _mm256_set1_ps(tau);
                for (; col + 8 <= end; col += 8)
                {
                    unsigned mask = static_cast<unsigned>(_mm256_movemask_ps(
                        _mm256_cmp_ps(_mm256_loadu_ps(ub_ptr + col), vtau, _CMP_NLT_UQ)));
                    while (mask)
                    {
                        const int k = std::countr_zero(mask);
                        mask &= mask - 1u;
                        my_surv.push_back(col + k);
                    }
                }
            }
#endif
            for (; col < end; ++col)
            {
                if (!(ub_ptr[col] < tau))
                    my_surv.push_back(col);
            }
        }
#pragma omp barrier
        // Merge thread-local survivors (typically ~10-40 ints total) and group unique chunks on Thread 0
        // in one single block, eliminating two extra 28-core barriers!
        const bool q8_subchunk =
            packed.codebook_id == native_quantised_formats::Q8_0.codebook_id &&
            !packed.is_superblock && !packed.is_asymmetric &&
            packed.usesSignedInt8SingleScale() &&
            isa >= ISALevel::AVX2;
        const int unit_shift = q8_subchunk ? 4 : 6;
        if (tid == 0)
        {
            int total = 0;
            for (int t = 0; t < nt; ++t)
                total += static_cast<int>(thread_survivors_[static_cast<std::size_t>(t)].size());
            total_survivors_ = total;
            if (static_cast<int>(survivors_.size()) < total)
            {
                survivors_.resize(static_cast<std::size_t>(total));
                refined_vals_.resize(static_cast<std::size_t>(total));
            }
            int off = 0;
            for (int t = 0; t < nt; ++t)
            {
                const auto &ts = thread_survivors_[static_cast<std::size_t>(t)];
                if (!ts.empty())
                {
                    std::memcpy(survivors_.data() + off, ts.data(), ts.size() * sizeof(std::int32_t));
                    off += static_cast<int>(ts.size());
                }
            }
            // `survivors_[0..total)` is strictly ascending because threads scanned disjoint ascending ranges!
            survivor_unit_starts_.clear();
            int i = 0;
            while (i < total)
            {
                survivor_unit_starts_.push_back(i);
                const int key = survivors_[static_cast<std::size_t>(i)] >> unit_shift;
                ++i;
                while (i < total && (survivors_[static_cast<std::size_t>(i)] >> unit_shift) == key)
                    ++i;
            }
            survivor_unit_starts_.push_back(total);
        }
#pragma omp barrier

        const int S = total_survivors_;
        const int num_units = std::max(0, static_cast<int>(survivor_unit_starts_.size()) - 1);
#pragma omp for schedule(dynamic, 1)
        for (int u = 0; u < num_units; ++u)
        {
            const int s_begin = survivor_unit_starts_[static_cast<std::size_t>(u)];
            const int s_end = survivor_unit_starts_[static_cast<std::size_t>(u + 1)];
            const int first_col = survivors_[static_cast<std::size_t>(s_begin)];
            const int chunk = first_col >> 6;
            const int sub_z = q8_subchunk ? ((first_col & 63) >> 4) : -1;
            alignas(64) float tmp64[64];
            evaluateExactNativeChunk(packed, act_.q8.data(), chunk, sub_z, prepared_k_tiles_, isa, tmp64);
            for (int i = s_begin; i < s_end; ++i)
                refined_vals_[static_cast<std::size_t>(i)] = tmp64[survivors_[static_cast<std::size_t>(i)] & 63];
        }

        // Write top-K survivors (including guaranteed exact winning argmax) into local_logits
        // and compactly gather top-K into gathered_logits / compact_result when requested.
        if (tid == 0)
        {
            if (track_sub)
            {
                PerfStatsCollector::addCounter(
                    "mk_sub", main_lm_sub_tag ? "main_lm_exact_survivors" : "mtp0_lm_exact_survivors",
                    static_cast<double>(S), "decode");
                PerfStatsCollector::addCounter(
                    "mk_sub", main_lm_sub_tag ? "main_lm_exact_units" : "mtp0_lm_exact_units",
                    static_cast<double>(num_units), "decode");
            }
            int top_cnt = 0;
            for (int i = 0; i < S; ++i)
            {
                insertTopK(merged_topk_.data(), top_cnt, refine_k,
                           refined_vals_[static_cast<std::size_t>(i)],
                           survivors_[static_cast<std::size_t>(i)]);
            }
            merged_topk_count_ = top_cnt;
            prev_local_count_ = write_local ? top_cnt : 0;
            for (int i = 0; i < top_cnt; ++i)
            {
                const int col = merged_topk_[static_cast<std::size_t>(i)].col;
                const float val = merged_topk_[static_cast<std::size_t>(i)].score;
                if (write_local)
                {
                    req.local_logits[col] = val;
                    prev_local_cols_[static_cast<std::size_t>(i)] = col;
                }
                send_pairs_[static_cast<std::size_t>(i) * 2u] = std::bit_cast<float>(req.vocab_offset + col);
                send_pairs_[static_cast<std::size_t>(i) * 2u + 1u] = val;
            }
            for (int i = top_cnt; i < refine_k; ++i)
            {
                send_pairs_[static_cast<std::size_t>(i) * 2u] = std::bit_cast<float>(std::int32_t{-1});
                send_pairs_[static_cast<std::size_t>(i) * 2u + 1u] = neg_inf;
            }
        }
        record_sub("mtp0_lm_3_exact_refine", "main_lm_shadow_3_exact_refine");
        goto publish_gathered;
    }

    // 3. Merge per-thread Top-K candidates (ShortlistQ4Shadow / UnrefinedQ4Shadow) on Thread 0.
    if (tid == 0)
    {
        int cnt = 0;
        for (int t = 0; t < nt; ++t)
        {
            const int tc = thread_topk_counts_[static_cast<std::size_t>(t)];
            const ScoredRow *src = thread_topk_.data() + static_cast<std::size_t>(t) * kMaxRefineTopK;
            for (int i = 0; i < tc; ++i)
                insertTopK(merged_topk_.data(), cnt, refine_k, src[i].score, src[i].col);
        }
        merged_topk_count_ = cnt;
    }
#pragma omp barrier

    // 4. Exact native refinement of merged Top-K candidates in parallel across the team (~2-4 us!).
    {
        const int M = merged_topk_count_;
#pragma omp for schedule(static)
        for (int i = 0; i < M; ++i)
        {
            merged_exact_vals_[static_cast<std::size_t>(i)] = evaluateExactNativeCol(
                packed, act_.q8.data(), merged_topk_[static_cast<std::size_t>(i)].col,
                prepared_k_tiles_, isa);
        }
    }

    // 5. Write exact refined Top-K logits and pack compact sparse gather pairs.
    if (tid == 0)
    {
        const int M = merged_topk_count_;
        prev_local_count_ = write_local ? M : 0;
        for (int i = 0; i < M; ++i)
        {
            const int col = merged_topk_[static_cast<std::size_t>(i)].col;
            const float val = merged_exact_vals_[static_cast<std::size_t>(i)];
            if (write_local)
            {
                req.local_logits[col] = val;
                prev_local_cols_[static_cast<std::size_t>(i)] = col;
            }
            send_pairs_[static_cast<std::size_t>(i) * 2u] = std::bit_cast<float>(req.vocab_offset + col);
            send_pairs_[static_cast<std::size_t>(i) * 2u + 1u] = val;
        }
        for (int i = M; i < refine_k; ++i)
        {
            send_pairs_[static_cast<std::size_t>(i) * 2u] = std::bit_cast<float>(std::int32_t{-1});
            send_pairs_[static_cast<std::size_t>(i) * 2u + 1u] = neg_inf;
        }
    }
    record_sub("mtp0_lm_3_exact_refine", "main_lm_shadow_3_exact_refine");

publish_gathered:
    {
        const bool need_tp_gather =
            (tp_degree > 1 && req.tp_ctx != nullptr) && (write_gathered || req.compact_result != nullptr);
        const int vocab_limit_global = req.full_vocab > 0 ? req.full_vocab : (req.vocab_offset + N);
        if (need_tp_gather)
        {
            const std::size_t send_floats = static_cast<std::size_t>(refine_k) * 2u;
            if (use_fast_ag)
            {
#pragma omp barrier
                if (!req.tp_ctx->allgatherFloats(send_pairs_.data(), recv_pairs_.data(), send_floats))
                    team_ok_.store(false, std::memory_order_relaxed);
            }
            else if (tid == 0)
            {
                if (!req.tp_ctx->allgatherFloats(send_pairs_.data(), recv_pairs_.data(), send_floats))
                    team_ok_.store(false, std::memory_order_relaxed);
            }
            if (tid == 0 && team_ok_.load(std::memory_order_relaxed))
            {
                int gcnt = 0;
                int g_best_id = -1;
                float g_top1 = neg_inf;
                float g_top2 = neg_inf;
                const int total_entries = tp_degree * refine_k;
                for (int i = 0; i < total_entries; ++i)
                {
                    const std::int32_t gid = std::bit_cast<std::int32_t>(recv_pairs_[static_cast<std::size_t>(i) * 2u]);
                    const float val = recv_pairs_[static_cast<std::size_t>(i) * 2u + 1u];
                    if (gid >= 0 && gid < vocab_limit_global)
                    {
                        if (write_gathered)
                        {
                            req.gathered_logits[gid] = val;
                            prev_gathered_cols_[static_cast<std::size_t>(gcnt++)] = gid;
                        }
                        if (g_best_id < 0 || val > g_top1 || (val == g_top1 && gid < g_best_id))
                        {
                            if (g_best_id >= 0 && gid != g_best_id && g_top1 > g_top2)
                                g_top2 = g_top1;
                            g_top1 = val;
                            g_best_id = gid;
                        }
                        else if (gid != g_best_id && val > g_top2)
                        {
                            g_top2 = val;
                        }
                    }
                }
                // Belt-and-suspenders fallback (unreachable for finite ExactCertified weights):
                // if all refined survivors were somehow empty across ranks, recover winning exact seed.
                if (g_best_id < 0 && need_ub)
                {
                    for (int r = 0; r < tp_degree; ++r)
                    {
                        const float sv = seed_recv_[static_cast<std::size_t>(r) * 2u];
                        const std::int32_t sid = std::bit_cast<std::int32_t>(seed_recv_[static_cast<std::size_t>(r) * 2u + 1u]);
                        if (sid >= 0 && sid < vocab_limit_global &&
                            (g_best_id < 0 || sv > g_top1 || (sv == g_top1 && sid < g_best_id)))
                        {
                            g_top1 = sv;
                            g_best_id = sid;
                        }
                    }
                }
                prev_gathered_count_ = write_gathered ? gcnt : 0;
                if (req.compact_result)
                {
                    const int lcnt = write_local ? prev_local_count_ : 0;
                    const bool local_fits = (lcnt <= CPULMHeadShadowCompactResult::kMaxEntries);
                    const bool gathered_fits = (!write_gathered || gcnt <= CPULMHeadShadowCompactResult::kMaxEntries);
                    if (g_best_id >= 0 && local_fits && gathered_fits)
                    {
                        req.compact_result->producer_tag = req.compact_producer_tag;
                        req.compact_result->local_count = lcnt;
                        req.compact_result->local_vocab_limit = write_local ? N : 0;
                        for (int i = 0; i < lcnt; ++i)
                        {
                            const std::int32_t c = prev_local_cols_[static_cast<std::size_t>(i)];
                            req.compact_result->local_ids[static_cast<std::size_t>(i)] = c;
                            req.compact_result->local_vals[static_cast<std::size_t>(i)] = req.local_logits[c];
                        }
                        req.compact_result->gathered_count = write_gathered ? gcnt : 0;
                        req.compact_result->gathered_vocab_limit = write_gathered ? req.full_vocab : 0;
                        req.compact_result->global_top1_id = g_best_id;
                        req.compact_result->global_top1_val = g_top1;
                        req.compact_result->global_top2_val = g_top2;
                        if (write_gathered && gcnt > 0)
                        {
                            std::memcpy(req.compact_result->gathered_ids.data(), prev_gathered_cols_.data(),
                                        static_cast<std::size_t>(gcnt) * sizeof(std::int32_t));
                        }
                        req.compact_result->magic = CPULMHeadShadowCompactResult::kValidMagic;
                    }
                    else
                    {
                        req.compact_result->magic = 0;
                        req.compact_result->producer_tag = 0;
                    }
                }
            }
        }
        else if (tid == 0)
        {
            int gcnt = 0;
            int g_best_id = -1;
            float g_top1 = neg_inf;
            float g_top2 = neg_inf;
            const bool copy_to_gathered = write_gathered && (req.gathered_logits != req.local_logits);
            for (int i = 0; i < merged_topk_count_; ++i)
            {
                const std::int32_t gid = std::bit_cast<std::int32_t>(send_pairs_[static_cast<std::size_t>(i) * 2u]);
                const float val = send_pairs_[static_cast<std::size_t>(i) * 2u + 1u];
                if (gid >= 0 && gid < vocab_limit_global)
                {
                    if (copy_to_gathered)
                    {
                        req.gathered_logits[gid] = val;
                        prev_gathered_cols_[static_cast<std::size_t>(gcnt++)] = gid;
                    }
                    if (g_best_id < 0 || val > g_top1 || (val == g_top1 && gid < g_best_id))
                    {
                        if (g_best_id >= 0 && gid != g_best_id && g_top1 > g_top2)
                            g_top2 = g_top1;
                        g_top1 = val;
                        g_best_id = gid;
                    }
                    else if (gid != g_best_id && val > g_top2)
                    {
                        g_top2 = val;
                    }
                }
            }
            if (g_best_id < 0 && need_ub)
            {
                const std::int32_t sid = std::bit_cast<std::int32_t>(seed_send_[1]);
                if (sid >= 0 && sid < vocab_limit_global)
                {
                    g_best_id = sid;
                    g_top1 = seed_send_[0];
                }
            }
            prev_gathered_count_ = copy_to_gathered ? gcnt : 0;
            if (req.compact_result)
            {
                const int lcnt = write_local ? prev_local_count_ : 0;
                const bool local_fits = (lcnt <= CPULMHeadShadowCompactResult::kMaxEntries);
                const bool gathered_fits = (!copy_to_gathered || gcnt <= CPULMHeadShadowCompactResult::kMaxEntries);
                if (g_best_id >= 0 && local_fits && gathered_fits)
                {
                    req.compact_result->producer_tag = req.compact_producer_tag;
                    req.compact_result->local_count = lcnt;
                    req.compact_result->local_vocab_limit = write_local ? N : 0;
                    for (int i = 0; i < lcnt; ++i)
                    {
                        const std::int32_t c = prev_local_cols_[static_cast<std::size_t>(i)];
                        req.compact_result->local_ids[static_cast<std::size_t>(i)] = c;
                        req.compact_result->local_vals[static_cast<std::size_t>(i)] = req.local_logits[c];
                    }
                    req.compact_result->gathered_count = copy_to_gathered ? gcnt : 0;
                    req.compact_result->gathered_vocab_limit = copy_to_gathered ? req.full_vocab : 0;
                    req.compact_result->global_top1_id = g_best_id;
                    req.compact_result->global_top1_val = g_top1;
                    req.compact_result->global_top2_val = g_top2;
                    if (copy_to_gathered && gcnt > 0)
                    {
                        std::memcpy(req.compact_result->gathered_ids.data(), prev_gathered_cols_.data(),
                                    static_cast<std::size_t>(gcnt) * sizeof(std::int32_t));
                    }
                    req.compact_result->magic = CPULMHeadShadowCompactResult::kValidMagic;
                }
                else
                {
                    req.compact_result->magic = 0;
                    req.compact_result->producer_tag = 0;
                }
            }
        }
    }
    record_sub("mtp0_lm_4_gather_publish", "main_lm_shadow_4_gather_publish");

    // CollectiveTeam invariant: publish all writes and return identical status across all threads.
#pragma omp barrier
    return team_ok_.load(std::memory_order_relaxed);
}

bool CPULMHeadShadowEngine::executeMultiRowExactInTeam(
    const CPUNativeQuantisedPackedWeights &packed,
    const CPULMHeadShadowMultiRowRequest &req)
{
    if (!prepared_ || !slab_ || !slab_->valid() || !req.hidden || !req.pairs_output ||
        req.live_rows <= 0 || req.live_rows > prepared_max_rows_ || req.live_rows > kMaxMultiRows)
    {
        return false;
    }

    const int M = req.live_rows;
    const int N = slab_->N;
    const int K = slab_->K;
    const int bpr = act_.bpr;
    const int bpr_pad4 = act_.bpr_pad4;
    if (mr_ub_.size() < static_cast<std::size_t>(M) * static_cast<std::size_t>(N))
        return false;

    const ISALevel isa = req.isa_override.value_or(activeISALevel());
    const int tid = omp_get_thread_num();
    const int nt = std::clamp(omp_get_num_threads(), 1, prepared_max_threads_);
    const int tp_degree = (req.tp_ctx && req.tp_ctx->degree() > 1) ? req.tp_ctx->degree() : 1;
    if (tp_degree > kMaxTPDegree)
        return false;
    const bool use_fast_ag = (tp_degree > 1 && req.tp_ctx && req.tp_ctx->hasFastInTeamShmemAllgather());
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const int vocab_limit_global = req.full_vocab > 0 ? req.full_vocab : (req.vocab_offset + N);
    const int strip_count = (M + kMultiRowStripRows - 1) / kMultiRowStripRows;

    const bool track_sub = (tid == 0 && PerfStatsCollector::isDomainEnabled("mk_sub"));
    using SteadyClock = std::chrono::steady_clock;
    auto t_mark = track_sub ? SteadyClock::now() : SteadyClock::time_point{};
    auto record_sub = [&](const char *name) {
        if (!track_sub)
            return;
        const auto now = SteadyClock::now();
        const uint64_t ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(now - t_mark).count());
        PerfStatsCollector::recordTimingNs("mk_sub", name, ns, "decode", "cpu");
        t_mark = now;
    };

    if (tid == 0)
        team_ok_.store(true, std::memory_order_relaxed);

    // Phase 1: Parallel per-row activation quantization + zero-false-sharing strip repack.
#pragma omp for schedule(static)
    for (int r = 0; r < M; ++r)
    {
        const std::size_t q_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(bpr_pad4);
        packActivationForShadow(
            req.hidden + static_cast<std::size_t>(r) * static_cast<std::size_t>(K),
            K,
            packed.numerical_policy,
            mr_act_.q8.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(bpr),
            mr_act_.a_lo.data() + q_off * 16u,
            mr_act_.a_hi.data() + q_off * 16u,
            mr_act_.da.data() + q_off,
            mr_act_.neg8_da_sumqs.data() + q_off,
            bpr,
            bpr_pad4,
            &mr_act_.anorm[static_cast<std::size_t>(r)]);
    }
#pragma omp for schedule(static)
    for (int kb = 0; kb < bpr; ++kb)
    {
        for (int s = 0; s < strip_count; ++s)
        {
            const int r_base = s * kMultiRowStripRows;
            const int strip_rows = std::min(kMultiRowStripRows, M - r_base);
            std::int32_t *lo_dst =
                mr_act_.lo_pack.data() +
                (static_cast<std::size_t>(s) * static_cast<std::size_t>(bpr) + static_cast<std::size_t>(kb)) * 32u;
            std::int32_t *hi_dst =
                mr_act_.hi_pack.data() +
                (static_cast<std::size_t>(s) * static_cast<std::size_t>(bpr) + static_cast<std::size_t>(kb)) * 32u;
            float *da_dst =
                mr_act_.da_pack.data() +
                (static_cast<std::size_t>(s) * static_cast<std::size_t>(bpr) + static_cast<std::size_t>(kb)) * 8u;
            float *n8_dst =
                mr_act_.neg8_pack.data() +
                (static_cast<std::size_t>(s) * static_cast<std::size_t>(bpr) + static_cast<std::size_t>(kb)) * 8u;
            for (int sr = 0; sr < strip_rows; ++sr)
            {
                const int r = r_base + sr;
                const std::size_t q_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(bpr_pad4);
                const auto *lo32 = reinterpret_cast<const std::int32_t *>(mr_act_.a_lo.data() + q_off * 16u) + kb * 4;
                const auto *hi32 = reinterpret_cast<const std::int32_t *>(mr_act_.a_hi.data() + q_off * 16u) + kb * 4;
                for (int j4 = 0; j4 < 4; ++j4)
                {
                    lo_dst[j4 * 8 + sr] = lo32[j4];
                    hi_dst[j4 * 8 + sr] = hi32[j4];
                }
                da_dst[sr] = mr_act_.da[q_off + static_cast<std::size_t>(kb)];
                n8_dst[sr] = mr_act_.neg8_da_sumqs[q_off + static_cast<std::size_t>(kb)];
            }
            for (int sr = strip_rows; sr < kMultiRowStripRows; ++sr)
            {
                for (int j4 = 0; j4 < 4; ++j4)
                {
                    lo_dst[j4 * 8 + sr] = 0;
                    hi_dst[j4 * 8 + sr] = 0;
                }
                da_dst[sr] = 0.0f;
                n8_dst[sr] = 0.0f;
            }
        }
    }
    record_sub("verifier_lm_shadow_1_pack");

    // Phase 2: Single-stream multi-row Q4_0 shadow scan + outward-rounded UB + Top-4 seeds.
    // Every thread `tid` owns identical disjoint ascending column range `[col_begin, col_end)` in
    // Phase 2 (write `mr_ub_`) and Phase 4 (read `mr_ub_`), keeping `mr_ub_` 100% L2-resident!
    const int full_tiles16 = N / 16;
    const int t_begin = (tid < nt) ? ((tid * full_tiles16) / nt) : full_tiles16;
    const int t_end = (tid < nt) ? (((tid + 1) * full_tiles16) / nt) : full_tiles16;
    const int col_begin = t_begin * 16;
    const int col_end = (tid < nt) ? ((tid + 1 == nt) ? N : (t_end * 16)) : N;

    ScoredRow my_topk[kMaxMultiRows][kMaxMultiRowSeeds];
    int my_topk_cnt[kMaxMultiRows]{};
    const std::uint16_t *const rad_base = slab_->radii.data();
    float *const ub_base = mr_ub_.data();
    const std::size_t N_sz = static_cast<std::size_t>(N);

    auto push_ub16_strip = [&](int r_base, int strip_rows, int col0, const float scores[8][16]) {
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512)
        {
            const __m512 vzero = _mm512_setzero_ps();
            const __m512i vexp_mask = _mm512_set1_epi32(0x7f800000);
            const __m512i vsign_mask = _mm512_set1_epi32(static_cast<int>(0x80000000u));
            const __m512i vone = _mm512_set1_epi32(1);
            const __m512i vneg_one = _mm512_set1_epi32(-1);
            const __m512 rv = _mm512_cvtph_ps(
                _mm256_loadu_si256(reinterpret_cast<const __m256i *>(rad_base + col0)));
            for (int sr = 0; sr < strip_rows; ++sr)
            {
                const int r = r_base + sr;
                const __m512 sv = _mm512_load_ps(scores[sr]);
                __m512 ub = _mm512_add_ps(
                    sv, _mm512_mul_ps(rv, _mm512_set1_ps(mr_act_.anorm[static_cast<std::size_t>(r)])));
                ub = _mm512_add_ps(ub, vzero);
                const __m512i bits = _mm512_castps_si512(ub);
                const __mmask16 is_finite =
                    _mm512_cmpneq_epi32_mask(_mm512_and_si512(bits, vexp_mask), vexp_mask);
                const __mmask16 is_neg = _mm512_test_epi32_mask(bits, vsign_mask);
                const __m512i delta = _mm512_mask_mov_epi32(vone, is_neg, vneg_one);
                const __m512i next_bits = _mm512_mask_add_epi32(bits, is_finite, bits, delta);
                _mm512_storeu_ps(
                    ub_base + static_cast<std::size_t>(r) * N_sz + col0,
                    _mm512_castsi512_ps(next_bits));
                int &cnt = my_topk_cnt[r];
                if (cnt == kMaxMultiRowSeeds)
                {
                    const __m512 vth = _mm512_set1_ps(my_topk[r][kMaxMultiRowSeeds - 1].score);
                    unsigned mask = static_cast<unsigned>(_mm512_cmp_ps_mask(sv, vth, _CMP_GE_OQ));
                    while (mask)
                    {
                        const int k = std::countr_zero(mask);
                        mask &= mask - 1u;
                        insertTopK<false>(my_topk[r], cnt, kMaxMultiRowSeeds, scores[sr][k], col0 + k);
                    }
                }
                else
                {
                    for (int k = 0; k < 16; ++k)
                        insertTopK<false>(my_topk[r], cnt, kMaxMultiRowSeeds, scores[sr][k], col0 + k);
                }
            }
            return;
        }
#endif
#if defined(__AVX2__) && defined(__F16C__)
        if (isa >= ISALevel::AVX2)
        {
            const __m256 vzero = _mm256_setzero_ps();
            const __m256i vexp_mask = _mm256_set1_epi32(0x7f800000);
            const __m256i vone = _mm256_set1_epi32(1);
            const __m256i vneg_one = _mm256_set1_epi32(-1);
            const __m256i vzero_i = _mm256_setzero_si256();
            const __m256 rv0 = _mm256_cvtph_ps(
                _mm_loadu_si128(reinterpret_cast<const __m128i *>(rad_base + col0)));
            const __m256 rv1 = _mm256_cvtph_ps(
                _mm_loadu_si128(reinterpret_cast<const __m128i *>(rad_base + col0 + 8)));
            for (int sr = 0; sr < strip_rows; ++sr)
            {
                const int r = r_base + sr;
                const __m256 vanorm = _mm256_set1_ps(mr_act_.anorm[static_cast<std::size_t>(r)]);
                auto store_half = [&](int half, __m256 rv) {
                    const __m256 sv = _mm256_load_ps(scores[sr] + half);
                    __m256 ub = _mm256_add_ps(sv, _mm256_mul_ps(rv, vanorm));
                    ub = _mm256_add_ps(ub, vzero);
                    const __m256i bits = _mm256_castps_si256(ub);
                    const __m256i is_inf_nan = _mm256_cmpeq_epi32(_mm256_and_si256(bits, vexp_mask), vexp_mask);
                    const __m256i is_neg = _mm256_cmpgt_epi32(vzero_i, bits);
                    const __m256i delta = _mm256_blendv_epi8(vone, vneg_one, is_neg);
                    const __m256i next_bits = _mm256_add_epi32(bits, _mm256_andnot_si256(is_inf_nan, delta));
                    _mm256_storeu_ps(
                        ub_base + static_cast<std::size_t>(r) * N_sz + col0 + half,
                        _mm256_castsi256_ps(next_bits));
                };
                store_half(0, rv0);
                store_half(8, rv1);
                int &cnt = my_topk_cnt[r];
                for (int k = 0; k < 16; ++k)
                    insertTopK<false>(my_topk[r], cnt, kMaxMultiRowSeeds, scores[sr][k], col0 + k);
            }
            return;
        }
#endif
        float r_vals[16];
        for (int k = 0; k < 16; ++k)
            r_vals[k] = fp16_to_fp32(rad_base[col0 + k]);
        for (int sr = 0; sr < strip_rows; ++sr)
        {
            const int r = r_base + sr;
            const float anorm = mr_act_.anorm[static_cast<std::size_t>(r)];
            float *ub_r = ub_base + static_cast<std::size_t>(r) * N_sz + col0;
            int &cnt = my_topk_cnt[r];
            for (int k = 0; k < 16; ++k)
            {
                ub_r[k] = std::nextafter(scores[sr][k] + r_vals[k] * anorm, std::numeric_limits<float>::infinity());
                insertTopK<false>(my_topk[r], cnt, kMaxMultiRowSeeds, scores[sr][k], col0 + k);
            }
        }
    };

    if (tid < nt)
    {
        for (int t = t_begin; t < t_end; ++t)
        {
            const int col0 = t * 16;
            for (int s = 0; s < strip_count; ++s)
            {
                const int r_base = s * kMultiRowStripRows;
                const int strip_rows = std::min(kMultiRowStripRows, M - r_base);
                alignas(64) float scores[8][16];
                dispatchDotQ4ShadowTile16Strip(
                    *slab_, t, r_base, strip_rows,
                    mr_act_.lo_pack.data() + static_cast<std::size_t>(s) * static_cast<std::size_t>(bpr) * 32u,
                    mr_act_.hi_pack.data() + static_cast<std::size_t>(s) * static_cast<std::size_t>(bpr) * 32u,
                    mr_act_.da_pack.data() + static_cast<std::size_t>(s) * static_cast<std::size_t>(bpr) * 8u,
                    mr_act_.neg8_pack.data() + static_cast<std::size_t>(s) * static_cast<std::size_t>(bpr) * 8u,
                    mr_act_.a_lo.data(), mr_act_.a_hi.data(),
                    mr_act_.da.data(), mr_act_.neg8_da_sumqs.data(),
                    bpr_pad4, isa, scores);
                push_ub16_strip(r_base, strip_rows, col0, scores);
            }
        }
        // Tail columns [full_tiles16 * 16, N) owned exclusively by the final active thread.
        if (tid + 1 == nt)
        {
            for (int col = full_tiles16 * 16; col < N; ++col)
            {
                const float r_rad = fp16_to_fp32(rad_base[col]);
                for (int r = 0; r < M; ++r)
                {
                    const std::size_t q_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(bpr_pad4);
                    const float sc = dotQ4ShadowSingleRow(
                        *slab_,
                        mr_act_.a_lo.data() + q_off * 16u,
                        mr_act_.a_hi.data() + q_off * 16u,
                        mr_act_.da.data() + q_off,
                        mr_act_.neg8_da_sumqs.data() + q_off,
                        col, isa);
                    ub_base[static_cast<std::size_t>(r) * N_sz + col] =
                        std::nextafter(sc + r_rad * mr_act_.anorm[static_cast<std::size_t>(r)],
                                       std::numeric_limits<float>::infinity());
                    insertTopK<false>(my_topk[r], my_topk_cnt[r], kMaxMultiRowSeeds, sc, col);
                }
            }
        }
        for (int r = 0; r < M; ++r)
        {
            const std::size_t slot = static_cast<std::size_t>(tid * prepared_max_rows_ + r);
            mr_thread_topk_counts_[slot] = my_topk_cnt[r];
            for (int k = 0; k < my_topk_cnt[r]; ++k)
                mr_thread_topk_[slot * kMaxMultiRowSeeds + static_cast<std::size_t>(k)] = my_topk[r][k];
        }
    }
#pragma omp barrier
    record_sub("verifier_lm_shadow_2_q4_scan");

    // Phase 3: Parallel per-row top-4 seed merge + parallel exact seed evaluation + ONE batched M*8B AG.
#pragma omp for schedule(static)
    for (int r = 0; r < M; ++r)
    {
        ScoredRow best_seeds[kMaxMultiRowSeeds];
        int seed_cnt = 0;
        for (int t = 0; t < nt; ++t)
        {
            const std::size_t slot = static_cast<std::size_t>(t * prepared_max_rows_ + r);
            const int tc = mr_thread_topk_counts_[slot];
            const ScoredRow *src = mr_thread_topk_.data() + slot * kMaxMultiRowSeeds;
            for (int k = 0; k < tc; ++k)
                insertTopK<false>(best_seeds, seed_cnt, kMaxMultiRowSeeds, src[k].score, src[k].col);
        }
        mr_seed_cnt_[static_cast<std::size_t>(r)] = seed_cnt;
        for (int k = 0; k < seed_cnt; ++k)
            mr_seed_cols_[static_cast<std::size_t>(r * kMaxMultiRowSeeds + k)] = best_seeds[k].col;
    }

    const int total_seed_slots = M * kMaxMultiRowSeeds;
#pragma omp for schedule(dynamic, 1)
    for (int idx = 0; idx < total_seed_slots; ++idx)
    {
        const int r = idx / kMaxMultiRowSeeds;
        const int k = idx % kMaxMultiRowSeeds;
        if (k < mr_seed_cnt_[static_cast<std::size_t>(r)])
        {
            mr_seed_vals_[static_cast<std::size_t>(idx)] = evaluateExactNativeCol(
                packed,
                mr_act_.q8.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(bpr),
                mr_seed_cols_[static_cast<std::size_t>(idx)],
                prepared_k_tiles_,
                isa);
        }
    }

    if (tid == 0)
    {
        for (int r = 0; r < M; ++r)
        {
            float tau_local = neg_inf;
            int best_seed_col = 0;
            const int scnt = mr_seed_cnt_[static_cast<std::size_t>(r)];
            for (int k = 0; k < scnt; ++k)
            {
                const int idx = r * kMaxMultiRowSeeds + k;
                const float ev = mr_seed_vals_[static_cast<std::size_t>(idx)];
                const int scol = mr_seed_cols_[static_cast<std::size_t>(idx)];
                if (ev > tau_local || (ev == tau_local && scol < best_seed_col))
                {
                    tau_local = ev;
                    best_seed_col = scol;
                }
            }
            mr_seed_send_[static_cast<std::size_t>(r) * 2u] = tau_local;
            mr_seed_send_[static_cast<std::size_t>(r) * 2u + 1u] =
                std::bit_cast<float>(static_cast<std::int32_t>(req.vocab_offset + best_seed_col));
            mr_global_tau_[static_cast<std::size_t>(r)] = tau_local;
        }
        if (tp_degree > 1 && !use_fast_ag && req.tp_ctx)
        {
            if (req.tp_ctx->allgatherFloats(
                    mr_seed_send_.data(), mr_seed_recv_.data(), static_cast<std::size_t>(M) * 2u))
            {
                for (int r = 0; r < M; ++r)
                {
                    float gtau = neg_inf;
                    for (int p = 0; p < tp_degree; ++p)
                    {
                        gtau = std::max(
                            gtau,
                            mr_seed_recv_[static_cast<std::size_t>(p * M + r) * 2u]);
                    }
                    mr_global_tau_[static_cast<std::size_t>(r)] = gtau;
                }
            }
            else
            {
                team_ok_.store(false, std::memory_order_relaxed);
            }
        }
    }
    if (use_fast_ag)
    {
#pragma omp barrier
        if (!req.tp_ctx->allgatherFloats(
                mr_seed_send_.data(), mr_seed_recv_.data(), static_cast<std::size_t>(M) * 2u))
        {
            team_ok_.store(false, std::memory_order_relaxed);
        }
        else if (tid == 0)
        {
            for (int r = 0; r < M; ++r)
            {
                float gtau = neg_inf;
                for (int p = 0; p < tp_degree; ++p)
                {
                    gtau = std::max(
                        gtau,
                        mr_seed_recv_[static_cast<std::size_t>(p * M + r) * 2u]);
                }
                mr_global_tau_[static_cast<std::size_t>(r)] = gtau;
            }
        }
    }
#pragma omp barrier
    record_sub("verifier_lm_shadow_3_seed_ag");
    if (!team_ok_.load(std::memory_order_relaxed))
        return false;

    // Phase 4: L2-hot per-thread SIMD survivor compaction + parallel chunk-deduped exact refinement.
    if (tid < nt)
    {
        for (int r = 0; r < M; ++r)
        {
            auto &my_surv = mr_thread_survivors_[static_cast<std::size_t>(tid * kMaxMultiRows + r)];
            my_surv.clear();
            const float *ub_row = ub_base + static_cast<std::size_t>(r) * N_sz;
            const float tau = mr_global_tau_[static_cast<std::size_t>(r)];
            int col = col_begin;
#if defined(__AVX512F__)
            if (isa >= ISALevel::AVX512 && col_end - col >= 16)
            {
                const __m512 vtau = _mm512_set1_ps(tau);
                for (; col + 16 <= col_end; col += 16)
                {
                    unsigned mask = static_cast<unsigned>(
                        _mm512_cmp_ps_mask(_mm512_loadu_ps(ub_row + col), vtau, _CMP_NLT_UQ));
                    while (mask)
                    {
                        const int k = std::countr_zero(mask);
                        mask &= mask - 1u;
                        my_surv.push_back(col + k);
                    }
                }
            }
#endif
#if defined(__AVX2__)
            if (isa >= ISALevel::AVX2 && col_end - col >= 8)
            {
                const __m256 vtau = _mm256_set1_ps(tau);
                for (; col + 8 <= col_end; col += 8)
                {
                    unsigned mask = static_cast<unsigned>(_mm256_movemask_ps(
                        _mm256_cmp_ps(_mm256_loadu_ps(ub_row + col), vtau, _CMP_NLT_UQ)));
                    while (mask)
                    {
                        const int k = std::countr_zero(mask);
                        mask &= mask - 1u;
                        my_surv.push_back(col + k);
                    }
                }
            }
#endif
            for (; col < col_end; ++col)
            {
                if (!(ub_row[col] < tau))
                    my_surv.push_back(col);
            }
        }
    }
#pragma omp barrier

    const bool q8_subchunk =
        packed.codebook_id == native_quantised_formats::Q8_0.codebook_id &&
        !packed.is_superblock && !packed.is_asymmetric &&
        packed.usesSignedInt8SingleScale() &&
        isa >= ISALevel::AVX2;
    const int unit_shift = q8_subchunk ? 4 : 6;

    if (tid == 0)
    {
        mr_refine_units_.clear();
        int total_surv_all = 0;
        for (int r = 0; r < M; ++r)
        {
            int total_r = 0;
            for (int t = 0; t < nt; ++t)
                total_r += static_cast<int>(
                    mr_thread_survivors_[static_cast<std::size_t>(t * kMaxMultiRows + r)].size());
            total_surv_all += total_r;
            auto &surv_r = mr_survivors_[static_cast<std::size_t>(r)];
            auto &vals_r = mr_refined_vals_[static_cast<std::size_t>(r)];
            surv_r.resize(static_cast<std::size_t>(total_r));
            vals_r.resize(static_cast<std::size_t>(total_r));
            int off = 0;
            for (int t = 0; t < nt; ++t)
            {
                const auto &ts = mr_thread_survivors_[static_cast<std::size_t>(t * kMaxMultiRows + r)];
                if (!ts.empty())
                {
                    std::memcpy(surv_r.data() + off, ts.data(), ts.size() * sizeof(std::int32_t));
                    off += static_cast<int>(ts.size());
                }
            }
            int i = 0;
            while (i < total_r)
            {
                const int s_begin = i;
                const int first_col = surv_r[static_cast<std::size_t>(i)];
                const int key = first_col >> unit_shift;
                ++i;
                while (i < total_r && (surv_r[static_cast<std::size_t>(i)] >> unit_shift) == key)
                    ++i;
                mr_refine_units_.push_back(MultiRowRefineUnit{
                    .chunk = first_col >> 6,
                    .sub_z = q8_subchunk ? ((first_col & 63) >> 4) : -1,
                    .row = r,
                    .s_begin = s_begin,
                    .s_end = i,
                });
            }
        }
        if (track_sub)
        {
            PerfStatsCollector::addCounter(
                "mk_sub", "verifier_lm_exact_survivors", static_cast<double>(total_surv_all), "decode");
            PerfStatsCollector::addCounter(
                "mk_sub", "verifier_lm_exact_units", static_cast<double>(mr_refine_units_.size()), "decode");
        }
    }
#pragma omp barrier

    const int num_units = static_cast<int>(mr_refine_units_.size());
#pragma omp for schedule(dynamic, 1)
    for (int u = 0; u < num_units; ++u)
    {
        const auto &unit = mr_refine_units_[static_cast<std::size_t>(u)];
        alignas(64) float tmp64[64];
        evaluateExactNativeChunk(
            packed,
            mr_act_.q8.data() + static_cast<std::size_t>(unit.row) * static_cast<std::size_t>(bpr),
            unit.chunk,
            unit.sub_z,
            prepared_k_tiles_,
            isa,
            tmp64);
        const std::int32_t *s_cols = mr_survivors_[static_cast<std::size_t>(unit.row)].data();
        float *r_vals = mr_refined_vals_[static_cast<std::size_t>(unit.row)].data();
        for (int i = unit.s_begin; i < unit.s_end; ++i)
            r_vals[i] = tmp64[s_cols[i] & 63];
    }
    record_sub("verifier_lm_shadow_4_exact_refine");

    // Phase 5: Per-row exact argmax + ONE batched M*8B TP winner gather -> req.pairs_output.
    if (tid == 0)
    {
        for (int r = 0; r < M; ++r)
        {
            const auto &surv_r = mr_survivors_[static_cast<std::size_t>(r)];
            const auto &vals_r = mr_refined_vals_[static_cast<std::size_t>(r)];
            float best_val = neg_inf;
            std::int32_t best_col = -1;
            const int sr_cnt = static_cast<int>(surv_r.size());
            for (int i = 0; i < sr_cnt; ++i)
            {
                const float v = vals_r[static_cast<std::size_t>(i)];
                const std::int32_t c = surv_r[static_cast<std::size_t>(i)];
                if (best_col < 0 || v > best_val || (v == best_val && c < best_col))
                {
                    best_val = v;
                    best_col = c;
                }
            }
            mr_send_pairs_[static_cast<std::size_t>(r) * 2u] = best_val;
            mr_send_pairs_[static_cast<std::size_t>(r) * 2u + 1u] = std::bit_cast<float>(
                best_col >= 0 ? static_cast<std::int32_t>(req.vocab_offset + best_col) : std::int32_t{-1});
        }
    }

    if (tp_degree > 1 && req.tp_ctx)
    {
        if (use_fast_ag)
        {
#pragma omp barrier
            if (!req.tp_ctx->allgatherFloats(
                    mr_send_pairs_.data(), mr_recv_pairs_.data(), static_cast<std::size_t>(M) * 2u))
                team_ok_.store(false, std::memory_order_relaxed);
        }
        else if (tid == 0)
        {
            if (!req.tp_ctx->allgatherFloats(
                    mr_send_pairs_.data(), mr_recv_pairs_.data(), static_cast<std::size_t>(M) * 2u))
                team_ok_.store(false, std::memory_order_relaxed);
        }
        if (tid == 0 && team_ok_.load(std::memory_order_relaxed))
        {
            for (int r = 0; r < M; ++r)
            {
                float best_val = neg_inf;
                std::int32_t best_gid = -1;
                for (int p = 0; p < tp_degree; ++p)
                {
                    const std::size_t off = static_cast<std::size_t>(p * M + r) * 2u;
                    const float val = mr_recv_pairs_[off];
                    const std::int32_t gid = std::bit_cast<std::int32_t>(mr_recv_pairs_[off + 1u]);
                    if (gid >= 0 && gid < vocab_limit_global &&
                        (best_gid < 0 || val > best_val || (val == best_val && gid < best_gid)))
                    {
                        best_val = val;
                        best_gid = gid;
                    }
                }
                if (best_gid < 0)
                {
                    for (int p = 0; p < tp_degree; ++p)
                    {
                        const std::size_t off = static_cast<std::size_t>(p * M + r) * 2u;
                        const float sv = mr_seed_recv_[off];
                        const std::int32_t sid = std::bit_cast<std::int32_t>(mr_seed_recv_[off + 1u]);
                        if (sid >= 0 && sid < vocab_limit_global &&
                            (best_gid < 0 || sv > best_val || (sv == best_val && sid < best_gid)))
                        {
                            best_val = sv;
                            best_gid = sid;
                        }
                    }
                }
                req.pairs_output[static_cast<std::size_t>(r) * 2u] = best_val;
                req.pairs_output[static_cast<std::size_t>(r) * 2u + 1u] = std::bit_cast<float>(best_gid);
            }
        }
    }
    else if (tid == 0)
    {
        for (int r = 0; r < M; ++r)
        {
            const float val = mr_send_pairs_[static_cast<std::size_t>(r) * 2u];
            const std::int32_t gid = std::bit_cast<std::int32_t>(mr_send_pairs_[static_cast<std::size_t>(r) * 2u + 1u]);
            if (gid >= 0 && gid < vocab_limit_global)
            {
                req.pairs_output[static_cast<std::size_t>(r) * 2u] = val;
                req.pairs_output[static_cast<std::size_t>(r) * 2u + 1u] = std::bit_cast<float>(gid);
            }
            else
            {
                req.pairs_output[static_cast<std::size_t>(r) * 2u] =
                    mr_seed_send_[static_cast<std::size_t>(r) * 2u];
                req.pairs_output[static_cast<std::size_t>(r) * 2u + 1u] =
                    mr_seed_send_[static_cast<std::size_t>(r) * 2u + 1u];
            }
        }
    }
    record_sub("verifier_lm_shadow_5_gather");

#pragma omp barrier
    return team_ok_.load(std::memory_order_relaxed);
}

bool executeCPUVerifierCompactArgmaxInTeam(
    const float *local_logits,
    int live_rows,
    int vocab_local,
    int vocab_offset,
    ITPContext *tp_ctx,
    float *pairs_output,
    CPUVerifierCompactArgmaxScratch &scratch,
    std::optional<ISALevel> isa_override)
{
    constexpr int kMaxRows = CPUVerifierCompactArgmaxScratch::kMaxRows;
    constexpr int kMaxThreads = CPUVerifierCompactArgmaxScratch::kMaxThreads;
    constexpr int kMaxTP = CPUVerifierCompactArgmaxScratch::kMaxTP;
    if (!local_logits || !pairs_output || live_rows <= 0 || live_rows > kMaxRows || vocab_local <= 0)
        return false;

    const ISALevel isa = isa_override.value_or(activeISALevel());
    const int tid = omp_get_thread_num();
    const int nt = std::clamp(omp_get_num_threads(), 1, kMaxThreads);
    const int tp_degree = (tp_ctx && tp_ctx->degree() > 1) ? tp_ctx->degree() : 1;
    if (tp_degree > kMaxTP)
        return false;

    auto &s_vals = scratch.thread_vals;
    auto &s_idxs = scratch.thread_idxs;
    auto &s_send = scratch.send_pairs;
    auto &s_recv = scratch.recv_pairs;
    auto &s_ok = scratch.team_ok;

    // Partition [0, vocab_local) across threads for each row so L2/L3-hot logits scan in ~8-15 us.
    if (tid < nt)
    {
        const int col_begin = (tid * vocab_local) / nt;
        const int col_end = ((tid + 1) * vocab_local) / nt;
        for (int r = 0; r < live_rows; ++r)
        {
            float v = -std::numeric_limits<float>::infinity();
            int idx = -1;
            if (col_begin < col_end)
            {
                argmaxRangeExact(
                    local_logits + static_cast<std::size_t>(r) * static_cast<std::size_t>(vocab_local),
                    col_begin, col_end, isa, v, idx);
            }
            s_vals[static_cast<std::size_t>(tid * kMaxRows + r)] = v;
            s_idxs[static_cast<std::size_t>(tid * kMaxRows + r)] = idx;
        }
    }
#pragma omp barrier

    if (tid == 0)
    {
        s_ok.store(true, std::memory_order_relaxed);
        for (int r = 0; r < live_rows; ++r)
        {
            float best_val = -std::numeric_limits<float>::infinity();
            int best_idx = -1;
            for (int t = 0; t < nt; ++t)
            {
                const int idx = s_idxs[static_cast<std::size_t>(t * kMaxRows + r)];
                const float val = s_vals[static_cast<std::size_t>(t * kMaxRows + r)];
                if (idx >= 0 &&
                    (best_idx < 0 || val > best_val || (val == best_val && idx < best_idx)))
                {
                    best_val = val;
                    best_idx = idx;
                }
            }
            s_send[static_cast<std::size_t>(r) * 2u] = best_val;
            s_send[static_cast<std::size_t>(r) * 2u + 1u] =
                std::bit_cast<float>(static_cast<std::int32_t>(vocab_offset + std::max(0, best_idx)));
        }
    }

    const bool use_fast_ag = (tp_degree > 1 && tp_ctx && tp_ctx->hasFastInTeamShmemAllgather());
    if (tp_degree > 1 && tp_ctx)
    {
        if (use_fast_ag)
        {
#pragma omp barrier
            if (!tp_ctx->allgatherFloats(s_send.data(), s_recv.data(), static_cast<std::size_t>(live_rows) * 2u))
                s_ok.store(false, std::memory_order_relaxed);
        }
        else if (tid == 0)
        {
            if (!tp_ctx->allgatherFloats(s_send.data(), s_recv.data(), static_cast<std::size_t>(live_rows) * 2u))
                s_ok.store(false, std::memory_order_relaxed);
        }
        if (tid == 0 && s_ok.load(std::memory_order_relaxed))
        {
            for (int r = 0; r < live_rows; ++r)
            {
                float best_val = -std::numeric_limits<float>::infinity();
                std::int32_t best_gid = -1;
                for (int p = 0; p < tp_degree; ++p)
                {
                    const std::size_t off = (static_cast<std::size_t>(p * live_rows + r)) * 2u;
                    const float val = s_recv[off];
                    const std::int32_t gid = std::bit_cast<std::int32_t>(s_recv[off + 1u]);
                    if (best_gid < 0 || val > best_val || (val == best_val && gid < best_gid))
                    {
                        best_val = val;
                        best_gid = gid;
                    }
                }
                pairs_output[static_cast<std::size_t>(r) * 2u] = best_val;
                pairs_output[static_cast<std::size_t>(r) * 2u + 1u] = std::bit_cast<float>(best_gid);
            }
        }
    }
    else if (tid == 0)
    {
        std::memcpy(pairs_output, s_send.data(), static_cast<std::size_t>(live_rows) * 2u * sizeof(float));
    }

#pragma omp barrier
    return s_ok.load(std::memory_order_relaxed);
}

} // namespace llaminar2::cpu::lm_head_shadow

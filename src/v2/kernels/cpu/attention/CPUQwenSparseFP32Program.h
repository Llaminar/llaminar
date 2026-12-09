/**
 * @file CPUQwenSparseFP32Program.h
 * @brief Native QSA FP32 dot programs with their original fixed arithmetic trees.
 *
 * The QSA eight-lane fold is not the generic attention helper's pairwise fold.
 * NEON keeps two four-lane chains and explicitly spells QSA's eight-lane tree;
 * AVX2 retains eight chains and AVX512 sixteen. These synchronous arithmetic
 * leaves own no operands, allocation, decoded head or persistent coefficient
 * state. The enclosing invocation authenticates geometry, original storage and
 * the selected native ISA before any worksharing/publication. No Scalar path is
 * advertised or selected to disguise an absent native implementation.
 */
#pragma once
#include "utils/CPUFeatures.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#if LLAMINAR_COMPILED_WITH_NEON
#include "tensors/NEONFP32.h"
#elif defined(__AVX2__) || defined(__AVX512F__)
#include "tensors/X86FP32.h"
#endif

namespace llaminar2::cpu::qsa_native
{
/** @brief Admit one real native program before collective execution.
 * @param isa Original execution-selected ISA, not an inferred compiler default.
 * @throws std::invalid_argument For Scalar, foreign or uncompiled execution.
 */
inline void requireNativeProgram(ISALevel isa)
{
    if(isa==ISALevel::Scalar||!isNativeCPUExecutionISAPair(compiledCPUISALevel(),isa))
        throw std::invalid_argument("CPU Qwen sparse arithmetic requires an admitted native ISA");
}
/** @brief Reject an impossible post-admission program without crossing an OpenMP exception edge. */
[[noreturn]] inline void rejectProgram()
{
    std::fputs("CPU Qwen sparse arithmetic lost its admitted native program\n",stderr);
    std::abort();
}
#if LLAMINAR_COMPILED_WITH_NEON
/** @brief Original adjacent eight-coordinate registers; never decoded cache storage. */
struct Fragment8{float32x4_t low,high;};
/** @brief Load eight original FP32 coordinates under the enclosing borrow.
 * @param source Complete original eight-coordinate fragment.
 * @return The original words in native registers, without conversion or rebinding.
 */
[[gnu::always_inline]] inline Fragment8 load8(const float*source)noexcept
{return {vld1q_f32(source),vld1q_f32(source+4)};}
/** @brief Retain the QSA eight-chain final fold, not a generic dot reduction.
 * @param sum Eight completed original-coordinate FMA chains.
 * @return ((0+4)+(2+6))+((1+5)+(3+7)), with separate binary32 additions.
 */
[[gnu::always_inline]] inline float fold8(Fragment8 sum)noexcept
{
    const auto combined=neon_fp32::add(sum.low,sum.high);
    auto pair=vadd_f32(vget_low_f32(combined),vget_high_f32(combined));
    asm volatile("" : "+w"(pair));
    return vget_lane_f32(vpadd_f32(pair,pair),0);
}
/** @brief Apply intentional coordinatewise FMA with no hidden arithmetic tree change.
 * @param accumulator Original eight chains; @param a Original left fragment.
 * @param b Original right fragment; @return Updated native FMA chains.
 */
[[gnu::always_inline]] inline Fragment8 fma8(Fragment8 accumulator,Fragment8 a,Fragment8 b)noexcept
{return {vfmaq_f32(accumulator.low,a.low,b.low),vfmaq_f32(accumulator.high,a.high,b.high)};}
/** @return Eight original positive-zero FMA chains. */
[[gnu::always_inline]] inline Fragment8 zero8()noexcept
{return {vdupq_n_f32(0),vdupq_n_f32(0)};}
#endif
#if defined(__AVX2__)
/** @brief Original eight-coordinate x86 register fragment; never decoded head storage. */
using Fragment8=__m256;
/** @brief Load eight original FP32 coordinates under the enclosing borrow.
 * @param source Complete original eight-coordinate fragment; @return Original native words.
 */
[[gnu::always_inline]] inline Fragment8 load8(const float*source)noexcept{return _mm256_loadu_ps(source);}
/** @brief Update original eight native FMA chains without changing their reduction.
 * @param accumulator Original chains; @param a Left fragment; @param b Right fragment.
 * @return Coordinatewise intentional native FMAs.
 */
[[gnu::always_inline]] inline Fragment8 fma8(Fragment8 accumulator,Fragment8 a,Fragment8 b)noexcept{return _mm256_fmadd_ps(a,b,accumulator);}
/** @return Eight original positive-zero FMA chains. */
[[gnu::always_inline]] inline Fragment8 zero8()noexcept{return _mm256_setzero_ps();}
/** @brief Retain the existing QSA eight-lane x86 reduction without a lane scratch array.
 * @param sum Eight completed original-coordinate chains.
 * @return Existing fixed QSA butterfly, not a partition-dependent reduction.
 */
[[gnu::always_inline]] inline float fold8(__m256 sum)noexcept
{
    const auto combined=_mm_add_ps(_mm256_castps256_ps128(sum),_mm256_extractf128_ps(sum,1));
    const auto pairs=_mm_add_ps(combined,_mm_movehl_ps(combined,combined));
    return _mm_cvtss_f32(_mm_add_ss(pairs,_mm_shuffle_ps(pairs,pairs,_MM_SHUFFLE(1,1,1,1))));
}
#endif
#if defined(__AVX512F__)
/** @brief Retain the original sixteen-chain QSA butterfly, without FP32 lane storage.
 * @param sum Sixteen completed original FMA chains; @return Existing QSA scalar dot.
 */
[[gnu::always_inline]] inline float fold16(__m512 sum)noexcept
{
    return fold8(x86_fp32::persistRounded(_mm256_add_ps(_mm512_castps512_ps256(sum),_mm512_extractf32x8_ps(sum,1))));
}
#endif

/** @brief Dot original FP32 indexer/rotation vectors under the exact admitted native program.
 * @tparam Dimensions Original QSA width128 or256, never a padded/cache allocation size.
 * @param a Complete original left row; @param b Complete original right row.
 * @param isa Previously admitted native ISA; @return Fixed per-program dot result.
 * @details The caller validates complete synchronous input extents before the
 * collective; no exception, decoded bank or whole-operation scalar replay runs
 * inside this leaf. Grouping and worker ownership never enter its reduction.
 */
template<std::size_t Dimensions>
[[gnu::always_inline]] inline float dot(const float*a,const float*b,ISALevel isa)noexcept
{
    static_assert(Dimensions==128||Dimensions==256);
    switch(isa)
    {
#if LLAMINAR_COMPILED_WITH_NEON
    case ISALevel::NEON:case ISALevel::NEONDotProd:
    {
        auto sum=zero8();
        for(std::size_t coordinate=0;coordinate<Dimensions;coordinate+=8)
            sum=fma8(sum,load8(a+coordinate),load8(b+coordinate));
        return fold8(sum);
    }
#endif
#if defined(__AVX2__)
    case ISALevel::AVX2:
    {
        auto sum=_mm256_setzero_ps();
        for(std::size_t coordinate=0;coordinate<Dimensions;coordinate+=8)
            sum=_mm256_fmadd_ps(_mm256_loadu_ps(a+coordinate),_mm256_loadu_ps(b+coordinate),sum);
        return fold8(sum);
    }
#endif
#if defined(__AVX512F__)
    case ISALevel::AVX512:
    {
        auto sum=_mm512_setzero_ps();
        for(std::size_t coordinate=0;coordinate<Dimensions;coordinate+=16)
            sum=_mm512_fmadd_ps(_mm512_loadu_ps(a+coordinate),_mm512_loadu_ps(b+coordinate),sum);
        return fold16(sum);
    }
#endif
    default:rejectProgram();
    }
}

/** @brief Outward-rounded FP32 enclosure `[lo, hi]` for a CPU native 4-head indexer score. */
struct IndexerScoreEnclosure
{
    float lo = 0.0f; ///< Guaranteed lower bound `<= actual CPU scorePools output`.
    float hi = std::numeric_limits<float>::infinity(); ///< Guaranteed upper bound `>= actual CPU scorePools output`.
};

/**
 * @brief Exact binary32 FMA+reduction tree depth of CPU native `dot<128>(..., isa)`.
 * @details AVX-512 uses 8 sequential 16-lane FMAs + 4 butterfly additions (depth 12);
 * AVX2 and NEON use 16 sequential 8-lane FMAs + 3 butterfly additions (depth 19).
 */
constexpr int fp32IndexerDotDepth(ISALevel isa) noexcept
{
    switch (isa)
    {
    case ISALevel::AVX512: return 12;
    case ISALevel::AVX2:
    case ISALevel::NEON:
    case ISALevel::NEONDotProd: return 19;
    default: return 0;
    }
}

/**
 * @brief Total binary32 rounding depth of CPU `scorePools` (dot + ReLU + 4-head sum + scale).
 * @details Matches `QSACertifiedQuantizedIndex.lean` (`qfn_qsa_optimizations.md` §2):
 * AVX-512 requires depth 17 and 8-chain AVX2/NEON requires depth 24. Using GPU's
 * warp-shuffle depth-14 allowance on CPU is unsound and can cause sub-ULP tie reversals.
 */
constexpr int fp32IndexerTotalDepth(ISALevel isa) noexcept
{
    switch (isa)
    {
    case ISALevel::AVX512: return 17;
    case ISALevel::AVX2:
    case ISALevel::NEON:
    case ISALevel::NEONDotProd: return 24;
    default: return 0;
    }
}

/**
 * @brief Outward-rounded binary32 Higham rounding factor `gamma_n >= n*u / (1 - n*u)` (`u = 2^-24`).
 * @param depth Positive reduction/accumulation depth `n` (must satisfy `n * 2^-24 < 0.5`).
 * @return Finite FP32 upper bound strictly `>= n*u / (1 - n*u)` over the reals.
 */
inline float fp32OutwardGamma(int depth) noexcept
{
    if (depth <= 0)
        return 0.0f;
    constexpr double kUnitRoundoff = 0x1.0p-24;
    const double nu = static_cast<double>(depth) * kUnitRoundoff;
    if (nu >= 0.5)
        return std::numeric_limits<float>::infinity();
    const double exact_hi = (nu / (1.0 - nu)) * (1.0 + 0x1.0p-50);
    float f = static_cast<float>(exact_hi);
    if (static_cast<double>(f) < exact_hi)
        f = std::nextafter(f, std::numeric_limits<float>::infinity());
    return f;
}

/**
 * @brief Compute a sound outward FP32 enclosure `[lo, hi]` for CPU native `scorePools`.
 * @param head_centers Real-valued dot-product centers `c_h` for `h in [0, 4)`.
 * @param head_radii Nonnegative perturbation radii `r_h >= |q_h.k - c_h|` (0 for exact FP32 dots).
 * @param head_abs_mass Nonnegative absolute-product bounds `A_h >= sum_{j=0..127} |q_{h,j}|*|k_j|`.
 * @param isa Admitted native CPU ISA (selects exact AVX-512 depth 17 or AVX2/NEON depth 24).
 * @return Outward-rounded `[lo, hi]` such that `lo <= fl(scorePools(q, k, isa)) <= hi` always holds,
 *         preventing L47 sub-ULP tie reversals from under-padded depth-14 GPU bounds.
 */
inline IndexerScoreEnclosure encloseIndexerScore(
    const float head_centers[4],
    const float head_radii[4],
    const float head_abs_mass[4],
    ISALevel isa) noexcept
{
    const int total_depth = fp32IndexerTotalDepth(isa);
    if (total_depth <= 0)
        return {0.0f, std::numeric_limits<float>::infinity()};

    constexpr double kInvSqrt128Word = static_cast<double>(0.08838834764831844055f); // 0x3db504f3
    constexpr double kUnitRoundoff = 0x1.0p-24;
    constexpr double kSubnormalPad = 4.0 * static_cast<double>(std::numeric_limits<float>::min());
    const double nu = static_cast<double>(total_depth) * kUnitRoundoff;
    const double gamma = (nu / (1.0 - nu)) * (1.0 + 0x1.0p-50);

    double sum_lo = 0.0;
    double sum_hi = 0.0;
    double sum_abs_mass = 0.0;
    for (int h = 0; h < 4; ++h)
    {
        const double c = static_cast<double>(head_centers[h]);
        const double r = static_cast<double>(head_radii[h]);
        const double a = static_cast<double>(head_abs_mass[h]);
        if (!std::isfinite(c) || !std::isfinite(r) || r < 0.0 || !std::isfinite(a) || a < 0.0)
            return {0.0f, std::numeric_limits<float>::infinity()};
        sum_lo += std::max(0.0, c - r);
        sum_hi += std::max(0.0, c + r);
        sum_abs_mass += a;
    }

    // Account for per-head dot FMA+fold depth, 3 sequential head additions,
    // and final FP32 scale rounding (relative error <= u) in exact double before outward FP32 rounding.
    const double fp_err = gamma * sum_abs_mass + kSubnormalPad;
    const double scaled_lo = std::max(0.0, (sum_lo - fp_err) * kInvSqrt128Word * (1.0 - 2.0 * kUnitRoundoff));
    const double scaled_hi = (sum_hi + fp_err) * kInvSqrt128Word * (1.0 + 2.0 * kUnitRoundoff) + kSubnormalPad;
    if (!std::isfinite(scaled_lo) || !std::isfinite(scaled_hi))
        return {0.0f, std::numeric_limits<float>::infinity()};

    float lo = static_cast<float>(scaled_lo);
    if (static_cast<double>(lo) > scaled_lo && lo > 0.0f)
        lo = std::nextafter(lo, 0.0f);
    if (lo < 0.0f)
        lo = 0.0f;

    float hi = static_cast<float>(scaled_hi);
    if (static_cast<double>(hi) < scaled_hi)
        hi = std::nextafter(hi, std::numeric_limits<float>::infinity());
    if (!std::isfinite(hi))
        return {0.0f, std::numeric_limits<float>::infinity()};
    if (hi < lo)
        hi = lo;
    return {lo, hi};
}
} // namespace llaminar2::cpu::qsa_native

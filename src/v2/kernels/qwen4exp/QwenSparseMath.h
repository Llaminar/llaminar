/**
 * @file QwenSparseMath.h
 * @brief Shared exact representation boundaries for Qwen sparse indexer kernels.
 *
 * Arithmetic between casts is FP32. FP16/BF16 round to nearest even at pooling,
 * RMSNorm output, rotary operands, and rotary output, matching the independent
 * Transformers 28034545c35a reference rather than treating FP32 storage as an
 * implicit precision policy. Host analytic factors execute the two declared
 * public float elementary functions separately: some libm paired routines have
 * different last bits, so their compiler substitution is not numerically neutral.
 * There is no backend-owned persistent state here.
 */
#pragma once
#include "QwenSparseAttention.h"
#include "tensors/BlockStructures.h"
#include <cstdint>
#include <cstring>
#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define QWEN_SPARSE_HD __host__ __device__ __forceinline__
#else
#define QWEN_SPARSE_HD inline
#endif

#if defined(__CUDACC__) && !defined(__HIPCC__)
// Direct libdevice entrypoints retain faithful argument reduction even when
// the production CUDA target enables --use_fast_math. Ordinary core RoPE keeps
// its own canonical fast arithmetic; only the HF indexer selects these calls.
extern "C" __device__ float __nv_cosf(float);
extern "C" __device__ float __nv_sinf(float);
#endif

namespace llaminar2::qwen4exp::detail
{
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
/** @brief Execute the declared distinct host cosf/sinf operations with one unchanged FP32 angle.
 * @param angle Original completed FP32 angle; @param cosine Public cosf result.
 * @param sine Public sinf result.
 * @details The second argument is an opaque identity dependent on the completed
 * cosine. After inlining the compiler cannot merge different argument values
 * into a paired libm call. This emits no instruction, memory fence or FP-mode
 * change, and does not replace either public elementary function with an
 * approximation or a private platform ABI. Device policies remain separate.
 */
[[gnu::always_inline]] inline void hostSeparateSinCos(float angle,float&cosine,float&sine)noexcept
{
    cosine=::cosf(angle);
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    asm volatile("" : "+w"(angle) : "w"(cosine));
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    asm volatile("" : "+x"(angle) : "x"(cosine));
#else
#error "QSA host elementary-function boundaries require a native AArch64 or x86-64 GNU-compatible register ABI"
#endif
    sine=::sinf(angle);
}
#endif
/** @brief Resolve original FP32 rotary factors under the declared source-specific program.
 * @param source Admitted table, HF analytic, or ordinary-engine source.
 * @param cosine Original cosine plane for the table source; @param sine Original sine plane.
 * @param position Absolute original position; @param pair Original split-half pair index.
 * @param rotaryDim Original even rotary prefix width; @param theta Original analytic base.
 * @param c Produced FP32 cosine; @param s Produced FP32 sine.
 * @param inverseFrequencies Original setup-owned HF reciprocal-power invariants, when supplied.
 * @param negativeLogTheta Original setup-owned exponent scalar for the ordinary-engine source.
 * @details Device HF/engine calls retain their distinct declared intrinsics.
 * Host calls retain the public cosf/sinf pair as two operations, independent of
 * the compiler's libm combining decisions. This owns no coefficient storage.
 */
QWEN_SPARSE_HD void rotaryFactors(QwenSparseRotarySource source,const float *cosine,const float *sine,
    int position,int pair,int rotaryDim,float theta,float &c,float &s,
    const float *inverseFrequencies=nullptr,float negativeLogTheta=0.0f)
{
    if(source==QwenSparseRotarySource::TablePlanes) {
        const auto index=std::size_t(position)*(rotaryDim/2)+pair;
        c=cosine[index];s=sine[index];
    } else {
        // HF forms FP32 inverse frequencies first, then FP32 position products.
        const float exponent=float(2*pair)/float(rotaryDim);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        // Every device power source carries setup-baked invariants. The native
        // core permits only tables or the ordinary engine's exponential source;
        // retaining a dead powf branch here needlessly raises all codec VGPRs.
        const float frequency=source==QwenSparseRotarySource::CanonicalEngineTheta ? ::expf(negativeLogTheta*exponent) : inverseFrequencies[pair];
#else
        const float frequency=source==QwenSparseRotarySource::CanonicalEngineTheta ? ::expf(negativeLogTheta*exponent) :
            inverseFrequencies ? inverseFrequencies[pair] : 1.0f/::powf(theta,exponent);
#endif
        const float angle=float(position)*frequency;
#if defined(__CUDA_ARCH__)
        if(source==QwenSparseRotarySource::AnalyticTheta) { c=::__nv_cosf(angle);s=::__nv_sinf(angle); }
        else { ::__sincosf(angle,&s,&c); } // Exact ordinary CUDA RoPE intrinsic policy.
#elif defined(__HIP_DEVICE_COMPILE__)
        if(source==QwenSparseRotarySource::CanonicalEngineTheta) { c=::__cosf(angle);s=::__sinf(angle); }
        else { c=::cosf(angle);s=::sinf(angle); }
#else
        hostSeparateSinCos(angle,c,s);
#endif
    }
}
/** @brief Canonical TQ key estimator and reconstructed value use different radial scales. */
enum class BankRole : std::uint8_t { Key, Value };
/** @brief Recover the IEEE bit pattern without pointer aliasing. */
QWEN_SPARSE_HD std::uint32_t floatBits(float value)
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __float_as_uint(value);
#else
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
#endif
}
/** @brief Recover an IEEE float from its bit pattern without pointer aliasing. */
QWEN_SPARSE_HD float bitsFloat(std::uint32_t bits)
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(bits);
#else
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
#endif
}
/** @brief Decode one IEEE FP16 value, including subnormals. */
QWEN_SPARSE_HD float decodeHalf(std::uint16_t value)
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __half2float(__ushort_as_half(value));
#else
    const std::uint32_t sign = (std::uint32_t(value) & 0x8000u) << 16;
    std::uint32_t fraction = value & 1023u;
    int exponent = (value >> 10) & 31;
    if (exponent == 0)
    {
        if (fraction == 0) return bitsFloat(sign);
        exponent = -14;
        while ((fraction & 1024u) == 0) { fraction <<= 1; --exponent; }
        return bitsFloat(sign | (std::uint32_t(exponent + 127) << 23) | ((fraction & 1023u) << 13));
    }
    if (exponent == 31) return bitsFloat(sign | 0x7f800000u | (fraction << 13));
    return bitsFloat(sign | (std::uint32_t(exponent + 112) << 23) | (fraction << 13));
#endif
}
/** @brief Encode FP16 with ties-to-even; preserve signed zero and non-finite classes. */
QWEN_SPARSE_HD std::uint16_t encodeHalf(float value)
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __half_as_ushort(__float2half_rn(value));
#else
    const std::uint32_t bits = floatBits(value);
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const std::uint32_t magnitude = bits & 0x7fffffffu;
    if (magnitude >= 0x7f800000u)
        return std::uint16_t(sign | 0x7c00u | (magnitude > 0x7f800000u ? 0x0200u : 0u));
    const int exponent = int(magnitude >> 23) - 127;
    if (exponent > 15) return std::uint16_t(sign | 0x7c00u);
    if (exponent < -25) return std::uint16_t(sign);
    if (exponent < -14)
    {
        const std::uint32_t mantissa = (magnitude & 0x7fffffu) | 0x800000u;
        const int shift = -exponent - 1;
        const std::uint32_t rounded = (mantissa + ((1u << (shift - 1)) - 1u) + ((mantissa >> shift) & 1u)) >> shift;
        return std::uint16_t(sign | rounded);
    }
    const std::uint32_t rounded = magnitude + 0xfffu + ((magnitude >> 13) & 1u);
    return std::uint16_t(sign | ((rounded - 0x38000000u) >> 13));
#endif
}
/** @brief Round one FP32 container value at an explicit reference cast boundary. */
QWEN_SPARSE_HD float roundRepresentation(float value, QwenSparseScalar representation)
{
    if (representation == QwenSparseScalar::FP16) return decodeHalf(encodeHalf(value));
    if (representation == QwenSparseScalar::BF16)
    {
        std::uint32_t bits = floatBits(value);
        if ((bits & 0x7fffffffu) > 0x7f800000u) return bitsFloat((bits & 0xffff0000u) | 0x00400000u);
        bits += 0x7fffu + ((bits >> 16) & 1u);
        return bitsFloat(bits & 0xffff0000u);
    }
    return value;
}
/** @brief Read exactly one native coordinate from a selected cache head. */
QWEN_SPARSE_HD float readNative(const void *base, std::size_t offset, int coordinate,
                                QwenSparseScalar representation)
{
    const auto *bytes = static_cast<const unsigned char *>(base) + offset;
    if (representation == QwenSparseScalar::FP32)
        return reinterpret_cast<const float *>(bytes)[coordinate];
    const auto bits = reinterpret_cast<const std::uint16_t *>(bytes)[coordinate];
    return representation == QwenSparseScalar::FP16 ? decodeHalf(bits) : bitsFloat(std::uint32_t(bits) << 16);
}
/** @brief Whether one cache bank uses a rotated TurboQuant coordinate basis. */
QWEN_SPARSE_HD bool isRotated(const QwenSparseNativeBank &bank)
{
    return bank.codec == TensorType::TQ4 || bank.codec == TensorType::TQ8;
}
/** @brief Native scalar policy for an authenticated floating bank. */
QWEN_SPARSE_HD QwenSparseScalar scalarRepresentation(const QwenSparseNativeBank &bank)
{
    return bank.codec == TensorType::FP16 ? QwenSparseScalar::FP16 :
           bank.codec == TensorType::BF16 ? QwenSparseScalar::BF16 : QwenSparseScalar::FP32;
}
/**
 * @brief Decode exactly one selected coordinate in the bank's native basis.
 *
 * TurboQuant values remain rotated until the final weighted sum is transformed
 * once. AQ8 uses its canonical signed-square multiplication order before adding
 * the sole immutable request-local anchor. No cache-wide materialization exists.
 */
QWEN_SPARSE_HD float readBank(const QwenSparseNativeBank &bank, int physical_token, int head, int coordinate,
                             BankRole role = BankRole::Value)
{
    const std::size_t offset = std::size_t(physical_token) * bank.token_stride_bytes + std::size_t(head) * bank.head_stride_bytes;
    const auto *bytes = static_cast<const unsigned char *>(bank.data) + offset;
    if (bank.codec == TensorType::FP32 || bank.codec == TensorType::FP16 || bank.codec == TensorType::BF16)
        return readNative(bank.data, offset, coordinate, scalarRepresentation(bank));
    if (bank.codec == TensorType::Q8_1)
    {
        const auto &block = reinterpret_cast<const Q8_1Block *>(bytes)[coordinate / 32];
        return decodeHalf(block.d) * float(block.qs[coordinate % 32]);
    }
    if (bank.codec == TensorType::Q16_1)
    {
        const int block_size = bank.q16_block_size;
        const auto *block = bytes + std::size_t(coordinate / block_size) * (8 + block_size * 2);
        return *reinterpret_cast<const float *>(block) * float(reinterpret_cast<const std::int16_t *>(block + 8)[coordinate % block_size]);
    }
    if (bank.codec == TensorType::AQ8)
    {
        const auto &block = *reinterpret_cast<const AttentionKeyQ8Block<256> *>(bytes);
        const float code = float(block.codes[coordinate]);
        const float magnitude = code < 0.0f ? -code : code;
        const float residual = (block.quadratic_scale * code) * magnitude;
        return residual + bank.anchor[head * 256 + coordinate];
    }
    if (bank.codec == TensorType::TQ8)
    {
        const auto &block = *reinterpret_cast<const TQ8Block<256> *>(bytes);
        const float radius = role == BankRole::Key ? block.norm : block.reconstruction_norm;
        return block.norm < 1e-30f ? 0.0f : bank.centroids[block.indices[coordinate]] * (radius * 0.0625f);
    }
    // Static admission validates TQ4 as the remaining native codec.
    const auto &block = *reinterpret_cast<const TQ4Block<256> *>(bytes);
    if (block.norm < 1e-30f) return 0.0f;
    const int bit = coordinate * 3, byte = bit / 8, shift = bit % 8;
    unsigned low = unsigned(block.mse_indices[byte]) >> shift;
    if (shift > 5) low |= unsigned(block.mse_indices[byte + 1]) << (8 - shift);
    const unsigned high = (unsigned(block.high_bits[coordinate / 8]) >> (coordinate % 8)) & 1u;
    const float radius = role == BankRole::Key ? block.norm : block.reconstruction_norm;
    return bank.centroids[(low & 7u) | (high << 3)] * (radius * 0.0625f);
}
/** @brief Authenticate and resolve the sole physical-ring mapping for a row. */
QWEN_SPARSE_HD bool resolveMapping(const QwenSparseKV &kv, const QwenSparseReplay &r,
                                  int row, int token_capacity, int &origin, int &capacity)
{
    origin = capacity = 0;
    if (kv.addressing == QwenSparseKVAddressing::FixedLogicalView)
    {
        origin = kv.logical_view.logical_row_origin;
        capacity = kv.logical_view.physical_row_capacity;
    }
    else if (kv.addressing == QwenSparseKVAddressing::RowParameters)
    {
        const auto &params = kv.row_parameters[row];
        if (params.kv_len != r.prefix_tokens + row + 1 ||
            params.position_offset != r.position_origin + r.prefix_tokens + row) return false;
        origin = params.ring_row_origin;
        capacity = params.ring_row_capacity;
    }
    return capacity == 0 ? origin == 0 :
        capacity > 0 && capacity <= token_capacity && origin >= 0 && origin < capacity && r.prefix_tokens + row + 1 <= capacity;
}
/** @brief Translate one validated selected logical index into the authoritative ring. */
QWEN_SPARSE_HD int physicalRow(int logical, int origin, int capacity)
{
    if (capacity == 0) return logical;
    const auto sum = static_cast<std::uint32_t>(origin) + static_cast<std::uint32_t>(logical);
    return int(sum >= static_cast<std::uint32_t>(capacity) ? sum - static_cast<std::uint32_t>(capacity) : sum);
}
/** @brief Read a selected key and, only for declared floating pre-RoPE storage, rotate it. */
QWEN_SPARSE_HD float readKey(const QwenSparseKV &kv, int physical, int logical, int head,
                             int coordinate, int position_origin)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
    const float value = readBank(kv.keys, physical, head, coordinate, BankRole::Key);
    if (kv.key_policy.encoding == attention::AttentionKeyCacheEncoding::PostRotary || coordinate >= kv.key_rotary_dim)
        return value;
    const int half = kv.key_rotary_dim / 2;
    const int partner = coordinate < half ? coordinate + half : coordinate - half;
    float other = readBank(kv.keys, physical, head, partner, BankRole::Key);
    if (coordinate < half) other = -other;
    const auto representation = scalarRepresentation(kv.keys);
    float cosine,sine;
    rotaryFactors(kv.key_rotary_source,kv.key_cosine,kv.key_sine,position_origin+logical,coordinate%half,
        kv.key_rotary_dim,kv.key_policy.rope_theta,cosine,sine,nullptr,kv.key_negative_log_theta);
    const float c = roundRepresentation(cosine, representation);
    const float s = roundRepresentation(sine, representation);
    return roundRepresentation(roundRepresentation(value * c, representation) + roundRepresentation(other * s, representation), representation);
}
/** @brief Bind the immutable codec in the compiled native inner loop. */
template<TensorType Codec,BankRole Role=BankRole::Value>
QWEN_SPARSE_HD float readBankAs(const QwenSparseNativeBank &bank, int physical, int head, int coordinate)
{
    auto native = bank;
    native.codec = Codec;
    return readBank(native, physical, head, coordinate,Role);
}
/** @brief Bind the immutable key codec before selected-only optional RoPE. */
template<TensorType Codec>
QWEN_SPARSE_HD float readKeyAs(const QwenSparseKV &kv, int physical, int logical, int head,
                               int coordinate, int position_origin)
{
    auto native = kv;
    native.keys.codec = Codec;
    return readKey(native, physical, logical, head, coordinate, position_origin);
}

/**
 * @brief Running-anchor FP16 weight conversion modes for certified cold-tile skipping.
 * @note ONLY valid on running-anchor attention loops where `expf(z - runningMax)` is
 * evaluated at the running anchor before FP16 conversion. NEVER apply whole-tile gap
 * cutoffs to tile-local-max FA2 (disproved: `-41` yields normal `0x1ee6a405`).
 */
enum class RunningAnchorFP16Mode : std::uint8_t
{
    GradualUnscaled,   ///< IEEE FP16 RN-even gradual underflow: `gap <= -17.33f` (`< -25 ln 2`).
    GradualClassic2m7, ///< Classic `2^-7`-scaled FP16 packing: `gap <= -12.48f` (`< -18 ln 2`).
    PostRoundFTZ       ///< Flush FP16 subnormals after RN: `gap < -9.71f` (`< ln(2^-14 - 2^-25)`; NEVER `-14 ln 2`).
};

/** @brief Certified exact skip decision for one cold tile on a running-anchor loop. */
enum class RunningAnchorTileSkip : std::uint8_t
{
    None,     ///< Execute both FP32 denominator accumulation and PV.
    SkipPV,   ///< All FP16 P weights are certified 0; still accumulate FP32 denominator, skip V/PV.
    SkipFull  ///< Both FP16 P weights == 0 AND n<=64 FP32 mass is absorbed into L>=1; skip Z and PV.
};

/// Conservative gap threshold `< -31 ln 2 = -21.48756` (2x cushion for n<=64, 1 exp + 6 sum levels).
inline constexpr float kRunningAnchorFullSkipGapN64 = -21.5f;
/// Conservative gap threshold `< -25 ln 2 = -17.32868` for unscaled gradual FP16 RN-even underflow.
inline constexpr float kRunningAnchorPvSkipGradualGap = -17.33f;
/// Conservative gap threshold `< -18 ln 2 = -12.47665` for classic `2^-7`-scaled FP16 packing.
inline constexpr float kRunningAnchorPvSkipClassicGap = -12.48f;
/// Conservative strict gap threshold `< ln(2^-14 - 2^-25) = -9.70455` for post-RN FP16 FTZ (rejects `-9.7042 -> 0x0400`).
inline constexpr float kRunningAnchorPvSkipPostRoundFtzGap = -9.71f;

/** @brief Host/device-portable finiteness predicate (works on GCC, Clang, HIP, and CUDA). */
QWEN_SPARSE_HD bool qsaIsFinite(float x)
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return ::isfinite(x);
#else
    return std::isfinite(x);
#endif
}
QWEN_SPARSE_HD bool qsaIsFinite(double x)
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return ::isfinite(x);
#else
    return std::isfinite(x);
#endif
}

/**
 * @brief Classify one tile on a running-anchor loop using formally proven IEEE-754 thresholds.
 * @param tileMax Maximum logit in this tile.
 * @param runningMax Current finite running anchor `m_old`.
 * @param runningDenominator Current finite FP32 denominator `L` (must be `>= 1.0f` for absorption).
 * @param tileTokens Number of valid tokens in this tile (`1..64`).
 * @param mode Exact FP16 conversion/scaling/FTZ mode of the running-anchor kernel.
 * @return Certified `None`, `SkipPV`, or `SkipFull` decision (0 differing bits).
 */
QWEN_SPARSE_HD RunningAnchorTileSkip classifyRunningAnchorTileSkip(
    float tileMax, float runningMax, float runningDenominator, int tileTokens, RunningAnchorFP16Mode mode)
{
    if (!qsaIsFinite(tileMax) || !qsaIsFinite(runningMax) || !qsaIsFinite(runningDenominator) ||
        runningDenominator < 1.0f || tileTokens <= 0 || tileTokens > 64)
        return RunningAnchorTileSkip::None;
    const float gap = tileMax - runningMax;
    if (gap <= kRunningAnchorFullSkipGapN64)
        return RunningAnchorTileSkip::SkipFull;
    switch (mode)
    {
    case RunningAnchorFP16Mode::GradualUnscaled:
        return gap <= kRunningAnchorPvSkipGradualGap ? RunningAnchorTileSkip::SkipPV : RunningAnchorTileSkip::None;
    case RunningAnchorFP16Mode::GradualClassic2m7:
        return gap <= kRunningAnchorPvSkipClassicGap ? RunningAnchorTileSkip::SkipPV : RunningAnchorTileSkip::None;
    case RunningAnchorFP16Mode::PostRoundFTZ:
        // -9.71f is strictly below the exact FTZ threshold ln(2^-14 - 2^-25) = -9.70455.
        return gap <= kRunningAnchorPvSkipPostRoundFtzGap ? RunningAnchorTileSkip::SkipPV : RunningAnchorTileSkip::None;
    }
    return RunningAnchorTileSkip::None;
}

/** @brief Encode BF16 with IEEE round-to-nearest-even; preserves signed zero and nonfinite classes. */
QWEN_SPARSE_HD std::uint16_t encodeBF16(float value)
{
    std::uint32_t bits = floatBits(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u)
        return static_cast<std::uint16_t>(((bits & 0xffff0000u) | 0x00400000u) >> 16);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<std::uint16_t>(bits >> 16);
}

/** @brief Decode one IEEE BF16 bit pattern to FP32. */
QWEN_SPARSE_HD float decodeBF16(std::uint16_t bits)
{
    return bitsFloat(static_cast<std::uint32_t>(bits) << 16);
}

/** @brief Exact distance from @p x to the nearer BF16 rounding midpoint (0 if nonfinite or on midpoint). */
QWEN_SPARSE_HD double openCellMarginBF16(float x)
{
    if (!qsaIsFinite(x)) return 0.0;
    const std::uint16_t b = encodeBF16(x);
    if ((b & 0x7fffu) >= 0x7f80u) return 0.0;
    // Order-preserving signed integer index for finite BF16 values (mapping -0 and +0 to 0).
    auto toOrdered = [](std::uint16_t u) -> std::int32_t {
        if ((u & 0x7fffu) == 0u) return 0;
        return (u & 0x8000u) ? -static_cast<std::int32_t>(u & 0x7fffu) : static_cast<std::int32_t>(u);
    };
    auto fromOrdered = [](std::int32_t o) -> std::uint16_t {
        if (o == 0) return 0u;
        return o < 0 ? static_cast<std::uint16_t>(0x8000u | static_cast<std::uint16_t>(-o))
                     : static_cast<std::uint16_t>(o);
    };
    const std::int32_t ord = toOrdered(b);
    if (ord <= -0x7f7f || ord >= 0x7f7f) return 0.0;
    const double c = static_cast<double>(decodeBF16(b));
    const double lo = static_cast<double>(decodeBF16(fromOrdered(ord - 1)));
    const double hi = static_cast<double>(decodeBF16(fromOrdered(ord + 1)));
    const double loMid = 0.5 * (lo + c);
    const double hiMid = 0.5 * (c + hi);
    const double xd = static_cast<double>(x);
    if (xd <= loMid || xd >= hiMid) return 0.0;
    const double dl = xd - loMid, dh = hiMid - xd;
    return dl < dh ? dl : dh;
}

/** @brief Exact distance from @p x to the nearer FP16 rounding midpoint (0 if nonfinite or on midpoint). */
QWEN_SPARSE_HD double openCellMarginFP16(float x)
{
    if (!qsaIsFinite(x)) return 0.0;
    const std::uint16_t h = encodeHalf(x);
    if ((h & 0x7fffu) >= 0x7c00u) return 0.0;
    auto toOrdered = [](std::uint16_t u) -> std::int32_t {
        if ((u & 0x7fffu) == 0u) return 0;
        return (u & 0x8000u) ? -static_cast<std::int32_t>(u & 0x7fffu) : static_cast<std::int32_t>(u);
    };
    auto fromOrdered = [](std::int32_t o) -> std::uint16_t {
        if (o == 0) return 0u;
        return o < 0 ? static_cast<std::uint16_t>(0x8000u | static_cast<std::uint16_t>(-o))
                     : static_cast<std::uint16_t>(o);
    };
    const std::int32_t ord = toOrdered(h);
    if (ord <= -0x7bff || ord >= 0x7bff) return 0.0;
    const double c = static_cast<double>(decodeHalf(h));
    const double lo = static_cast<double>(decodeHalf(fromOrdered(ord - 1)));
    const double hi = static_cast<double>(decodeHalf(fromOrdered(ord + 1)));
    const double loMid = 0.5 * (lo + c);
    const double hiMid = 0.5 * (c + hi);
    const double xd = static_cast<double>(x);
    if (xd <= loMid || xd >= hiMid) return 0.0;
    const double dl = xd - loMid, dh = hiMid - xd;
    return dl < dh ? dl : dh;
}

/**
 * @brief Contractive-gate (`1/4`-Lipschitz) joint multi-tile omission error radius.
 * @details For fixed gate `g`, retained mass `Z_R > 0`, omitted mass upper bound `W >= 0`,
 * and centered deviation bound `M_d >= 0`, returns `sigma(g) * (W / (Z_R + W)) * M_d`.
 */
QWEN_SPARSE_HD double gatedMultiTileOmissionRadius(
    double gate, double retainedDenom, double omittedMassUpper, double maxAbsDev)
{
    if (!qsaIsFinite(gate) || !qsaIsFinite(retainedDenom) || !qsaIsFinite(omittedMassUpper) || !qsaIsFinite(maxAbsDev) ||
        retainedDenom <= 0.0 || omittedMassUpper < 0.0 || maxAbsDev < 0.0)
        return static_cast<double>(INFINITY);
    const double sigma = 1.0 / (1.0 + ::exp(-gate));
    return sigma * (omittedMassUpper / (retainedDenom + omittedMassUpper)) * maxAbsDev;
}

/**
 * @brief Dual open rounding-cell certificate for a 32-coordinate SingleQ8 output group.
 * @details Preserves BOTH (1) the exact 32-bit FP32 scale word `amax * (1.0f / 127.0f)`
 * AND (2) all 32 signed int8 codes `clamp(rintf(x[i] * (127.0f / amax)), -127, 127)`
 * across every coordinate perturbation `|x'[i] - x[i]| <= delta[i]`.
 * Never assumes an FP32 cell implies a SingleQ8 cell.
 */
QWEN_SPARSE_HD bool certifySingleQ8Group32(const float x[32], const float delta[32])
{
    double amax = 0.0;
    double amaxLoD = 0.0;
    double amaxHiD = 0.0;
    for (int i = 0; i < 32; ++i)
    {
        if (!qsaIsFinite(x[i]) || !qsaIsFinite(delta[i]) || delta[i] < 0.0f) return false;
        const double ax = ::fabs(static_cast<double>(x[i]));
        const double d = static_cast<double>(delta[i]);
        if (ax > amax) amax = ax;
        const double lo_i = ax > d ? (ax - d) : 0.0;
        const double hi_i = ax + d;
        if (lo_i > amaxLoD) amaxLoD = lo_i;
        if (hi_i > amaxHiD) amaxHiD = hi_i;
    }
    if (amax == 0.0) return amaxHiD == 0.0;
    if (amaxLoD <= 0.0 || !qsaIsFinite(amaxHiD)) return false;

    const float amaxF = static_cast<float>(amax);
    // Certificate 1: 32-bit FP32 scale word invariance (`amax * (1.0f / 127.0f)`).
    // Check that the real interval `[amaxLoD, amaxHiD]` maps every real `amax'` (after FP32
    // rounding of the gated coordinate) to the identical 32-bit FP32 scale word.
    constexpr float kInv127 = 1.0f / 127.0f;
    const std::uint32_t refScaleBits = floatBits(amaxF * kInv127);
    const float amaxLoF = static_cast<float>(amaxLoD);
    const float amaxHiF = static_cast<float>(amaxHiD);
    if (amaxLoF <= 0.0f || !qsaIsFinite(amaxHiF)) return false;
    // Strict interior guard against exact FP32 rounding midpoints at the scale word boundary.
    const double loScaleReal = amaxLoD * static_cast<double>(kInv127);
    const double hiScaleReal = amaxHiD * static_cast<double>(kInv127);
    const float refScale = amaxF * kInv127;
    const double scaleLoMid = 0.5 * (static_cast<double>(::nextafterf(refScale, 0.0f)) + static_cast<double>(refScale));
    const double scaleHiMid = 0.5 * (static_cast<double>(refScale) + static_cast<double>(::nextafterf(refScale, INFINITY)));
    if (floatBits(amaxLoF * kInv127) != refScaleBits ||
        floatBits(amaxHiF * kInv127) != refScaleBits ||
        !(loScaleReal > scaleLoMid && hiScaleReal < scaleHiMid))
        return false;

    // Certificate 2: All 32 signed int8 codes remain strictly inside their open integer cells.
    const float refInvScale = 127.0f / amaxF;
    const double invLo = 127.0 / amaxHiD;
    const double invHi = 127.0 / amaxLoD;
    if (invLo <= 0.0 || !qsaIsFinite(invHi)) return false;

    for (int i = 0; i < 32; ++i)
    {
        float scaledRef = x[i] * refInvScale;
        if (scaledRef > 127.0f) scaledRef = 127.0f;
        if (scaledRef < -127.0f) scaledRef = -127.0f;
        const int k = static_cast<int>(::rintf(scaledRef));
        const double xLo = static_cast<double>(x[i]) - static_cast<double>(delta[i]);
        const double xHi = static_cast<double>(x[i]) + static_cast<double>(delta[i]);
        const double c0 = xLo * invLo, c1 = xLo * invHi, c2 = xHi * invLo, c3 = xHi * invHi;
        const double zLo = ::fmin(::fmin(c0, c1), ::fmin(c2, c3));
        const double zHi = ::fmax(::fmax(c0, c1), ::fmax(c2, c3));
        // Outward guard of 2e-6 on normalized [-127, 127] accounts for FP32 product rounding.
        constexpr double kMargin = 2.0e-6;
        if (k >= 127)
        {
            if (!(zLo > 126.5 + kMargin)) return false;
        }
        else if (k <= -127)
        {
            if (!(zHi < -126.5 - kMargin)) return false;
        }
        else
        {
            const double loBound = static_cast<double>(k) - 0.5 + kMargin;
            const double hiBound = static_cast<double>(k) + 0.5 - kMargin;
            if (!(zLo > loBound && zHi < hiBound)) return false;
        }
    }
    return true;
}
} // namespace llaminar2::qwen4exp::detail
#undef QWEN_SPARSE_HD

/**
 * @file ROCmRetainedPrefillUniversalCodebook.cuh
 * @brief High-throughput, 0-ULP universal all-19-codebook building blocks for
 *        ROCm persistent prefill megakernels (HCFFN, GDN, QSA).
 *
 * Covers every supported NativeQuantised execution codebook (0, 4..17, 19, 23,
 * 24, 25) with zero register spills on gfx906 and gfx1100:
 *   - decodeUniversalWeightBlock(): vectorized register-returned all-19-codebook
 *     decoder (13 VGPRs, zero stack arrays) using decode_groups_vec and canonical
 *     exact FP32 scale resolution.
 *   - codebookContributionKind(): matrix-uniform contribution kind hoisted out
 *     of inner GEMM / MoE loops to eliminate per-row branches and redundant
 *     activation-sum traffic for all symmetric codebooks.
 *   - phaseUniversalDenseGemm(): 4x4 register-microtile 64x64 BPT=2 (M > 128)
 *     and 2x2 register-microtile 32x32 BPT=4 (M <= 128) LDS-staged dense GEMM
 *     with bank-conflict-free ds_read_b128 int4 operands, hoisted kind,
 *     barrier-free tile_begin packing, and optional SplitQGate output.
 *   - phaseUniversalHCUp32x64(): 32x64 two-term (p+r) LDS-staged HC_Up GEMM
 *     with hoisted kind and 64x weight/decode reuse.
 *   - universalAccumulateRows(): hoisted-kind 2-row interleaved branchless MoE
 *     inner accumulator consuming precomputed activation sums for SingleAsym.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>

#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "kernels/rocm/common/ROCmSignedDot4.h"
#include "kernels/rocm/gemm/ROCmNativeQuantisedBlockMetadata.h"
#include "kernels/rocm/gemm/ROCmQ8ResidualNativeDecode.cuh"

namespace llaminar2::rocm::prefill_universal
{
    static constexpr std::uint32_t kKindSingleSym  = 0u;
    static constexpr std::uint32_t kKindSingleAsym = 1u;
    static constexpr std::uint32_t kKindDualSym    = 2u;
    static constexpr std::uint32_t kKindDualAsym   = 3u;
    static constexpr std::uint32_t kKindIQ1M       = 4u;

    /** @brief Map any of the supported execution codebooks to its exact contribution kind. */
    __host__ __device__ __forceinline__ constexpr std::uint32_t codebookContributionKind(
        int codebook_id) noexcept
    {
        switch (codebook_id)
        {
        case 0: case 4: case 6: case 11: case 12: case 15: case 19:
        case kNativeQuantisedIQ4XSSourceScaleCodebook:
        case kNativeQuantisedMXFP4Codebook:
        case kNativeQuantisedQ2_0Codebook:
            return kKindSingleSym;
        case 5: case 7: case 16:
            return kKindSingleAsym;
        case 8: case 9: case 13: case 14:
            return kKindDualSym;
        case 10:
            return kKindDualAsym;
        case 17:
            return kKindIQ1M;
        default:
            return kKindSingleSym;
        }
    }

    /** @brief Register-returned decoded 32-element weight block (13 VGPRs, 0B stack). */
    struct UniversalDecodedBlock
    {
        std::int32_t w[8];
        float s_lo;
        float s_hi;
        float m_lo;
        float m_hi;
        std::uint32_t flags_qh; ///< bits [15:0] = iq1m_qh, bits [31:16] = contribution kind.
    };

    using u32x2 = std::uint32_t __attribute__((ext_vector_type(2)));
    using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));

    template <bool NT, typename T>
    __device__ __forceinline__ T loadMaybeNT(const T *ptr)
    {
        if constexpr (NT)
            return __builtin_nontemporal_load(ptr);
        else
            return *ptr;
    }

    template <bool NT>
    __device__ __forceinline__ uint2 loadMaybeNTU2(const void *ptr)
    {
        if constexpr (NT)
        {
            const u32x2 v = __builtin_nontemporal_load(reinterpret_cast<const u32x2 *>(ptr));
            return make_uint2(v[0], v[1]);
        }
        else
        {
            return *reinterpret_cast<const uint2 *>(ptr);
        }
    }

    template <bool NT>
    __device__ __forceinline__ uint4 loadMaybeNTU4(const void *ptr)
    {
        if constexpr (NT)
        {
            const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4 *>(ptr));
            return make_uint4(v[0], v[1], v[2], v[3]);
        }
        else
        {
            return *reinterpret_cast<const uint4 *>(ptr);
        }
    }

    /**
     * @brief Bank-conflict-free int4 LDS workspace for 64x64 BPT=2, 32x32 BPT=4,
     *        and 32x64 HC_Up (exact 13,312 B -> overlays every prefill shared union!).
     */
    struct alignas(16) UniversalGemmShared
    {
        alignas(16) int4 sA[2][64][2];            // 4,096 B: 2 K-blocks x 64 rows x 32B (or 4 K-blocks x 32 rows)
        alignas(16) float sAs[2][64];             //   512 B
        alignas(16) std::int32_t sAsum[2][64][4]; // 2,048 B: subgroup sums (only used for Asym/IQ1M)
        alignas(16) int4 sWLo[2][64];             // 2,048 B: w[0..3] packed int4 (0 bank conflicts for 16-lane ds_read_b128!)
        alignas(16) int4 sWHi[2][64];             // 2,048 B: w[4..7] packed int4 (0 bank conflicts!)
        alignas(16) float sWsLo[2][64];           //   512 B
        alignas(16) float sWsHi[2][64];           //   512 B
        alignas(16) float sWmLo[2][64];           //   512 B
        alignas(16) float sWmHi[2][64];           //   512 B
        alignas(16) std::uint32_t sWf[2][64];     //   512 B
    };
    static_assert(sizeof(UniversalGemmShared) == 13312u,
                  "UniversalGemmShared must stay exactly 13,312 B to overlay all prefill unions");

    template <int N, typename Fn, int... Is>
    __device__ __forceinline__ void staticForImpl(Fn &&fn, std::integer_sequence<int, Is...>)
    {
        (fn(std::integral_constant<int, Is>{}), ...);
    }

    template <int N, typename Fn>
    __device__ __forceinline__ void staticFor(Fn &&fn)
    {
        staticForImpl<N>(static_cast<Fn &&>(fn), std::make_integer_sequence<int, N>{});
    }

    /** @brief Compute 2D tile count for phaseUniversalDenseGemm (used for barrier-free tile_begin packing). */
    __host__ __device__ __forceinline__ int universalDenseTileCount(int M, int N, int SK = 1) noexcept
    {
        const bool short_m = (M <= 128);
        const int mt = short_m ? ((M + 31) >> 5) : ((M + 63) >> 6);
        const int nt = short_m ? ((N + 31) >> 5) : ((N + 63) >> 6);
        return mt * nt * SK;
    }

    template <typename T>
    __device__ __forceinline__ const T *readfirstlanePtrUniversal(const T *ptr) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        const std::uintptr_t v = reinterpret_cast<std::uintptr_t>(ptr);
        const std::uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(v));
        const std::uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(v >> 32u));
        return reinterpret_cast<const T *>(
            static_cast<std::uintptr_t>(lo) | (static_cast<std::uintptr_t>(hi) << 32u));
#else
        return ptr;
#endif
    }

    /** @brief Resolved per-block metadata in scalar VGPRs (computed before payload decode so address vars die early). */
    struct UniversalResolvedMeta
    {
        float s_lo;
        float s_hi;
        float m_lo;
        float m_hi;
        std::uint32_t flags_qh;
    };

    /**
     * @brief Shared single-copy metadata loader + exact 0-ULP FP32 scale resolver for all codebooks.
     *
     * Runs BEFORE payload decode using the compact runtime superblock decoders with matrix-uniform
     * pointers hoisted into SGPRs so `block`/`col`/`n` die before `out.w[8]` becomes live, keeping
     * VGPR usage spill-free on gfx906 & gfx1100.
     */
    template <bool UniformDesc = true>
    __device__ __forceinline__ UniversalResolvedMeta resolveUniversalMetadata(
        rocm_q8_residual::NativeDecoder &decoder,
        const DeviceNativeQuantisedMatrixDesc &desc,
        std::size_t linear,
        std::uint32_t block,
        std::uint32_t col,
        std::uint32_t n)
    {
        const std::uint8_t cb = UniformDesc
            ? static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(desc.codebook_id))
            : desc.codebook_id;
        const std::uint8_t layout = UniformDesc
            ? static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(desc.metadata_layout))
            : desc.metadata_layout;
        const void *scales_ptr = UniformDesc ? readfirstlanePtrUniversal(desc.scales) : desc.scales;
        const void *mins_ptr = UniformDesc ? readfirstlanePtrUniversal(desc.mins) : desc.mins;
        const void *emins_ptr = UniformDesc ? readfirstlanePtrUniversal(desc.emins) : desc.emins;
        const std::uint32_t u_n = __builtin_amdgcn_readfirstlane(n);
        ::llaminar2::native_quantised_superblock::StagedBlockMetadata meta{};
        if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
            ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
        {
            namespace sb = ::llaminar2::native_quantised_superblock;
            const std::uint32_t phase = ::llaminar2::nativeQuantisedLayoutPhase(layout);
            const std::uint32_t bit_shift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(layout);
            const std::size_t sb_idx =
                static_cast<std::size_t>((block + phase) >> 3) * static_cast<std::size_t>(u_n) +
                static_cast<std::size_t>(col);
            const std::uint32_t code = sb::loadCode(cb, scales_ptr, linear, bit_shift);
            const std::uint32_t sb_word = (sb::superblockFieldBytes(cb) == 4u)
                ? static_cast<const std::uint32_t *>(mins_ptr)[sb_idx]
                : static_cast<std::uint32_t>(static_cast<const std::uint16_t *>(mins_ptr)[sb_idx]);
            meta = sb::decodeSuperblockMetadata(cb, code, sb_word);
        }
        else
        {
            meta.primary = ::llaminar2::native_quantised_scale::loadStagedPrimary(
                cb, static_cast<const std::uint16_t *>(scales_ptr), linear);
            meta.secondary = mins_ptr
                ? static_cast<const std::uint16_t *>(mins_ptr)[linear]
                : std::uint16_t{0};
            if (cb == 10u && emins_ptr)
                meta.emin = static_cast<const std::uint32_t *>(emins_ptr)[linear];
        }

        UniversalResolvedMeta out{};
        const float base = (cb == kNativeQuantisedMXFP4Codebook)
            ? ::llaminar2::native_quantised_scale::stagedNativeScale(meta.primary)
            : decoder.fp16_bits_to_float(meta.primary);

        if (cb == 8u)
        {
            out.s_lo = device_fp32_contract::multiply(base, static_cast<float>(native_quantised_q6_scale::low(meta.secondary)));
            out.s_hi = device_fp32_contract::multiply(base, static_cast<float>(native_quantised_q6_scale::high(meta.secondary)));
            out.flags_qh = kKindDualSym << 16u;
        }
        else if (cb == 13u)
        {
            out.s_lo = device_fp32_contract::multiply(
                device_fp32_contract::multiply(base, 0.5f + static_cast<float>(native_quantised_iq2s_scale::low(meta.secondary))), 0.25f);
            out.s_hi = device_fp32_contract::multiply(
                device_fp32_contract::multiply(base, 0.5f + static_cast<float>(native_quantised_iq2s_scale::high(meta.secondary))), 0.25f);
            out.flags_qh = kKindDualSym << 16u;
        }
        else if (cb == 9u || cb == 14u || cb == 10u || cb == 17u)
        {
            out.s_lo = base;
            out.s_hi = decoder.fp16_bits_to_float(meta.secondary);
            if (cb == 10u)
            {
                out.m_lo = decoder.fp16_bits_to_float(static_cast<std::uint16_t>(meta.emin));
                out.m_hi = decoder.fp16_bits_to_float(static_cast<std::uint16_t>(meta.emin >> 16u));
                out.flags_qh = kKindDualAsym << 16u;
            }
            else if (cb == 17u)
            {
                out.flags_qh = kKindIQ1M << 16u;
            }
            else
            {
                out.flags_qh = kKindDualSym << 16u;
            }
        }
        else
        {
            if (cb == kNativeQuantisedIQ4XSSourceScaleCodebook)
                out.s_lo = device_fp32_contract::multiply(base, static_cast<float>(native_quantised_iq4xs_scale::coefficient(meta.secondary)));
            else if (cb == 11u)
                out.s_lo = device_fp32_contract::multiply(base, static_cast<float>(native_quantised_iq3s_scale::coefficient(meta.secondary)));
            else
                out.s_lo = base;

            if (cb == 5u || cb == 7u || cb == 16u)
            {
                out.m_lo = decoder.fp16_bits_to_float(meta.secondary);
                out.flags_qh = kKindSingleAsym << 16u;
            }
            else
            {
                out.flags_qh = kKindSingleSym << 16u;
            }
        }
        return out;
    }

    template <int CB, bool NT = false>
    __device__ __forceinline__ UniversalDecodedBlock decodeUniversalPayload(
        rocm_q8_residual::NativeDecoder &decoder,
        const std::uint8_t *pay_src,
        UniversalResolvedMeta rmeta)
    {
        using Traits = rocm_q8_residual::NativeDecoder::CodebookTraits<CB>;
        UniversalDecodedBlock out{};
        out.s_lo = rmeta.s_lo;
        out.s_hi = rmeta.s_hi;
        out.m_lo = rmeta.m_lo;
        out.m_hi = rmeta.m_hi;
        out.flags_qh = rmeta.flags_qh;
        if constexpr (!NT)
        {
            decoder.template decode_groups_vec<CB>(pay_src, out.w);
        }
        else if constexpr (CB == 12)
        {
            // IQ3_XXS NT load (3x uint32_t) keeps IQ3 LUT hot in L1/L2 and restores parity for coded payloads!
            const auto *pw = reinterpret_cast<const std::uint32_t *>(pay_src);
            const std::uint32_t idx_lo = loadMaybeNT<true>(pw + 0);
            const std::uint32_t idx_hi = loadMaybeNT<true>(pw + 1);
            const std::uint32_t signs32 =
                ::llaminar2::rocm_native_metadata::restoreSignParityWord<12>(loadMaybeNT<true>(pw + 2));
            #pragma unroll
            for (int g = 0; g < 8; ++g)
            {
                const std::uint32_t word = (g < 4) ? idx_lo : idx_hi;
                const int idx = static_cast<int>((word >> ((g & 3) * 8)) & 0xFFu);
                const std::uint32_t grid4 = decoder.template iq3_grid_lookup<12>(idx);
                const std::uint8_t nibble = static_cast<std::uint8_t>((signs32 >> (g * 4)) & 0x0Fu);
                out.w[g] = static_cast<std::int32_t>(decoder.iq_apply_signs_4(grid4, nibble));
            }
        }
        else if constexpr (Traits::is_nibble_lut)
        {
            // IQ4_NL / IQ4_XS / MXFP4 NT load (1x uint4)
            const uint4 v = loadMaybeNTU4<true>(pay_src);
            const std::uint32_t raws[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                std::uint32_t lo = 0u, hi = 0u;
                decoder.template nibble_lut_decode_word<CB>(raws[g], lo, hi);
                out.w[g] = static_cast<std::int32_t>(lo);
                out.w[g + 4] = static_cast<std::int32_t>(hi);
            }
        }
        else if constexpr (CB == 6 || CB == 7)
        {
            // Q5_0 / Q5_1 / Q5_K NT load (5x uint32_t)
            const auto *pw = reinterpret_cast<const std::uint32_t *>(pay_src);
            const std::uint32_t qh_bits = loadMaybeNT<true>(pw + 4);
            #pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                const std::uint32_t raw = loadMaybeNT<true>(pw + g);
                const std::uint32_t hb_lo = native_quantised::q5HighBitsToPackedBytes((qh_bits >> (g * 4)) & 0xFu);
                const std::uint32_t hb_hi = native_quantised::q5HighBitsToPackedBytes((qh_bits >> (g * 4 + 16)) & 0xFu);
                std::uint32_t lo = (raw & 0x0F0F0F0Fu) | hb_lo;
                std::uint32_t hi = ((raw >> 4u) & 0x0F0F0F0Fu) | hb_hi;
                if constexpr (CB == 6)
                {
                    lo = decoder.centered_sub_16(lo);
                    hi = decoder.centered_sub_16(hi);
                }
                out.w[g] = static_cast<std::int32_t>(lo);
                out.w[g + 4] = static_cast<std::int32_t>(hi);
            }
        }
        else if constexpr (CB == kNativeQuantisedQ2_0Codebook)
        {
            const uint2 v = loadMaybeNTU2<true>(pay_src);
            const std::uint32_t words[2] = {v.x, v.y};
            #pragma unroll
            for (int w = 0; w < 2; ++w)
            {
                #pragma unroll
                for (int b = 0; b < 4; ++b)
                {
                    const std::uint32_t bv = (words[w] >> (b * 8)) & 0xFFu;
                    const std::uint32_t u = (bv & 0x03u) | ((bv & 0x0Cu) << 6) | ((bv & 0x30u) << 12) | ((bv & 0xC0u) << 18);
                    out.w[w * 4 + b] = static_cast<std::int32_t>((u + 0x7F7F7F7Fu) ^ 0x80808080u);
                }
            }
        }
        else
        {
            decoder.template decode_groups_vec<CB>(pay_src, out.w);
        }
        if constexpr (Traits::is_iq1_m)
        {
            const std::uint16_t qh =
                static_cast<std::uint16_t>(pay_src[4]) |
                (static_cast<std::uint16_t>(pay_src[5]) << 8u);
            out.flags_qh = (kKindIQ1M << 16u) | static_cast<std::uint32_t>(qh);
        }
        return out;
    }

    /**
     * @brief All-codebook vectorized decoder returning decoded weights + resolved FP32 scales in VGPRs.
     *
     * Force-inlined so decoder/desc stay in SGPRs/VGPRs with zero private/stack materialization,
     * zero ABI call overhead, and overlapping switch-arm register lifetimes (0B spills on gfx906 & gfx1100).
     */
    template <bool NT = false, bool UniformDesc = true>
    __device__ __forceinline__ UniversalDecodedBlock decodeUniversalWeightBlock(
        rocm_q8_residual::NativeDecoder &decoder,
        const DeviceNativeQuantisedMatrixDesc &desc,
        std::uint32_t block,
        std::uint32_t col,
        std::uint32_t n)
    {
        const std::uint32_t u_n = __builtin_amdgcn_readfirstlane(n);
        const std::size_t linear =
            static_cast<std::size_t>(block) * static_cast<std::size_t>(u_n) + static_cast<std::size_t>(col);
        const UniversalResolvedMeta rmeta =
            resolveUniversalMetadata<UniformDesc>(decoder, desc, linear, block, col, u_n);
        const std::uint8_t cb = UniformDesc
            ? static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(desc.codebook_id))
            : desc.codebook_id;
        const std::uint8_t *pay_base = UniformDesc ? readfirstlanePtrUniversal(desc.payload) : desc.payload;
#define LLAMINAR_DECODE_UNIVERSAL_PAYLOAD_CASE(CB_VAL)                                                   \
    case CB_VAL:                                                                                         \
        return decodeUniversalPayload<CB_VAL, NT>(                                                       \
            decoder,                                                                                     \
            pay_base + linear * static_cast<std::size_t>(                                                \
                rocm_q8_residual::NativeDecoder::CodebookTraits<CB_VAL>::payload_bytes),                 \
            rmeta)
        switch (cb)
        {
        LLAMINAR_DECODE_UNIVERSAL_PAYLOAD_CASE(0);
        LLAMINAR_DECODE_UNIVERSAL_PAYLOAD_CASE(4);
        LLAMINAR_DECODE_UNIVERSAL_PAYLOAD_CASE(5);
        LLAMINAR_DECODE_UNIVERSAL_PAYLOAD_CASE(6);
        LLAMINAR_DECODE_UNIVERSAL_PAYLOAD_CASE(7);
        LLAMINAR_DECODE_UNIVERSAL_PAYLOAD_CASE(8);
        LLAMINAR_DECODE_UNIVERSAL_PAYLOAD_CASE(9);
        LLAMINAR_DECODE_UNIVERSAL_PAYLOAD_CASE(10);
        LLAMINAR_DECODE_UNIVERSAL_PAYLOAD_CASE(11);
        LLAMINAR_DECODE_UNIVERSAL_PAYLOAD_CASE(12);
        LLAMINAR_DECODE_UNIVERSAL_PAYLOAD_CASE(13);
        LLAMINAR_DECODE_UNIVERSAL_PAYLOAD_CASE(14);
        LLAMINAR_DECODE_UNIVERSAL_PAYLOAD_CASE(15);
        LLAMINAR_DECODE_UNIVERSAL_PAYLOAD_CASE(16);
        LLAMINAR_DECODE_UNIVERSAL_PAYLOAD_CASE(17);
        LLAMINAR_DECODE_UNIVERSAL_PAYLOAD_CASE(19);
        LLAMINAR_DECODE_UNIVERSAL_PAYLOAD_CASE(kNativeQuantisedIQ4XSSourceScaleCodebook);
        LLAMINAR_DECODE_UNIVERSAL_PAYLOAD_CASE(kNativeQuantisedMXFP4Codebook);
        LLAMINAR_DECODE_UNIVERSAL_PAYLOAD_CASE(kNativeQuantisedQ2_0Codebook);
        default: __builtin_trap();
        }
#undef LLAMINAR_DECODE_UNIVERSAL_PAYLOAD_CASE
    }

    /** @brief Exact 0-ULP 8-word signed INT8 dot product (low 16 + high 16). */
    __device__ __forceinline__ void dotLoHi(
        const int4 a0, const int4 a1,
        const int4 w0, const int4 w1,
        std::int32_t &dot_lo, std::int32_t &dot_hi)
    {
        dot_lo = rocm_integer_contract::signedDot4(a0.x, w0.x, 0);
        dot_lo = rocm_integer_contract::signedDot4(a0.y, w0.y, dot_lo);
        dot_lo = rocm_integer_contract::signedDot4(a0.z, w0.z, dot_lo);
        dot_lo = rocm_integer_contract::signedDot4(a0.w, w0.w, dot_lo);
        dot_hi = rocm_integer_contract::signedDot4(a1.x, w1.x, 0);
        dot_hi = rocm_integer_contract::signedDot4(a1.y, w1.y, dot_hi);
        dot_hi = rocm_integer_contract::signedDot4(a1.z, w1.z, dot_hi);
        dot_hi = rocm_integer_contract::signedDot4(a1.w, w1.w, dot_hi);
    }

    /** @brief Compute exact subgroup sums inline only for asymmetric / IQ1_M kinds. */
    __device__ __forceinline__ float universalBlockContributionInlineSums(
        const int4 a0,
        const int4 a1,
        float a_scale,
        const UniversalDecodedBlock &blk)
    {
        std::int32_t dot_lo = 0, dot_hi = 0;
        const int4 w0 = make_int4(blk.w[0], blk.w[1], blk.w[2], blk.w[3]);
        const int4 w1 = make_int4(blk.w[4], blk.w[5], blk.w[6], blk.w[7]);
        dotLoHi(a0, a1, w0, w1, dot_lo, dot_hi);

        const std::uint32_t kind = blk.flags_qh >> 16u;
        if (kind == kKindSingleSym)
            return device_native_quantised_contract::singleScaleBlock(dot_lo + dot_hi, blk.s_lo, a_scale);
        if (kind == kKindDualSym)
            return device_native_quantised_contract::dualScaleBlock(dot_lo, dot_hi, blk.s_lo, blk.s_hi, a_scale);
        constexpr std::int32_t ones = 0x01010101;
        const std::int32_t sg0 = rocm_integer_contract::signedDot4(
            a0.y, ones, rocm_integer_contract::signedDot4(a0.x, ones, 0));
        const std::int32_t sg1 = rocm_integer_contract::signedDot4(
            a0.w, ones, rocm_integer_contract::signedDot4(a0.z, ones, 0));
        const std::int32_t sg2 = rocm_integer_contract::signedDot4(
            a1.y, ones, rocm_integer_contract::signedDot4(a1.x, ones, 0));
        const std::int32_t sg3 = rocm_integer_contract::signedDot4(
            a1.w, ones, rocm_integer_contract::signedDot4(a1.z, ones, 0));
        if (kind == kKindSingleAsym)
        {
            float c = device_native_quantised_contract::singleScaleBlock(dot_lo + dot_hi, blk.s_lo, a_scale);
            return device_native_quantised_contract::accumulate(
                c, device_native_quantised_contract::singleScaleCorrection((sg0 + sg1) + (sg2 + sg3), blk.m_lo, a_scale));
        }
        float c = device_native_quantised_contract::dualScaleBlock(dot_lo, dot_hi, blk.s_lo, blk.s_hi, a_scale);
        if (kind == kKindDualAsym)
        {
            return device_native_quantised_contract::accumulate(
                c, device_native_quantised_contract::dualScaleCorrection(sg0 + sg1, sg2 + sg3, blk.m_lo, blk.m_hi, a_scale));
        }
        constexpr float kIQ1MDelta = 0.125f;
        const std::uint8_t qh0 = static_cast<std::uint8_t>(blk.flags_qh & 0xFFu);
        const std::uint8_t qh1 = static_cast<std::uint8_t>((blk.flags_qh >> 8u) & 0xFFu);
        const float d0 = (qh0 & 0x08u) ? -kIQ1MDelta : kIQ1MDelta;
        const float d1 = (qh0 & 0x80u) ? -kIQ1MDelta : kIQ1MDelta;
        const float d2 = (qh1 & 0x08u) ? -kIQ1MDelta : kIQ1MDelta;
        const float d3 = (qh1 & 0x80u) ? -kIQ1MDelta : kIQ1MDelta;
        return device_native_quantised_contract::accumulate(
            c, device_native_quantised_contract::iq1MDeltaCorrection(
                   sg0, sg1, sg2, sg3, d0, d1, d2, d3, blk.s_lo, blk.s_hi, a_scale));
    }

    /**
     * @brief Hoisted-kind branchless 2-row-interleaved MoE row accumulator across TM rows.
     *
     * Switches ONCE on `kind` outside the 16-row loop and consumes precomputed activation sums
     * (`meta.y`) for SingleAsym so SingleSym/DualSym/SingleAsym pay ZERO branch or `signedDot4(ones)` cost.
     */
    template <int TM, typename ReadA0, typename ReadA1, typename ReadMeta>
    __device__ __forceinline__ void universalAccumulateRows(
        float (&acc)[TM],
        int rows,
        const UniversalDecodedBlock &blk,
        std::uint32_t kind,
        ReadA0 &&readA0,
        ReadA1 &&readA1,
        ReadMeta &&readMeta)
    {
        const int4 w0 = make_int4(blk.w[0], blk.w[1], blk.w[2], blk.w[3]);
        const int4 w1 = make_int4(blk.w[4], blk.w[5], blk.w[6], blk.w[7]);
        if (kind == kKindSingleSym)
        {
            staticFor<TM / 2>([&](auto P) {
                constexpr int r0 = P.value * 2;
                if (rows > r0)
                {
                    const int4 a00 = readA0(r0);
                    const bool has1 = (rows > r0 + 1);
                    if (has1)
                    {
                        const int4 a10 = readA0(r0 + 1);
                        std::int32_t d0 = rocm_integer_contract::signedDot4(a00.x, w0.x, 0);
                        std::int32_t d1 = rocm_integer_contract::signedDot4(a10.x, w0.x, 0);
                        d0 = rocm_integer_contract::signedDot4(a00.y, w0.y, d0);
                        d1 = rocm_integer_contract::signedDot4(a10.y, w0.y, d1);
                        d0 = rocm_integer_contract::signedDot4(a00.z, w0.z, d0);
                        d1 = rocm_integer_contract::signedDot4(a10.z, w0.z, d1);
                        d0 = rocm_integer_contract::signedDot4(a00.w, w0.w, d0);
                        d1 = rocm_integer_contract::signedDot4(a10.w, w0.w, d1);
                        const int4 a01 = readA1(r0);
                        const int4 a11 = readA1(r0 + 1);
                        const float sc0 = readMeta(r0).x;
                        const float sc1 = readMeta(r0 + 1).x;
                        d0 = rocm_integer_contract::signedDot4(a01.x, w1.x, d0);
                        d1 = rocm_integer_contract::signedDot4(a11.x, w1.x, d1);
                        d0 = rocm_integer_contract::signedDot4(a01.y, w1.y, d0);
                        d1 = rocm_integer_contract::signedDot4(a11.y, w1.y, d1);
                        d0 = rocm_integer_contract::signedDot4(a01.z, w1.z, d0);
                        d1 = rocm_integer_contract::signedDot4(a11.z, w1.z, d1);
                        d0 = rocm_integer_contract::signedDot4(a01.w, w1.w, d0);
                        d1 = rocm_integer_contract::signedDot4(a11.w, w1.w, d1);
                        acc[r0] = device_fp32_contract::add(
                            acc[r0], device_native_quantised_contract::singleScaleBlock(d0, blk.s_lo, sc0));
                        acc[r0 + 1] = device_fp32_contract::add(
                            acc[r0 + 1], device_native_quantised_contract::singleScaleBlock(d1, blk.s_lo, sc1));
                    }
                    else
                    {
                        const int4 a01 = readA1(r0);
                        const float sc0 = readMeta(r0).x;
                        std::int32_t dlo = 0, dhi = 0;
                        dotLoHi(a00, a01, w0, w1, dlo, dhi);
                        acc[r0] = device_fp32_contract::add(
                            acc[r0], device_native_quantised_contract::singleScaleBlock(dlo + dhi, blk.s_lo, sc0));
                    }
                }
            });
            return;
        }
        if (kind == kKindDualSym)
        {
            staticFor<TM / 2>([&](auto P) {
                constexpr int r0 = P.value * 2;
                if (rows > r0)
                {
                    const int4 a00 = readA0(r0);
                    if (rows > r0 + 1)
                    {
                        const int4 a10 = readA0(r0 + 1);
                        std::int32_t l0 = rocm_integer_contract::signedDot4(a00.x, w0.x, 0);
                        std::int32_t l1 = rocm_integer_contract::signedDot4(a10.x, w0.x, 0);
                        l0 = rocm_integer_contract::signedDot4(a00.y, w0.y, l0);
                        l1 = rocm_integer_contract::signedDot4(a10.y, w0.y, l1);
                        l0 = rocm_integer_contract::signedDot4(a00.z, w0.z, l0);
                        l1 = rocm_integer_contract::signedDot4(a10.z, w0.z, l1);
                        l0 = rocm_integer_contract::signedDot4(a00.w, w0.w, l0);
                        l1 = rocm_integer_contract::signedDot4(a10.w, w0.w, l1);
                        const int4 a01 = readA1(r0);
                        const int4 a11 = readA1(r0 + 1);
                        const float sc0 = readMeta(r0).x;
                        const float sc1 = readMeta(r0 + 1).x;
                        std::int32_t h0 = rocm_integer_contract::signedDot4(a01.x, w1.x, 0);
                        std::int32_t h1 = rocm_integer_contract::signedDot4(a11.x, w1.x, 0);
                        h0 = rocm_integer_contract::signedDot4(a01.y, w1.y, h0);
                        h1 = rocm_integer_contract::signedDot4(a11.y, w1.y, h1);
                        h0 = rocm_integer_contract::signedDot4(a01.z, w1.z, h0);
                        h1 = rocm_integer_contract::signedDot4(a11.z, w1.z, h1);
                        h0 = rocm_integer_contract::signedDot4(a01.w, w1.w, h0);
                        h1 = rocm_integer_contract::signedDot4(a11.w, w1.w, h1);
                        acc[r0] = device_fp32_contract::add(
                            acc[r0], device_native_quantised_contract::dualScaleBlock(l0, h0, blk.s_lo, blk.s_hi, sc0));
                        acc[r0 + 1] = device_fp32_contract::add(
                            acc[r0 + 1], device_native_quantised_contract::dualScaleBlock(l1, h1, blk.s_lo, blk.s_hi, sc1));
                    }
                    else
                    {
                        const int4 a01 = readA1(r0);
                        const float sc0 = readMeta(r0).x;
                        std::int32_t dlo = 0, dhi = 0;
                        dotLoHi(a00, a01, w0, w1, dlo, dhi);
                        acc[r0] = device_fp32_contract::add(
                            acc[r0], device_native_quantised_contract::dualScaleBlock(dlo, dhi, blk.s_lo, blk.s_hi, sc0));
                    }
                }
            });
            return;
        }
        if (kind == kKindSingleAsym)
        {
            staticFor<TM>([&](auto R) {
                constexpr int r = R.value;
                if (r < rows)
                {
                    const int4 a0 = readA0(r);
                    const int4 a1 = readA1(r);
                    const float2 mt = readMeta(r);
                    std::int32_t dlo = 0, dhi = 0;
                    dotLoHi(a0, a1, w0, w1, dlo, dhi);
                    const float c = device_native_quantised_contract::singleScaleBlock(dlo + dhi, blk.s_lo, mt.x);
                    const float corr = device_native_quantised_contract::singleScaleCorrection(
                        static_cast<std::int32_t>(mt.y), blk.m_lo, mt.x);
                    acc[r] = device_fp32_contract::add(
                        acc[r], device_native_quantised_contract::accumulate(c, corr));
                }
            });
            return;
        }
        // kKindDualAsym (Q2_K) and kKindIQ1M (IQ1_M)
        staticFor<TM>([&](auto R) {
            constexpr int r = R.value;
            if (r < rows)
            {
                const int4 a0 = readA0(r);
                const int4 a1 = readA1(r);
                const float asc = readMeta(r).x;
                acc[r] = device_fp32_contract::add(
                    acc[r], universalBlockContributionInlineSums(a0, a1, asc, blk));
            }
        });
    }

    /**
     * @brief Universal all-19-codebook dense GEMM (256 threads, 0B spills on gfx906 & gfx1100):
     *   - M > 128:  4x4 register-microtile 64x64 BPT=2 (16x16 thread grid, ds_read_b128, 0 bank conflicts).
     *   - M <= 128: 2x2 register-microtile 32x32 BPT=4 (16x16 thread grid, 4x more tiles on short chunks!).
     *   - Matrix-uniform `kind` hoisted outside the tile loop -> zero `sAsum` overhead & zero inner branches
     *     for all symmetric codebooks, exact 0-ULP ascending K-block order across all 19 codebooks.
     */
    template <bool SplitQGate = false>
    __device__ __forceinline__ void phaseUniversalDenseGemm64x64(
        void *__restrict__ raw_smem,
        rocm_q8_residual::NativeDecoder &decoder,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ C_primary,
        float *__restrict__ C_gate,
        int M, int N, int K,
        int SK, int total_m_stride,
        int tile_begin = 0,
        int y_stride = 0)
    {
        auto *u = reinterpret_cast<UniversalGemmShared *>(raw_smem);
        const int out_stride = (y_stride > 0) ? y_stride : N;
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const std::uint32_t kind = __builtin_amdgcn_readfirstlane(codebookContributionKind(W.codebook_id));
        const bool need_sum = (kind != kKindSingleSym && kind != kKindDualSym);
        const int tid = static_cast<int>(threadIdx.x);
        const int ty = tid >> 4;   // 0..15 (row group)
        const int tx = tid & 15;   // 0..15 (col lane -> 16 contiguous int4 = 0 bank conflicts!)
        const int qCols = N >> 1;
        const int gdim = __builtin_amdgcn_readfirstlane(static_cast<int>(gridDim.x));
        const int bid = __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x));
        constexpr std::int32_t ones = 0x01010101;

        if (M <= 128)
        {
            // Short-chunk 32x32 BPT=4 microtile (4x more tiles on M=83 -> full MI50 occupancy!).
            // Reuses UniversalGemmShared's 13,312 B buffer as [4 K-blocks][32 rows/cols].
            auto *sA4 = reinterpret_cast<int4 (*)[32][2]>(u->sA);          // 4*32*32 = 4,096 B
            auto *sAs4 = reinterpret_cast<float (*)[32]>(u->sAs);          // 4*32*4  =   512 B
            auto *sAsum4 = reinterpret_cast<std::int32_t (*)[32][4]>(u->sAsum); // 2,048 B
            auto *sWLo4 = reinterpret_cast<int4 (*)[32]>(u->sWLo);         // 2,048 B
            auto *sWHi4 = reinterpret_cast<int4 (*)[32]>(u->sWHi);         // 2,048 B
            auto *sWsLo4 = reinterpret_cast<float (*)[32]>(u->sWsLo);      //   512 B
            auto *sWsHi4 = reinterpret_cast<float (*)[32]>(u->sWsHi);      //   512 B
            auto *sWmLo4 = reinterpret_cast<float (*)[32]>(u->sWmLo);      //   512 B
            auto *sWmHi4 = reinterpret_cast<float (*)[32]>(u->sWmHi);      //   512 B
            auto *sWf4 = reinterpret_cast<std::uint32_t (*)[32]>(u->sWf);  //   512 B

            const int m_tiles = (M + 31) >> 5;
            const int n_tiles = (N + 31) >> 5;
            const int total_tiles = m_tiles * n_tiles * SK;
            const int tile_end = tile_begin + total_tiles;
            const int first_t = ((tile_begin / gdim) * gdim + bid < tile_begin)
                ? ((tile_begin / gdim + 1) * gdim + bid)
                : ((tile_begin / gdim) * gdim + bid);

            #pragma unroll 1
            for (int gt = first_t; gt < tile_end; gt += gdim)
            {
                const int tile = gt - tile_begin;
                const int sk_id = (SK > 1) ? (tile % SK) : 0;
                const int mn = (SK > 1) ? (tile / SK) : tile;
                const int mt = mn % m_tiles;
                const int nt = mn / m_tiles;
                const int m0 = mt << 5;
                const int n0 = nt << 5;
                const int b_begin = (bpr * sk_id) / SK;
                const int b_end = (bpr * (sk_id + 1)) / SK;

                float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
                const int r0 = ty * 2;
                const int gm0 = m0 + r0;
                const int gm1 = gm0 + 1;
                const bool r0_ok = (gm0 < M);
                const bool r1_ok = (gm1 < M);

                #pragma unroll 1
                for (int b0 = b_begin; b0 < b_end; b0 += 4)
                {
                    const int kb_len = min(4, b_end - b0);
                    // Cooperative A load (256 threads = 4 K-blocks x 32 rows x 2 int4 halves).
                    const int kb_a = tid >> 6;
                    const int sub_a = tid & 63;
                    const int ar = sub_a >> 1;
                    const int ah = sub_a & 1;
                    if (kb_a < kb_len && (m0 + ar) < M)
                    {
                        const std::size_t alin =
                            static_cast<std::size_t>(m0 + ar) * static_cast<std::size_t>(bpr) +
                            static_cast<std::size_t>(b0 + kb_a);
                        const int4 av = reinterpret_cast<const int4 *>(A + alin * 32u)[ah];
                        sA4[kb_a][ar][ah] = av;
                        if (need_sum)
                        {
                            sAsum4[kb_a][ar][ah * 2 + 0] = rocm_integer_contract::signedDot4(
                                av.y, ones, rocm_integer_contract::signedDot4(av.x, ones, 0));
                            sAsum4[kb_a][ar][ah * 2 + 1] = rocm_integer_contract::signedDot4(
                                av.w, ones, rocm_integer_contract::signedDot4(av.z, ones, 0));
                        }
                        if (ah == 0)
                            sAs4[kb_a][ar] = As[alin];
                    }
                    // Cooperative W load + decode (threads 0..127 decode 4 K-blocks x 32 cols).
                    if (tid < 128)
                    {
                        const int kb_w = tid >> 5;
                        const int wc = tid & 31;
                        if (kb_w < kb_len && (n0 + wc) < N)
                        {
                            const UniversalDecodedBlock blk = decodeUniversalWeightBlock(
                                decoder, W, static_cast<std::uint32_t>(b0 + kb_w),
                                static_cast<std::uint32_t>(n0 + wc), static_cast<std::uint32_t>(N));
                            sWLo4[kb_w][wc] = make_int4(blk.w[0], blk.w[1], blk.w[2], blk.w[3]);
                            sWHi4[kb_w][wc] = make_int4(blk.w[4], blk.w[5], blk.w[6], blk.w[7]);
                            sWsLo4[kb_w][wc] = blk.s_lo;
                            if (kind >= kKindDualSym) sWsHi4[kb_w][wc] = blk.s_hi;
                            if (kind == kKindSingleAsym || kind == kKindDualAsym) sWmLo4[kb_w][wc] = blk.m_lo;
                            if (kind == kKindDualAsym) sWmHi4[kb_w][wc] = blk.m_hi;
                            if (kind == kKindIQ1M) sWf4[kb_w][wc] = blk.flags_qh;
                        }
                    }
                    __syncthreads();

                    if (r0_ok)
                    {
                        #pragma unroll 1
                        for (int kb = 0; kb < kb_len; ++kb)
                        {
                            const int4 a00 = sA4[kb][r0][0], a01 = sA4[kb][r0][1];
                            const float sc0 = sAs4[kb][r0];
                            const int4 a10 = r1_ok ? sA4[kb][r0 + 1][0] : make_int4(0, 0, 0, 0);
                            const int4 a11 = r1_ok ? sA4[kb][r0 + 1][1] : make_int4(0, 0, 0, 0);
                            const float sc1 = r1_ok ? sAs4[kb][r0 + 1] : 0.0f;

                            if (kind == kKindSingleSym)
                            {
                                staticFor<2>([&](auto C) {
                                    const int lc = C.value * 16 + tx;
                                    if (n0 + lc < N)
                                    {
                                        const int4 w0 = sWLo4[kb][lc], w1 = sWHi4[kb][lc];
                                        const float slo = sWsLo4[kb][lc];
                                        std::int32_t dlo0 = 0, dhi0 = 0, dlo1 = 0, dhi1 = 0;
                                        dotLoHi(a00, a01, w0, w1, dlo0, dhi0);
                                        acc[0][C.value] = device_fp32_contract::add(
                                            acc[0][C.value], device_native_quantised_contract::singleScaleBlock(dlo0 + dhi0, slo, sc0));
                                        if (r1_ok)
                                        {
                                            dotLoHi(a10, a11, w0, w1, dlo1, dhi1);
                                            acc[1][C.value] = device_fp32_contract::add(
                                                acc[1][C.value], device_native_quantised_contract::singleScaleBlock(dlo1 + dhi1, slo, sc1));
                                        }
                                    }
                                });
                            }
                            else if (kind == kKindDualSym)
                            {
                                staticFor<2>([&](auto C) {
                                    const int lc = C.value * 16 + tx;
                                    if (n0 + lc < N)
                                    {
                                        const int4 w0 = sWLo4[kb][lc], w1 = sWHi4[kb][lc];
                                        const float slo = sWsLo4[kb][lc], shi = sWsHi4[kb][lc];
                                        std::int32_t dlo0 = 0, dhi0 = 0, dlo1 = 0, dhi1 = 0;
                                        dotLoHi(a00, a01, w0, w1, dlo0, dhi0);
                                        acc[0][C.value] = device_fp32_contract::add(
                                            acc[0][C.value], device_native_quantised_contract::dualScaleBlock(dlo0, dhi0, slo, shi, sc0));
                                        if (r1_ok)
                                        {
                                            dotLoHi(a10, a11, w0, w1, dlo1, dhi1);
                                            acc[1][C.value] = device_fp32_contract::add(
                                                acc[1][C.value], device_native_quantised_contract::dualScaleBlock(dlo1, dhi1, slo, shi, sc1));
                                        }
                                    }
                                });
                            }
                            else if (kind == kKindSingleAsym)
                            {
                                const std::int32_t sa0 = (sAsum4[kb][r0][0] + sAsum4[kb][r0][1]) +
                                                         (sAsum4[kb][r0][2] + sAsum4[kb][r0][3]);
                                const std::int32_t sa1 = r1_ok
                                    ? ((sAsum4[kb][r0 + 1][0] + sAsum4[kb][r0 + 1][1]) +
                                       (sAsum4[kb][r0 + 1][2] + sAsum4[kb][r0 + 1][3]))
                                    : 0;
                                staticFor<2>([&](auto C) {
                                    const int lc = C.value * 16 + tx;
                                    if (n0 + lc < N)
                                    {
                                        const int4 w0 = sWLo4[kb][lc], w1 = sWHi4[kb][lc];
                                        const float slo = sWsLo4[kb][lc], mlo = sWmLo4[kb][lc];
                                        std::int32_t dlo0 = 0, dhi0 = 0, dlo1 = 0, dhi1 = 0;
                                        dotLoHi(a00, a01, w0, w1, dlo0, dhi0);
                                        float c0 = device_native_quantised_contract::singleScaleBlock(dlo0 + dhi0, slo, sc0);
                                        c0 = device_native_quantised_contract::accumulate(
                                            c0, device_native_quantised_contract::singleScaleCorrection(sa0, mlo, sc0));
                                        acc[0][C.value] = device_fp32_contract::add(acc[0][C.value], c0);
                                        if (r1_ok)
                                        {
                                            dotLoHi(a10, a11, w0, w1, dlo1, dhi1);
                                            float c1 = device_native_quantised_contract::singleScaleBlock(dlo1 + dhi1, slo, sc1);
                                            c1 = device_native_quantised_contract::accumulate(
                                                c1, device_native_quantised_contract::singleScaleCorrection(sa1, mlo, sc1));
                                            acc[1][C.value] = device_fp32_contract::add(acc[1][C.value], c1);
                                        }
                                    }
                                });
                            }
                            else
                            {
                                // DualAsym (Q2_K) or IQ1_M
                                staticFor<2>([&](auto C) {
                                    const int lc = C.value * 16 + tx;
                                    if (n0 + lc < N)
                                    {
                                        const int4 w0 = sWLo4[kb][lc], w1 = sWHi4[kb][lc];
                                        const float slo = sWsLo4[kb][lc], shi = sWsHi4[kb][lc];
                                        const float mlo = sWmLo4[kb][lc], mhi = sWmHi4[kb][lc];
                                        const std::uint32_t fqh = sWf4[kb][lc];
                                        staticFor<2>([&](auto R) {
                                            if (R.value == 0 || r1_ok)
                                            {
                                                const int rr = r0 + R.value;
                                                const int4 aa0 = (R.value == 0) ? a00 : a10;
                                                const int4 aa1 = (R.value == 0) ? a01 : a11;
                                                const float asc = (R.value == 0) ? sc0 : sc1;
                                                std::int32_t dlo = 0, dhi = 0;
                                                dotLoHi(aa0, aa1, w0, w1, dlo, dhi);
                                                float c = device_native_quantised_contract::dualScaleBlock(dlo, dhi, slo, shi, asc);
                                                const std::int32_t sg0 = sAsum4[kb][rr][0], sg1 = sAsum4[kb][rr][1];
                                                const std::int32_t sg2 = sAsum4[kb][rr][2], sg3 = sAsum4[kb][rr][3];
                                                if (kind == kKindDualAsym)
                                                {
                                                    c = device_native_quantised_contract::accumulate(
                                                        c, device_native_quantised_contract::dualScaleCorrection(
                                                               sg0 + sg1, sg2 + sg3, mlo, mhi, asc));
                                                }
                                                else
                                                {
                                                    constexpr float kIQ1MDelta = 0.125f;
                                                    const std::uint8_t qh0 = static_cast<std::uint8_t>(fqh & 0xFFu);
                                                    const std::uint8_t qh1 = static_cast<std::uint8_t>((fqh >> 8u) & 0xFFu);
                                                    const float d0 = (qh0 & 0x08u) ? -kIQ1MDelta : kIQ1MDelta;
                                                    const float d1 = (qh0 & 0x80u) ? -kIQ1MDelta : kIQ1MDelta;
                                                    const float d2 = (qh1 & 0x08u) ? -kIQ1MDelta : kIQ1MDelta;
                                                    const float d3 = (qh1 & 0x80u) ? -kIQ1MDelta : kIQ1MDelta;
                                                    c = device_native_quantised_contract::accumulate(
                                                        c, device_native_quantised_contract::iq1MDeltaCorrection(
                                                               sg0, sg1, sg2, sg3, d0, d1, d2, d3, slo, shi, asc));
                                                }
                                                acc[R.value][C.value] = device_fp32_contract::add(acc[R.value][C.value], c);
                                            }
                                        });
                                    }
                                });
                            }
                        }
                    }
                    __syncthreads();
                }

                if (r0_ok)
                {
                    staticFor<2>([&](auto R) {
                        const int gm = gm0 + R.value;
                        if (gm < M)
                        {
                            staticFor<2>([&](auto C) {
                                const int gn = n0 + C.value * 16 + tx;
                                if (gn < N)
                                {
                                    if constexpr (SplitQGate)
                                    {
                                        const int head = gn >> 9;
                                        const int within = gn & 511;
                                        if (within < 256)
                                            C_primary[static_cast<std::size_t>(gm) * qCols + head * 256 + within] = acc[R.value][C.value];
                                        else
                                            C_gate[static_cast<std::size_t>(gm) * qCols + head * 256 + (within - 256)] = acc[R.value][C.value];
                                    }
                                    else
                                    {
                                        C_primary[(static_cast<std::size_t>(sk_id) * total_m_stride + gm) * out_stride + gn] = acc[R.value][C.value];
                                    }
                                }
                            });
                        }
                    });
                }
            }
            return;
        }

        // Standard 64x64 BPT=2 4x4 register-microtile (M > 128).
        const int m_tiles = (M + 63) >> 6;
        const int n_tiles = (N + 63) >> 6;
        const int total_tiles = m_tiles * n_tiles * SK;
        const int tile_end = tile_begin + total_tiles;
        const int first_t = ((tile_begin / gdim) * gdim + bid < tile_begin)
            ? ((tile_begin / gdim + 1) * gdim + bid)
            : ((tile_begin / gdim) * gdim + bid);

        #pragma unroll 1
        for (int gt = first_t; gt < tile_end; gt += gdim)
        {
            const int tile = gt - tile_begin;
            const int sk_id = (SK > 1) ? (tile % SK) : 0;
            const int mn = (SK > 1) ? (tile / SK) : tile;
            const int mt = mn % m_tiles;
            const int nt = mn / m_tiles;
            const int m0 = mt << 6;
            const int n0 = nt << 6;
            const int b_begin = (bpr * sk_id) / SK;
            const int b_end = (bpr * (sk_id + 1)) / SK;

            float acc[4][4];
            staticFor<4>([&](auto R) {
                staticFor<4>([&](auto C) { acc[R.value][C.value] = 0.0f; });
            });

            const int r_base = ty * 4;
            const int r_cnt = min(4, max(0, M - (m0 + r_base)));

            #pragma unroll 1
            for (int b0 = b_begin; b0 < b_end; b0 += 2)
            {
                const int kb_len = min(2, b_end - b0);

                // Cooperative A load (all 256 threads: 2 K-blocks x 64 rows x 2 int4 halves).
                const int kb_a = tid >> 7;
                const int half_idx = tid & 127;
                const int ar = half_idx >> 1;
                const int ah = half_idx & 1;
                if (kb_a < kb_len && (m0 + ar) < M)
                {
                    const std::size_t alin =
                        static_cast<std::size_t>(m0 + ar) * static_cast<std::size_t>(bpr) +
                        static_cast<std::size_t>(b0 + kb_a);
                    const int4 av = reinterpret_cast<const int4 *>(A + alin * 32u)[ah];
                    u->sA[kb_a][ar][ah] = av;
                    if (need_sum)
                    {
                        u->sAsum[kb_a][ar][ah * 2 + 0] = rocm_integer_contract::signedDot4(
                            av.y, ones, rocm_integer_contract::signedDot4(av.x, ones, 0));
                        u->sAsum[kb_a][ar][ah * 2 + 1] = rocm_integer_contract::signedDot4(
                            av.w, ones, rocm_integer_contract::signedDot4(av.z, ones, 0));
                    }
                    if (ah == 0)
                        u->sAs[kb_a][ar] = As[alin];
                }

                // Cooperative W load + vectorized decode (threads 0..127 decode 2 K-blocks x 64 cols).
                if (tid < 128)
                {
                    const int kb_w = tid >> 6;
                    const int wc = tid & 63;
                    if (kb_w < kb_len && (n0 + wc) < N)
                    {
                        const UniversalDecodedBlock blk = decodeUniversalWeightBlock<false>(
                            decoder, W, static_cast<std::uint32_t>(b0 + kb_w),
                            static_cast<std::uint32_t>(n0 + wc), static_cast<std::uint32_t>(N));
                        u->sWLo[kb_w][wc] = make_int4(blk.w[0], blk.w[1], blk.w[2], blk.w[3]);
                        u->sWHi[kb_w][wc] = make_int4(blk.w[4], blk.w[5], blk.w[6], blk.w[7]);
                        u->sWsLo[kb_w][wc] = blk.s_lo;
                        if (kind >= kKindDualSym) u->sWsHi[kb_w][wc] = blk.s_hi;
                        if (kind == kKindSingleAsym || kind == kKindDualAsym) u->sWmLo[kb_w][wc] = blk.m_lo;
                        if (kind == kKindDualAsym) u->sWmHi[kb_w][wc] = blk.m_hi;
                        if (kind == kKindIQ1M) u->sWf[kb_w][wc] = blk.flags_qh;
                    }
                }
                __syncthreads();

                if (r_cnt > 0)
                {
                    #pragma unroll 1
                    for (int kb = 0; kb < kb_len; ++kb)
                    {
                        // Process 2 row-pairs (r0=0,1 and r0=2,3) x 4 cols: 2x interleaved v_dot4, ~52 VGPRs peak!
                        staticFor<2>([&](auto RP) {
                            constexpr int r0 = RP.value * 2;
                            if (r0 < r_cnt)
                            {
                                const bool has1 = (r0 + 1 < r_cnt);
                                const int rl0 = r_base + r0;
                                const int rl1 = rl0 + 1;
                                const int4 a00 = u->sA[kb][rl0][0], a01 = u->sA[kb][rl0][1];
                                const float sc0 = u->sAs[kb][rl0];
                                const int4 a10 = has1 ? u->sA[kb][rl1][0] : make_int4(0, 0, 0, 0);
                                const int4 a11 = has1 ? u->sA[kb][rl1][1] : make_int4(0, 0, 0, 0);
                                const float sc1 = has1 ? u->sAs[kb][rl1] : 0.0f;

                                if (kind == kKindSingleSym)
                                {
                                    staticFor<4>([&](auto C) {
                                        const int lc = C.value * 16 + tx;
                                        if (n0 + lc < N)
                                        {
                                            const int4 w0 = u->sWLo[kb][lc], w1 = u->sWHi[kb][lc];
                                            const float slo = u->sWsLo[kb][lc];
                                            std::int32_t d0 = rocm_integer_contract::signedDot4(a00.x, w0.x, 0);
                                            std::int32_t d1 = rocm_integer_contract::signedDot4(a10.x, w0.x, 0);
                                            d0 = rocm_integer_contract::signedDot4(a00.y, w0.y, d0);
                                            d1 = rocm_integer_contract::signedDot4(a10.y, w0.y, d1);
                                            d0 = rocm_integer_contract::signedDot4(a00.z, w0.z, d0);
                                            d1 = rocm_integer_contract::signedDot4(a10.z, w0.z, d1);
                                            d0 = rocm_integer_contract::signedDot4(a00.w, w0.w, d0);
                                            d1 = rocm_integer_contract::signedDot4(a10.w, w0.w, d1);
                                            d0 = rocm_integer_contract::signedDot4(a01.x, w1.x, d0);
                                            d1 = rocm_integer_contract::signedDot4(a11.x, w1.x, d1);
                                            d0 = rocm_integer_contract::signedDot4(a01.y, w1.y, d0);
                                            d1 = rocm_integer_contract::signedDot4(a11.y, w1.y, d1);
                                            d0 = rocm_integer_contract::signedDot4(a01.z, w1.z, d0);
                                            d1 = rocm_integer_contract::signedDot4(a11.z, w1.z, d1);
                                            d0 = rocm_integer_contract::signedDot4(a01.w, w1.w, d0);
                                            d1 = rocm_integer_contract::signedDot4(a11.w, w1.w, d1);
                                            acc[r0][C.value] = device_fp32_contract::add(
                                                acc[r0][C.value], device_native_quantised_contract::singleScaleBlock(d0, slo, sc0));
                                            if (has1)
                                            {
                                                acc[r0 + 1][C.value] = device_fp32_contract::add(
                                                    acc[r0 + 1][C.value], device_native_quantised_contract::singleScaleBlock(d1, slo, sc1));
                                            }
                                        }
                                    });
                                }
                                else if (kind == kKindDualSym)
                                {
                                    staticFor<4>([&](auto C) {
                                        const int lc = C.value * 16 + tx;
                                        if (n0 + lc < N)
                                        {
                                            const int4 w0 = u->sWLo[kb][lc], w1 = u->sWHi[kb][lc];
                                            const float slo = u->sWsLo[kb][lc], shi = u->sWsHi[kb][lc];
                                            std::int32_t l0 = rocm_integer_contract::signedDot4(a00.x, w0.x, 0);
                                            std::int32_t l1 = rocm_integer_contract::signedDot4(a10.x, w0.x, 0);
                                            l0 = rocm_integer_contract::signedDot4(a00.y, w0.y, l0);
                                            l1 = rocm_integer_contract::signedDot4(a10.y, w0.y, l1);
                                            l0 = rocm_integer_contract::signedDot4(a00.z, w0.z, l0);
                                            l1 = rocm_integer_contract::signedDot4(a10.z, w0.z, l1);
                                            l0 = rocm_integer_contract::signedDot4(a00.w, w0.w, l0);
                                            l1 = rocm_integer_contract::signedDot4(a10.w, w0.w, l1);
                                            std::int32_t h0 = rocm_integer_contract::signedDot4(a01.x, w1.x, 0);
                                            std::int32_t h1 = rocm_integer_contract::signedDot4(a11.x, w1.x, 0);
                                            h0 = rocm_integer_contract::signedDot4(a01.y, w1.y, h0);
                                            h1 = rocm_integer_contract::signedDot4(a11.y, w1.y, h1);
                                            h0 = rocm_integer_contract::signedDot4(a01.z, w1.z, h0);
                                            h1 = rocm_integer_contract::signedDot4(a11.z, w1.z, h1);
                                            h0 = rocm_integer_contract::signedDot4(a01.w, w1.w, h0);
                                            h1 = rocm_integer_contract::signedDot4(a11.w, w1.w, h1);
                                            acc[r0][C.value] = device_fp32_contract::add(
                                                acc[r0][C.value], device_native_quantised_contract::dualScaleBlock(l0, h0, slo, shi, sc0));
                                            if (has1)
                                            {
                                                acc[r0 + 1][C.value] = device_fp32_contract::add(
                                                    acc[r0 + 1][C.value], device_native_quantised_contract::dualScaleBlock(l1, h1, slo, shi, sc1));
                                            }
                                        }
                                    });
                                }
                                else if (kind == kKindSingleAsym)
                                {
                                    const std::int32_t sa0 = (u->sAsum[kb][rl0][0] + u->sAsum[kb][rl0][1]) +
                                                             (u->sAsum[kb][rl0][2] + u->sAsum[kb][rl0][3]);
                                    const std::int32_t sa1 = has1
                                        ? ((u->sAsum[kb][rl1][0] + u->sAsum[kb][rl1][1]) +
                                           (u->sAsum[kb][rl1][2] + u->sAsum[kb][rl1][3]))
                                        : 0;
                                    staticFor<4>([&](auto C) {
                                        const int lc = C.value * 16 + tx;
                                        if (n0 + lc < N)
                                        {
                                            const int4 w0 = u->sWLo[kb][lc], w1 = u->sWHi[kb][lc];
                                            const float slo = u->sWsLo[kb][lc], mlo = u->sWmLo[kb][lc];
                                            std::int32_t dlo0 = 0, dhi0 = 0, dlo1 = 0, dhi1 = 0;
                                            dotLoHi(a00, a01, w0, w1, dlo0, dhi0);
                                            float c0 = device_native_quantised_contract::singleScaleBlock(dlo0 + dhi0, slo, sc0);
                                            c0 = device_native_quantised_contract::accumulate(
                                                c0, device_native_quantised_contract::singleScaleCorrection(sa0, mlo, sc0));
                                            acc[r0][C.value] = device_fp32_contract::add(acc[r0][C.value], c0);
                                            if (has1)
                                            {
                                                dotLoHi(a10, a11, w0, w1, dlo1, dhi1);
                                                float c1 = device_native_quantised_contract::singleScaleBlock(dlo1 + dhi1, slo, sc1);
                                                c1 = device_native_quantised_contract::accumulate(
                                                    c1, device_native_quantised_contract::singleScaleCorrection(sa1, mlo, sc1));
                                                acc[r0 + 1][C.value] = device_fp32_contract::add(acc[r0 + 1][C.value], c1);
                                            }
                                        }
                                    });
                                }
                                else
                                {
                                    // DualAsym (Q2_K) or IQ1_M
                                    staticFor<4>([&](auto C) {
                                        const int lc = C.value * 16 + tx;
                                        if (n0 + lc < N)
                                        {
                                            const int4 w0 = u->sWLo[kb][lc], w1 = u->sWHi[kb][lc];
                                            const float slo = u->sWsLo[kb][lc], shi = u->sWsHi[kb][lc];
                                            const float mlo = u->sWmLo[kb][lc], mhi = u->sWmHi[kb][lc];
                                            const std::uint32_t fqh = u->sWf[kb][lc];
                                            staticFor<2>([&](auto R) {
                                                if (R.value == 0 || has1)
                                                {
                                                    const int rl = (R.value == 0) ? rl0 : rl1;
                                                    const int4 aa0 = (R.value == 0) ? a00 : a10;
                                                    const int4 aa1 = (R.value == 0) ? a01 : a11;
                                                    const float asc = (R.value == 0) ? sc0 : sc1;
                                                    std::int32_t dlo = 0, dhi = 0;
                                                    dotLoHi(aa0, aa1, w0, w1, dlo, dhi);
                                                    float c = device_native_quantised_contract::dualScaleBlock(dlo, dhi, slo, shi, asc);
                                                    const std::int32_t sg0 = u->sAsum[kb][rl][0], sg1 = u->sAsum[kb][rl][1];
                                                    const std::int32_t sg2 = u->sAsum[kb][rl][2], sg3 = u->sAsum[kb][rl][3];
                                                    if (kind == kKindDualAsym)
                                                    {
                                                        c = device_native_quantised_contract::accumulate(
                                                            c, device_native_quantised_contract::dualScaleCorrection(
                                                                   sg0 + sg1, sg2 + sg3, mlo, mhi, asc));
                                                    }
                                                    else
                                                    {
                                                        constexpr float kIQ1MDelta = 0.125f;
                                                        const std::uint8_t qh0 = static_cast<std::uint8_t>(fqh & 0xFFu);
                                                        const std::uint8_t qh1 = static_cast<std::uint8_t>((fqh >> 8u) & 0xFFu);
                                                        const float d0 = (qh0 & 0x08u) ? -kIQ1MDelta : kIQ1MDelta;
                                                        const float d1 = (qh0 & 0x80u) ? -kIQ1MDelta : kIQ1MDelta;
                                                        const float d2 = (qh1 & 0x08u) ? -kIQ1MDelta : kIQ1MDelta;
                                                        const float d3 = (qh1 & 0x80u) ? -kIQ1MDelta : kIQ1MDelta;
                                                        c = device_native_quantised_contract::accumulate(
                                                            c, device_native_quantised_contract::iq1MDeltaCorrection(
                                                                   sg0, sg1, sg2, sg3, d0, d1, d2, d3, slo, shi, asc));
                                                    }
                                                    acc[r0 + R.value][C.value] = device_fp32_contract::add(acc[r0 + R.value][C.value], c);
                                                }
                                            });
                                        }
                                    });
                                }
                            }
                        });
                    }
                }
                __syncthreads();
            }

            if (r_cnt > 0)
            {
                staticFor<4>([&](auto R) {
                    if (R.value < r_cnt)
                    {
                        const int gm = m0 + r_base + R.value;
                        staticFor<4>([&](auto C) {
                            const int gn = n0 + C.value * 16 + tx;
                            if (gn < N)
                            {
                                if constexpr (SplitQGate)
                                {
                                    const int head = gn >> 9;
                                    const int within = gn & 511;
                                    if (within < 256)
                                        C_primary[static_cast<std::size_t>(gm) * qCols + head * 256 + within] = acc[R.value][C.value];
                                    else
                                        C_gate[static_cast<std::size_t>(gm) * qCols + head * 256 + (within - 256)] = acc[R.value][C.value];
                                }
                                else
                                {
                                    C_primary[(static_cast<std::size_t>(sk_id) * total_m_stride + gm) * N + gn] = acc[R.value][C.value];
                                }
                            }
                        });
                    }
                });
            }
        }
    }

    /**
     * @brief Universal all-19-codebook 32x64 two-term (p+r) LDS-staged HC_Up GEMM (256 threads).
     *
     * Uses hoisted matrix-uniform `kind`, vectorized weight decode, and 2x4 register microtile
     * (`16x16` grid: 2 rows x 4 cols x 2 terms = 16 accumulators, 0 bank conflicts, 0B spills).
     */
    __device__ __forceinline__ void phaseUniversalHCUp32x64(
        void *__restrict__ raw_smem,
        rocm_q8_residual::NativeDecoder &decoder,
        const int8_t *__restrict__ pBase,
        const float *__restrict__ pScBase,
        const int8_t *__restrict__ rBase,
        const float *__restrict__ rScBase,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ read_logits_out,
        int M, int N4, int bpr)
    {
        auto *u = reinterpret_cast<UniversalGemmShared *>(raw_smem);
        const std::uint32_t kind = __builtin_amdgcn_readfirstlane(codebookContributionKind(W.codebook_id));
        const bool need_sum = (kind != kKindSingleSym && kind != kKindDualSym);
        const int m_tiles = (M + 31) >> 5;
        const int n_tiles = (N4 + 63) >> 6;
        const int total_tiles = m_tiles * n_tiles;
        const int tid = static_cast<int>(threadIdx.x);
        const int ty = tid >> 4;  // 0..15 (2 rows per thread)
        const int tx = tid & 15;  // 0..15 (4 cols per thread: C*16 + tx)
        constexpr std::int32_t ones = 0x01010101;

        #pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(gridDim.x))
        {
            const int mt = tile % m_tiles;
            const int nt = tile / m_tiles;
            const int m0 = mt << 5;
            const int n0 = nt << 6;
            const int r0 = ty * 2;
            const bool r0_ok = (m0 + r0 < M);
            const bool r1_ok = (m0 + r0 + 1 < M);

            float s0[2][4], s1[2][4];
            staticFor<2>([&](auto R) {
                staticFor<4>([&](auto C) { s0[R.value][C.value] = 0.0f; s1[R.value][C.value] = 0.0f; });
            });

            #pragma unroll 1
            for (int b = 0; b < bpr; ++b)
            {
                if (tid < 128)
                {
                    const int term = tid >> 6; // 0 = p, 1 = r
                    const int sub = tid & 63;
                    const int ar = sub >> 1;   // 0..31
                    const int ah = sub & 1;    // 0..1
                    if ((m0 + ar) < M)
                    {
                        const std::size_t alin =
                            static_cast<std::size_t>(m0 + ar) * static_cast<std::size_t>(bpr) +
                            static_cast<std::size_t>(b);
                        const int8_t *src = (term == 0) ? pBase : rBase;
                        const float *sc_src = (term == 0) ? pScBase : rScBase;
                        const int4 av = reinterpret_cast<const int4 *>(src + alin * 32u)[ah];
                        u->sA[term][ar][ah] = av;
                        if (need_sum)
                        {
                            u->sAsum[term][ar][ah * 2 + 0] = rocm_integer_contract::signedDot4(
                                av.y, ones, rocm_integer_contract::signedDot4(av.x, ones, 0));
                            u->sAsum[term][ar][ah * 2 + 1] = rocm_integer_contract::signedDot4(
                                av.w, ones, rocm_integer_contract::signedDot4(av.z, ones, 0));
                        }
                        if (ah == 0)
                            u->sAs[term][ar] = sc_src[alin];
                    }
                }
                else if (tid < 192)
                {
                    const int wc = tid - 128;
                    if ((n0 + wc) < N4)
                    {
                        const UniversalDecodedBlock blk = decodeUniversalWeightBlock(
                            decoder, W, static_cast<std::uint32_t>(b),
                            static_cast<std::uint32_t>(n0 + wc), static_cast<std::uint32_t>(N4));
                        u->sWLo[0][wc] = make_int4(blk.w[0], blk.w[1], blk.w[2], blk.w[3]);
                        u->sWHi[0][wc] = make_int4(blk.w[4], blk.w[5], blk.w[6], blk.w[7]);
                        u->sWsLo[0][wc] = blk.s_lo;
                        if (kind >= kKindDualSym) u->sWsHi[0][wc] = blk.s_hi;
                        if (kind == kKindSingleAsym || kind == kKindDualAsym) u->sWmLo[0][wc] = blk.m_lo;
                        if (kind == kKindDualAsym) u->sWmHi[0][wc] = blk.m_hi;
                        if (kind == kKindIQ1M) u->sWf[0][wc] = blk.flags_qh;
                    }
                }
                __syncthreads();

                if (r0_ok)
                {
                    staticFor<2>([&](auto R) {
                        if (R.value == 0 || r1_ok)
                        {
                            const int rl = r0 + R.value;
                            const int4 p0 = u->sA[0][rl][0], p1 = u->sA[0][rl][1];
                            const float psc = u->sAs[0][rl];
                            const int4 q0 = u->sA[1][rl][0], q1 = u->sA[1][rl][1];
                            const float rsc = u->sAs[1][rl];

                            if (kind == kKindSingleSym)
                            {
                                staticFor<4>([&](auto C) {
                                    const int lc = C.value * 16 + tx;
                                    if (n0 + lc < N4)
                                    {
                                        const int4 w0 = u->sWLo[0][lc], w1 = u->sWHi[0][lc];
                                        const float slo = u->sWsLo[0][lc];
                                        std::int32_t dlo0 = 0, dhi0 = 0, dlo1 = 0, dhi1 = 0;
                                        dotLoHi(p0, p1, w0, w1, dlo0, dhi0);
                                        dotLoHi(q0, q1, w0, w1, dlo1, dhi1);
                                        s0[R.value][C.value] = device_fp32_contract::add(
                                            s0[R.value][C.value], device_native_quantised_contract::singleScaleBlock(dlo0 + dhi0, slo, psc));
                                        s1[R.value][C.value] = device_fp32_contract::add(
                                            s1[R.value][C.value], device_native_quantised_contract::singleScaleBlock(dlo1 + dhi1, slo, rsc));
                                    }
                                });
                            }
                            else if (kind == kKindDualSym)
                            {
                                staticFor<4>([&](auto C) {
                                    const int lc = C.value * 16 + tx;
                                    if (n0 + lc < N4)
                                    {
                                        const int4 w0 = u->sWLo[0][lc], w1 = u->sWHi[0][lc];
                                        const float slo = u->sWsLo[0][lc], shi = u->sWsHi[0][lc];
                                        std::int32_t dlo0 = 0, dhi0 = 0, dlo1 = 0, dhi1 = 0;
                                        dotLoHi(p0, p1, w0, w1, dlo0, dhi0);
                                        dotLoHi(q0, q1, w0, w1, dlo1, dhi1);
                                        s0[R.value][C.value] = device_fp32_contract::add(
                                            s0[R.value][C.value], device_native_quantised_contract::dualScaleBlock(dlo0, dhi0, slo, shi, psc));
                                        s1[R.value][C.value] = device_fp32_contract::add(
                                            s1[R.value][C.value], device_native_quantised_contract::dualScaleBlock(dlo1, dhi1, slo, shi, rsc));
                                    }
                                });
                            }
                            else
                            {
                                staticFor<4>([&](auto C) {
                                    const int lc = C.value * 16 + tx;
                                    if (n0 + lc < N4)
                                    {
                                        const int4 w0 = u->sWLo[0][lc], w1 = u->sWHi[0][lc];
                                        UniversalDecodedBlock blk{};
                                        blk.w[0] = w0.x; blk.w[1] = w0.y; blk.w[2] = w0.z; blk.w[3] = w0.w;
                                        blk.w[4] = w1.x; blk.w[5] = w1.y; blk.w[6] = w1.z; blk.w[7] = w1.w;
                                        blk.s_lo = u->sWsLo[0][lc];
                                        blk.s_hi = u->sWsHi[0][lc];
                                        blk.m_lo = u->sWmLo[0][lc];
                                        blk.m_hi = u->sWmHi[0][lc];
                                        blk.flags_qh = (kind << 16u) | (u->sWf[0][lc] & 0xFFFFu);
                                        s0[R.value][C.value] = device_fp32_contract::add(
                                            s0[R.value][C.value], universalBlockContributionInlineSums(p0, p1, psc, blk));
                                        s1[R.value][C.value] = device_fp32_contract::add(
                                            s1[R.value][C.value], universalBlockContributionInlineSums(q0, q1, rsc, blk));
                                    }
                                });
                            }
                        }
                    });
                }
                __syncthreads();
            }

            if (r0_ok)
            {
                staticFor<2>([&](auto R) {
                    if (R.value == 0 || r1_ok)
                    {
                        const int gm = m0 + r0 + R.value;
                        staticFor<4>([&](auto C) {
                            const int gn = n0 + C.value * 16 + tx;
                            if (gn < N4)
                            {
                                read_logits_out[static_cast<std::size_t>(gm) * N4 + gn] =
                                    device_fp32_contract::add(s0[R.value][C.value], s1[R.value][C.value]);
                            }
                        });
                    }
                });
            }
        }
    }
} // namespace llaminar2::rocm::prefill_universal

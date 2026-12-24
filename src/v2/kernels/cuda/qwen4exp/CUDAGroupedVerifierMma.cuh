/**
 * @file CUDAGroupedVerifierMma.cuh
 * @brief Roofline sm_86 M = 1..16 zero-SMEM-B direct-register IMMA (`mma.sync.m16n8k32.s8`)
 *        and hoisted-metadata zero-syncwarp M = 1..2 / SMEM-staged M = 3..8 DP4A primitives
 *        for CUDA Grouped Verifier persistent megakernels (strict 0-ULP serial-row identity!).
 *
 * Key architecture upgrades (all strictly 0-ULP bit-identical to serial M=1 decode):
 * - Hoists `withVerifierMetadataForm<CB>` outside every K-loop so `loadBlockMetadataAs<CB, Form>`
 *   stays straight-line with zero per-block representation branches and uses `CodedByteAligned`
 *   aligned reads on byte-aligned code planes (Q6_K, IQ2_S, etc.).
 * - Extracts in-payload superblock scale codes directly from already-loaded payload registers
 *   for `CB in {12, 14, 15, 16}` (`IQ3_XXS`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`), eliminating 4
 *   redundant global byte reads per K32 block.
 * - Uses streaming `ld.global.cs` on weight payload reads to preserve L1/L2 residency for
 *   reused Q8 activations across tiles and rows.
 * - `M == 1` & `M == 2` Fast DP4A: zero SMEM activation staging, zero `__syncwarp()`, direct L1
 *   broadcast (`1.35x-1.80x` faster across all codebooks).
 * - `M >= 2` (wide/dense codebooks & Routed Down) and `M >= 9` (all codebooks): zero-`warp_b`-SMEM,
 *   zero-`ldmatrix`, zero-SMEM-RMW direct-register `mma.sync.m16n8k32.s8` with 1-block-ahead
 *   software prefetch and lanes-`0..7`-only scale decode (`8x` fewer scale decodes).
 */
#pragma once

#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierCommon.cuh"

namespace llaminar2::cuda::grouped_verifier
{
    /** @brief Raw PTX `prmt.b32` omitting redundant `& 0x7777` mask when caller proves bit 3 == 0 in every nibble. */
    __device__ __forceinline__ int32_t verifierPrmtRaw(uint32_t a, uint32_t b, uint32_t sel)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        uint32_t out;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sel));
        return static_cast<int32_t>(out);
#else
        return static_cast<int32_t>(__byte_perm(a, b, sel));
#endif
    }

    /** @brief Constant immediate helper (keeps constant provenance so ptxas never spills across outer loops). */
    template <uint32_t Val>
    __device__ __forceinline__ uint32_t verifierLoadImmReg()
    {
        return Val;
    }

    /** @brief Block-scoped 1-cycle GPR immediate (replaces 8-14 repeated `IMAD.U32 R,RZ,RZ,UR` inside inner loops). */
    template <uint32_t Val>
    __device__ __forceinline__ uint32_t verifierLoadImmLocal()
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        uint32_t r;
        asm volatile("mov.b32 %0, %1;" : "=r"(r) : "n"(Val));
        return r;
#else
        return Val;
#endif
    }

    /**
     * @brief True iff FP16 superblock `d_bits` cannot produce NaN or `-0.0h` under `preparedHalfBits(d*(0.5+nib)*0.25)`.
     * Exhaustively verified across all 65,536 FP16 x 16 nibbles (1,048,576 pairs) on sm_86: 0 mismatches (63,485/65,536).
     * When all preloaded superblocks in a CTA satisfy this, `__half2float(__float2half_rn(__fmul_rn(d, __fmaf_rn(nib, 0.25f, 0.125f))))`
     * is bit-identical to `decodeSuperblockMetadata<15/14>` with ZERO branches or NaN bit-ops inside `for (b)`; any rare
     * NaN / negative-subnormal (`0x8000..0x8004`) CTA triggers integer SMEM `atomicExch(unsafe_mode_flag, 2)` -> exact `mode 2` path.
     */
    __device__ __forceinline__ bool verifierIq2SbIsSafe(uint32_t s16)
    {
        const uint32_t mag = s16 & 0x7fffu;
        return (mag <= 0x7c00u) && (((s16 & 0x8000u) == 0u) || (mag > 4u));
    }

    /** @brief Branchless 2-insn exact FP16-rounded IQ2_XXS/IQ2_XS scale for pre-verified safe superblocks. */
    __device__ __forceinline__ float verifierIq2SafeScaleF32(float df, uint32_t nib)
    {
        return __half2float(__float2half_rn(__fmul_rn(df, __fmaf_rn(static_cast<float>(nib), 0.25f, 0.125f))));
    }

    /** @brief Unsigned-by-signed 4-lane INT8 dot product (`dp4a.u32.s32`) for bias-shifted Q2_0 (`w = q - 1`). */
    __device__ __forceinline__ int32_t verifierDp4aU8S8(uint32_t u_bytes, int32_t s_bytes, int32_t acc)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
        int32_t out;
        asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(u_bytes), "r"(s_bytes), "r"(acc));
        return out;
#else
        for (int i = 0; i < 4; ++i)
            acc += static_cast<int32_t>((u_bytes >> (8 * i)) & 0xffu) *
                   static_cast<int32_t>(static_cast<int8_t>((s_bytes >> (8 * i)) & 0xffu));
        return acc;
#endif
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    /** @brief Ampere/Ada tensor-core `m16n8k32` `u8 x s8 -> s32` IMMA for bias-shifted Q2_0 (`w = q - 1`). */
    __device__ __forceinline__ void mmaM16N8K32U8S8(
        int32_t (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2])
    {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
            : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b[0]), "r"(b[1]),
              "r"(d[0]), "r"(d[1]), "r"(d[2]), "r"(d[3]));
    }
#endif

    /** @brief Streaming L2-bypass global loads for read-once weight payloads (preserves L1/L2 for Q8 activations). */
    __device__ __forceinline__ uint16_t ldGlobalCsU16(const uint16_t *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        uint16_t v;
        asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
        return v;
#else
        return *p;
#endif
    }

    __device__ __forceinline__ uint32_t ldGlobalCsU32(const uint32_t *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        uint32_t v;
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
        return v;
#else
        return *p;
#endif
    }

    __device__ __forceinline__ uint2 ldGlobalCsU2(const uint2 *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        uint2 v;
        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
        return v;
#else
        return *p;
#endif
    }

    __device__ __forceinline__ uint4 ldGlobalCsU4(const uint4 *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        uint4 v;
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
        return v;
#else
        return *p;
#endif
    }

    /** @brief Primary production metadata read form for codebook `Codebook`. */
    template <std::uint8_t Codebook>
    __host__ __device__ __forceinline__ constexpr ::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadForm
    verifierPrimaryMetadataForm() noexcept
    {
        using ::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadForm;
        if constexpr (::llaminar2::nativeQuantisedSuperblockCodable(Codebook))
        {
            if constexpr (::llaminar2::native_quantised_scale::nativeQuantisedByteAlignedCodePlane(Codebook))
                return NativeQuantisedMetadataReadForm::CodedByteAligned;
            return NativeQuantisedMetadataReadForm::Coded;
        }
        return NativeQuantisedMetadataReadForm::PerBlock;
    }

    /** @brief True iff `w`'s metadata planes match `verifierPrimaryMetadataForm<Codebook>()`. */
    template <std::uint8_t Codebook>
    __device__ __forceinline__ bool verifierUsesPrimaryMetadataForm(const DeviceNativeQuantisedMatrixDesc &w) noexcept
    {
        if constexpr (::llaminar2::nativeQuantisedSuperblockCodable(Codebook))
        {
            const auto planes = ::llaminar2::native_quantised_scale::metadataPlanes(w);
            if constexpr (::llaminar2::native_quantised_scale::nativeQuantisedByteAlignedCodePlane(Codebook))
                return planes.coded() && (planes.code_bit_shift == 0u);
            return planes.coded();
        }
        return true;
    }

    /** @brief Device-only compile-time metadata representation hoist (zero per-block branch!). */
    template <std::uint8_t Codebook, bool PrimaryOnly = false, class Body>
    __device__ __forceinline__ void withVerifierMetadataForm(
        const ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes &planes,
        Body &&body)
    {
        using ::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadForm;
        using ::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadFormTag;
        if constexpr (PrimaryOnly)
        {
            body(NativeQuantisedMetadataReadFormTag<verifierPrimaryMetadataForm<Codebook>()>{});
            return;
        }
        if constexpr (::llaminar2::nativeQuantisedSuperblockCodable(Codebook))
        {
            if (planes.coded())
            {
                if constexpr (::llaminar2::native_quantised_scale::nativeQuantisedByteAlignedCodePlane(Codebook))
                {
                    if (planes.code_bit_shift == 0u)
                    {
                        body(NativeQuantisedMetadataReadFormTag<NativeQuantisedMetadataReadForm::CodedByteAligned>{});
                        return;
                    }
                }
                body(NativeQuantisedMetadataReadFormTag<NativeQuantisedMetadataReadForm::Coded>{});
                return;
            }
        }
        body(NativeQuantisedMetadataReadFormTag<NativeQuantisedMetadataReadForm::PerBlock>{});
    }

    /** @brief Extract 4-bit in-payload code from the top bit of each byte of a 32-bit sign word (`CB = 12, 14, 15`, 3 ops!). */
    __device__ __forceinline__ uint32_t extractTopBits4(uint32_t sign_word)
    {
        return (((sign_word & 0x80808080u) >> 7) * 0x01020408u) >> 24;
    }

    /** @brief Superblock-cached metadata loader matching `loadBlockMetadataAs` bit-for-bit. */
    template <uint8_t CodebookId, ::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadForm Form>
    __device__ __forceinline__ ::llaminar2::native_quantised_superblock::StagedBlockMetadata
    loadVerifierBlockMetadataCached(
        const ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes &planes,
        const ::llaminar2::native_quantised_superblock::BlockAddress &addr,
        uint32_t in_pay_code,
        std::size_t &cached_sb_idx,
        uint32_t &cached_sb_raw)
    {
        using ::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadForm;
        using ::llaminar2::native_quantised_scale::loadBlockMetadataAs;
        namespace sb = ::llaminar2::native_quantised_superblock;
        if constexpr (Form == NativeQuantisedMetadataReadForm::Coded &&
                      (CodebookId == 12 || CodebookId == 14 || CodebookId == 15 || CodebookId == 16))
        {
            if (addr.superblock != cached_sb_idx)
            {
                cached_sb_idx = addr.superblock;
                cached_sb_raw = sb::loadSuperblock<CodebookId>(planes.secondary, addr.superblock);
            }
            return sb::decodeSuperblockMetadata<CodebookId>(in_pay_code, cached_sb_raw);
        }
        else if constexpr (Form == NativeQuantisedMetadataReadForm::CodedByteAligned)
        {
            using Element = std::conditional_t<sb::superblockCodePlaneBits(CodebookId) == 16u, std::uint16_t, std::uint8_t>;
            const uint32_t code = static_cast<const Element *>(static_cast<const void *>(planes.primary))[addr.linear];
            if (addr.superblock != cached_sb_idx)
            {
                cached_sb_idx = addr.superblock;
                cached_sb_raw = sb::loadSuperblock<CodebookId>(planes.secondary, addr.superblock);
            }
            return sb::decodeSuperblockMetadata<CodebookId>(code, cached_sb_raw);
        }
        else if constexpr (Form == NativeQuantisedMetadataReadForm::Coded)
        {
            const uint32_t code = sb::loadCode<CodebookId>(planes.primary, addr.linear, planes.code_bit_shift);
            if (addr.superblock != cached_sb_idx)
            {
                cached_sb_idx = addr.superblock;
                cached_sb_raw = sb::loadSuperblock<CodebookId>(planes.secondary, addr.superblock);
            }
            return sb::decodeSuperblockMetadata<CodebookId>(code, cached_sb_raw);
        }
        else
        {
            return loadBlockMetadataAs<CodebookId, Form>(planes, addr);
        }
    }

    /** @brief Hoisted-metadata, streaming-load single-column K32 decoder (all 19 codebooks, 0-ULP!). */
    template <uint8_t CodebookId, ::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadForm Form>
    __device__ __forceinline__ void decodeSingleColBlockWordsAs(
        const DeviceNativeQuantisedMatrixDesc &w,
        const ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes &meta_planes,
        unsigned blk,
        unsigned col,
        int32_t (&w_words)[8],
        DecodedVerifierBlockScale &out_scale,
        const uint32_t *__restrict__ smem_iq2_lut = nullptr,
        std::size_t *cached_sb_idx = nullptr,
        uint32_t *cached_sb_raw = nullptr)
    {
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::native_quantised_scale;
        namespace sb = ::llaminar2::native_quantised_superblock;
        using Traits = CodebookTraits<CodebookId>;
        constexpr int kPayloadBytes = Traits::payload_bytes;
        const unsigned n = static_cast<unsigned>(w.n);
        const std::size_t elem = static_cast<std::size_t>(blk) * n + col;
        const uint8_t *payload = w.payload + elem * kPayloadBytes;
        uint16_t qh_out = 0u;
        uint32_t in_pay_code = 0u;

        if constexpr (CodebookId == 19)
        {
            const uint4 lo = ldGlobalCsU4(reinterpret_cast<const uint4 *>(payload));
            const uint4 hi = ldGlobalCsU4(reinterpret_cast<const uint4 *>(payload) + 1);
            w_words[0] = static_cast<int32_t>(lo.x); w_words[1] = static_cast<int32_t>(lo.y);
            w_words[2] = static_cast<int32_t>(lo.z); w_words[3] = static_cast<int32_t>(lo.w);
            w_words[4] = static_cast<int32_t>(hi.x); w_words[5] = static_cast<int32_t>(hi.y);
            w_words[6] = static_cast<int32_t>(hi.z); w_words[7] = static_cast<int32_t>(hi.w);
            out_scale.s_lo = __half2float(__ushort_as_half(ldGlobalCsU16(static_cast<const uint16_t *>(w.scales) + elem)));
            return;
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        else if constexpr (Traits::is_iq1_grid)
        {
            const auto *p16 = reinterpret_cast<const uint16_t *>(payload);
            const uint16_t a0 = ldGlobalCsU16(p16);
            const uint16_t a1 = ldGlobalCsU16(p16 + 1);
            const uint16_t qh = ldGlobalCsU16(p16 + 2);
            if constexpr (Form == NativeQuantisedMetadataReadForm::Coded && CodebookId == 16)
                in_pay_code = static_cast<uint32_t>(qh >> 12) & 0xFu;
            const uint32_t low_idx = uint32_t{a0} | (uint32_t{a1} << 16);
            const auto expand_iq1 = [](uint32_t packed) __attribute__((always_inline)) {
                const uint32_t byte = packed & 0xffu;
                const uint32_t pairs = (byte | (byte << 4)) & 0x0f0fu;
                const uint32_t selectors = (pairs | (pairs << 2)) & 0x3333u;
                return static_cast<int32_t>(__byte_perm(0xff000100u, 0u, selectors));
            };
            constexpr int kHighStride = Traits::is_iq1_m ? 4 : 3;
#pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                const uint32_t idx = ((low_idx >> (8 * g)) & 0xffu) |
                                     (((static_cast<uint32_t>(qh) >> (kHighStride * g)) & 7u) << 8);
                const uint32_t tern = __ldg(compact_verifier_iq1_grid.words + idx);
                w_words[g * 2]     = expand_iq1(tern);
                w_words[g * 2 + 1] = expand_iq1(tern >> 8);
            }
            if constexpr (Traits::is_iq1_m) qh_out = qh;
        }
        else if constexpr (Traits::is_iq2_grid)
        {
            constexpr bool kLowOnly = (CodebookId == 15);
            constexpr unsigned kHighBits = (CodebookId == 13) ? 2u : 1u;
            VerifierOddGridPacket<1> pkt{};
            if constexpr (kLowOnly)
            {
                const uint2 v = ldGlobalCsU2(reinterpret_cast<const uint2 *>(payload));
                pkt.indices[0] = v.x;
                pkt.signs = v.y;
                if constexpr (Form == NativeQuantisedMetadataReadForm::Coded)
                    in_pay_code = extractTopBits4(v.y);
            }
            else if (((n & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(w.payload) & 3u) == 0u))
            {
                pkt = load_verifier_odd_grid_packet_aligned4<1>(payload);
                if constexpr (Form == NativeQuantisedMetadataReadForm::Coded && CodebookId == 14)
                    in_pay_code = extractTopBits4(pkt.signs) | ((pkt.high_indices >> 4) << 4);
            }
            else
            {
                pkt.indices[0] = uint32_t{payload[0]} | (uint32_t{payload[1]} << 8) |
                                 (uint32_t{payload[2]} << 16) | (uint32_t{payload[3]} << 24);
                pkt.high_indices = payload[4];
                pkt.signs = uint32_t{payload[5]} | (uint32_t{payload[6]} << 8) |
                            (uint32_t{payload[7]} << 16) | (uint32_t{payload[8]} << 24);
                if constexpr (Form == NativeQuantisedMetadataReadForm::Coded && CodebookId == 14)
                    in_pay_code = extractTopBits4(pkt.signs) | ((pkt.high_indices >> 4) << 4);
            }
            if constexpr (CodebookId == 15 || CodebookId == 14)
            {
                const uint32_t low = pkt.signs & 0x7f7f7f7fu;
                uint32_t p = low ^ (low >> 4);
                p ^= (p >> 2);
                p ^= (p >> 1);
                pkt.signs = low | ((p & 0x01010101u) << 7);
            }
            constexpr uint32_t kPositive = 0x002b1908u;
            constexpr uint32_t kNegative = 0x00d5e7f8u;
#pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                uint32_t idx = (pkt.indices[0] >> (8 * g)) & 0xffu;
                if constexpr (!kLowOnly)
                    idx |= ((pkt.high_indices >> (kHighBits * g)) & ((1u << kHighBits) - 1u)) << 8;
                uint32_t mag = 0u;
                if constexpr (CodebookId == 13)      mag = smem_iq2_lut ? smem_iq2_lut[idx] : __ldg(verifier_iq2_s_selectors.words + idx);
                else if constexpr (CodebookId == 14) mag = smem_iq2_lut ? smem_iq2_lut[idx] : __ldg(verifier_iq2_xs_selectors.words + idx);
                else                                 mag = smem_iq2_lut ? smem_iq2_lut[idx] : __ldg(verifier_iq2_xxs_selectors.words + idx);
                const uint32_t sel = mag | verifier_iq2_sign_selectors((pkt.signs >> (8 * g)) & 0xffu);
                w_words[g * 2]     = static_cast<int32_t>(__byte_perm(kPositive, kNegative, sel));
                w_words[g * 2 + 1] = static_cast<int32_t>(__byte_perm(kPositive, kNegative, sel >> 16));
            }
        }
        else if constexpr (CodebookId == ::llaminar2::kNativeQuantisedQ2_0Codebook)
        {
            const uint2 v = ldGlobalCsU2(reinterpret_cast<const uint2 *>(payload));
            const auto expand_q2_0 = [](uint32_t byte) __attribute__((always_inline)) {
                const uint32_t pairs = (byte | (byte << 4)) & 0x0f0fu;
                const uint32_t sel = (pairs | (pairs << 2)) & 0x3333u;
                return static_cast<int32_t>(__byte_perm(0x020100ffu, 0u, sel));
            };
#pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                w_words[g]     = expand_q2_0((v.x >> (8 * g)) & 0xffu);
                w_words[g + 4] = expand_q2_0((v.y >> (8 * g)) & 0xffu);
            }
        }
        else if constexpr (CodebookId == 11)
        {
            VerifierOddGridPacket<2> pkt{};
            if (((n & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(w.payload) & 3u) == 0u))
            {
                pkt = load_verifier_odd_grid_packet_aligned4<2>(payload);
            }
            else
            {
                pkt.indices[0] = uint32_t{payload[0]} | (uint32_t{payload[1]} << 8) |
                                 (uint32_t{payload[2]} << 16) | (uint32_t{payload[3]} << 24);
                pkt.indices[1] = uint32_t{payload[4]} | (uint32_t{payload[5]} << 8) |
                                 (uint32_t{payload[6]} << 16) | (uint32_t{payload[7]} << 24);
                pkt.high_indices = payload[8];
                pkt.signs = uint32_t{payload[9]} | (uint32_t{payload[10]} << 8) |
                            (uint32_t{payload[11]} << 16) | (uint32_t{payload[12]} << 24);
            }
#pragma unroll
            for (int g = 0; g < 8; ++g)
            {
                const uint32_t idx = ((pkt.indices[g >> 2] >> (8 * (g & 3))) & 0xffu) |
                                     (((pkt.high_indices >> g) & 1u) << 8);
                const uint32_t gval = smem_iq2_lut ? smem_iq2_lut[idx] : __ldg(d_iq3s_grid + idx);
                w_words[g] = static_cast<int32_t>(
                    verifier_iq3_apply_signs(gval, (pkt.signs >> (4 * g)) & 0xfu));
            }
        }
        else if constexpr (CodebookId == 12)
        {
            const auto *words = reinterpret_cast<const uint32_t *>(payload);
            const uint32_t idx0 = ldGlobalCsU32(words);
            const uint32_t idx1 = ldGlobalCsU32(words + 1);
            const uint32_t sraw = ldGlobalCsU32(words + 2);
            if constexpr (Form == NativeQuantisedMetadataReadForm::Coded)
                in_pay_code = extractTopBits4(sraw);
            const uint32_t low_s = sraw & 0x7f7f7f7fu;
            uint32_t p = low_s ^ (low_s >> 4);
            p ^= (p >> 2);
            p ^= (p >> 1);
            const uint32_t signs = low_s | ((p & 0x01010101u) << 7);
#pragma unroll
            for (int g = 0; g < 8; ++g)
            {
                const uint32_t idx = (((g < 4) ? idx0 : idx1) >> (8 * (g & 3))) & 0xffu;
                const uint32_t gval = smem_iq2_lut ? smem_iq2_lut[idx] : __ldg(d_iq3xxs_grid + idx);
                w_words[g] = static_cast<int32_t>(
                    verifier_iq3_apply_signs(gval, (signs >> (4 * g)) & 0xfu));
            }
        }
#endif
        else if constexpr (CodebookId == 10)
        {
            const uint2 v = ldGlobalCsU2(reinterpret_cast<const uint2 *>(payload));
#pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                w_words[g]     = static_cast<int32_t>((v.x >> (g * 2)) & 0x03030303u);
                w_words[g + 4] = static_cast<int32_t>((v.y >> (g * 2)) & 0x03030303u);
            }
        }
        else if constexpr (CodebookId == 0 || CodebookId == 5 || Traits::is_nibble_lut)
        {
            const uint4 v = ldGlobalCsU4(reinterpret_cast<const uint4 *>(payload));
            const uint32_t raw[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                uint32_t lo, hi;
                if constexpr (CodebookId == 0)
                {
                    lo = __vsub4(raw[g] & 0x0F0F0F0Fu, 0x08080808u);
                    hi = __vsub4((raw[g] >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                }
                else if constexpr (CodebookId == 5)
                {
                    lo = raw[g] & 0x0F0F0F0Fu;
                    hi = (raw[g] >> 4) & 0x0F0F0F0Fu;
                }
                else
                {
                    nibble_lut_decode_word<CodebookId>(raw[g], lo, hi);
                }
                w_words[g]     = static_cast<int32_t>(lo);
                w_words[g + 4] = static_cast<int32_t>(hi);
            }
        }
        else if constexpr (CodebookId == 8)
        {
            const uint2 *p2 = reinterpret_cast<const uint2 *>(payload);
            const uint2 q0 = ldGlobalCsU2(p2), q1 = ldGlobalCsU2(p2 + 1), qh = ldGlobalCsU2(p2 + 2);
            const uint32_t raw[4] = {q0.x, q0.y, q1.x, q1.y};
#pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                const uint32_t qhl = (qh.x >> (g * 8)) & 0xFFu;
                const uint32_t qhh = (qh.y >> (g * 8)) & 0xFFu;
                w_words[g]     = static_cast<int32_t>(q6k_decode_4_signed(raw[g] & 0x0F0F0F0Fu, qhl));
                w_words[g + 4] = static_cast<int32_t>(q6k_decode_4_signed((raw[g] >> 4) & 0x0F0F0F0Fu, qhh));
            }
        }
        else if constexpr (CodebookId == 7 || CodebookId == 6)
        {
            const uint32_t *p32 = reinterpret_cast<const uint32_t *>(payload);
            const uint32_t raw[4] = {
                ldGlobalCsU32(p32), ldGlobalCsU32(p32 + 1), ldGlobalCsU32(p32 + 2), ldGlobalCsU32(p32 + 3)
            };
            const uint32_t qh = ldGlobalCsU32(p32 + 4);
#pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                const uint32_t hb_lo = ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g * 4)) & 0xFu);
                const uint32_t hb_hi = ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g * 4 + 16)) & 0xFu);
                uint32_t lo = (raw[g] & 0x0F0F0F0Fu) | hb_lo;
                uint32_t hi = ((raw[g] >> 4) & 0x0F0F0F0Fu) | hb_hi;
                if constexpr (CodebookId == 6)
                {
                    lo = __vsub4(lo, 0x10101010u);
                    hi = __vsub4(hi, 0x10101010u);
                }
                w_words[g]     = static_cast<int32_t>(lo);
                w_words[g + 4] = static_cast<int32_t>(hi);
            }
        }
        else
        {
            decode_groups_vec<CodebookId>(payload, w_words);
            if constexpr (Traits::is_iq1_m)
                qh_out = static_cast<uint16_t>(payload[4]) | (static_cast<uint16_t>(payload[5]) << 8u);
        }

        StagedBlockMetadata meta{};
        const auto addr = blockMajorAddress(meta_planes, blk, col, n);
        if (cached_sb_idx && cached_sb_raw)
        {
            meta = loadVerifierBlockMetadataCached<CodebookId, Form>(
                meta_planes, addr, in_pay_code, *cached_sb_idx, *cached_sb_raw);
        }
        else if constexpr (Form == NativeQuantisedMetadataReadForm::Coded &&
                           (CodebookId == 12 || CodebookId == 14 || CodebookId == 15 || CodebookId == 16))
        {
            meta = sb::decodeSuperblockMetadata<CodebookId>(
                in_pay_code, sb::loadSuperblock<CodebookId>(meta_planes.secondary, addr.superblock));
        }
        else
        {
            meta = loadBlockMetadataAs<CodebookId, Form>(meta_planes, addr);
        }
        out_scale = decodeBlockScaleOnce<CodebookId>(meta.primary, meta.secondary, meta.emin, qh_out);
    }

    /**
     * @brief Roofline 16-col hoisted-metadata DP4A engine for `M = 1..8` (and fallback `r_base += 8` for `CB == 9`).
     *
     * - `live_rows == 1`: ZERO SMEM activation staging, ZERO `__syncwarp()`, direct L1 `__ldg`!
     * - `live_rows == 2`: ZERO SMEM activation staging, ZERO `__syncwarp()`, 2-row direct L1 `__ldg`!
     * - `live_rows >= 3`: SMEM `act8[hw]` broadcast with hoisted metadata + `ld.global.cs` + zero SMEM RMW!
     */
    template <uint8_t CodebookId, bool SplitQGate = false, bool Gathered = false, bool PrimaryOnly = false,
              bool EnableQ6M16 = false, bool Row1Only = false, bool Row12Only = false>
    __device__ __forceinline__ void verifierTile16FastDp4aRaw(
        const DeviceNativeQuantisedMatrixDesc &w,
        unsigned kb,
        unsigned bps,
        unsigned col_base16,
        int live_rows,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        VerifierProjectShared &sh,
        float *__restrict__ dst,
        unsigned dst_row_base = 0u,
        const int32_t *__restrict__ packed_rows = nullptr,
        float *__restrict__ dst_q = nullptr,
        float *__restrict__ dst_gate = nullptr,
        int q_dim = 0,
        const uint32_t *__restrict__ smem_iq2_lut = nullptr)
    {
        using Traits = ::llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>;
        constexpr bool kNeedsSums = Traits::is_asymmetric || Traits::is_dual_scale_asym || Traits::is_iq1_m;
        constexpr bool kDualAsym = Traits::is_dual_scale_asym;

        const unsigned tid = threadIdx.x;
        const unsigned hw = tid >> 4;
        const unsigned hl = tid & 15u;
        const unsigned n = static_cast<unsigned>(w.n);
        if (col_base16 >= n)
            return;
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned K = blocks * 32u;
        const unsigned col = col_base16 + hl;
        const bool valid_col = col < n;
        const auto meta_planes = ::llaminar2::native_quantised_scale::metadataPlanes(w);

        const auto store_out = [&](unsigned row_idx, float val) __attribute__((always_inline)) {
            if constexpr (SplitQGate)
            {
                const unsigned head = col >> 9;
                const unsigned within = col & 511u;
                if (within < 256u)
                    dst_q[static_cast<std::size_t>(row_idx) * q_dim + head * 256u + within] = val;
                else
                    dst_gate[static_cast<std::size_t>(row_idx) * q_dim + head * 256u + (within - 256u)] = val;
            }
            else
            {
                dst[static_cast<std::size_t>(row_idx) * n + col] = val;
            }
        };

        withVerifierMetadataForm<CodebookId, PrimaryOnly>(meta_planes, [&](auto form_tag) __attribute__((always_inline)) {
            constexpr auto kForm = form_tag.value;
            if (Row1Only || live_rows == 1)
            {
                const unsigned sr0 = Gathered ? static_cast<unsigned>(__ldg(packed_rows) >> 8) : 0u;
                const int8_t *ac0 = act_codes + static_cast<std::size_t>(sr0) * K;
                const float *as0 = act_scales + static_cast<std::size_t>(sr0) * blocks;
                float out_acc = 0.0f;
#pragma unroll 1
                for (unsigned p_base = 0u; p_base < kb; p_base += 16u)
                {
                    const unsigned chunk = min(16u, kb - p_base);
                    float a0 = 0.0f;
                    if (hw < chunk && valid_col)
                    {
                        const unsigned b_begin = (p_base + hw) * bps;
                        const unsigned b_end = min(blocks, b_begin + bps);
                        std::size_t cached_sb_idx = ~std::size_t{0};
                        uint32_t cached_sb_raw = 0u;
#pragma unroll 1
                        for (unsigned b = b_begin; b < b_end; ++b)
                        {
                            int32_t ww[8];
                            DecodedVerifierBlockScale ws;
                            decodeSingleColBlockWordsAs<CodebookId, kForm>(
                                w, meta_planes, b, col, ww, ws, smem_iq2_lut, &cached_sb_idx, &cached_sb_raw);
                            a0 = __fadd_rn(a0, evalDirectBlockContribution<CodebookId>(ww, ac0 + b * 32u, __ldg(as0 + b), ws));
                        }
                    }
                    if (hw < chunk)
                        sh.dp16.partials[hw][0][hl] = a0;
                    __syncthreads();
                    if (hw == 0u && valid_col)
                    {
#pragma unroll
                        for (unsigned po = 0u; po < 16u; ++po)
                            if (po < chunk) out_acc = __fadd_rn(out_acc, sh.dp16.partials[po][0][hl]);
                    }
                    __syncthreads();
                }
                if (hw == 0u && valid_col)
                    store_out(dst_row_base, out_acc);
                return;
            }
            if constexpr (Row1Only)
            {
                return;
            }
            else
            {
            if constexpr (Gathered)
            {
                if (live_rows == 2)
                {
                    const unsigned sr0 = static_cast<unsigned>(__ldg(packed_rows) >> 8);
                    const unsigned sr1 = static_cast<unsigned>(__ldg(packed_rows + 1) >> 8);
                    const int8_t *ac0 = act_codes + static_cast<std::size_t>(sr0) * K;
                    const float *as0 = act_scales + static_cast<std::size_t>(sr0) * blocks;
                    const int8_t *ac1 = act_codes + static_cast<std::size_t>(sr1) * K;
                    const float *as1 = act_scales + static_cast<std::size_t>(sr1) * blocks;
                    float out_acc = 0.0f;
#pragma unroll 1
                    for (unsigned p_base = 0u; p_base < kb; p_base += 16u)
                    {
                        const unsigned chunk = min(16u, kb - p_base);
                        float a0 = 0.0f, a1 = 0.0f;
                        if (hw < chunk && valid_col)
                        {
                            const unsigned b_begin = (p_base + hw) * bps;
                            const unsigned b_end = min(blocks, b_begin + bps);
                            std::size_t cached_sb_idx = ~std::size_t{0};
                            uint32_t cached_sb_raw = 0u;
#pragma unroll 1
                            for (unsigned b = b_begin; b < b_end; ++b)
                            {
                                int32_t ww[8];
                                DecodedVerifierBlockScale ws;
                                decodeSingleColBlockWordsAs<CodebookId, kForm>(
                                    w, meta_planes, b, col, ww, ws, smem_iq2_lut, &cached_sb_idx, &cached_sb_raw);
                                a0 = __fadd_rn(a0, evalDirectBlockContribution<CodebookId>(ww, ac0 + b * 32u, __ldg(as0 + b), ws));
                                a1 = __fadd_rn(a1, evalDirectBlockContribution<CodebookId>(ww, ac1 + b * 32u, __ldg(as1 + b), ws));
                            }
                        }
                        if (hw < chunk)
                        {
                            sh.dp16.partials[hw][0][hl] = a0;
                            sh.dp16.partials[hw][1][hl] = a1;
                        }
                        __syncthreads();
                        if (hw < 2u && valid_col)
                        {
#pragma unroll
                            for (unsigned po = 0u; po < 16u; ++po)
                                if (po < chunk) out_acc = __fadd_rn(out_acc, sh.dp16.partials[po][hw][hl]);
                        }
                        __syncthreads();
                    }
                    if (hw < 2u && valid_col)
                        store_out(dst_row_base + hw, out_acc);
                    return;
                }
            }
            if constexpr (Row12Only)
            {
                return;
            }
            else
            {
            if constexpr (!Gathered && EnableQ6M16 && CodebookId == 8)
            {
                if (live_rows >= 9)
                {
                    float out_acc = 0.0f;
#pragma unroll 1
                    for (unsigned p_base = 0u; p_base < kb; p_base += 16u)
                    {
                        const unsigned chunk = min(16u, kb - p_base);
                        const bool active_hw = (hw < chunk);
                        const unsigned b_begin = (p_base + hw) * bps;
                        float a[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
#pragma unroll 1
                        for (unsigned bi = 0u; bi < bps; ++bi)
                        {
                            const unsigned b = b_begin + bi;
                            const bool valid_b = active_hw && (b < blocks);
                            if (valid_b && static_cast<int>(hl) < live_rows)
                            {
                                const int4 *a4 = reinterpret_cast<const int4 *>(act_codes + static_cast<std::size_t>(hl) * K + b * 32u);
                                sh.q6_act16.lo[hw][hl] = __ldg(a4);
                                sh.q6_act16.hi[hw][hl] = __ldg(a4 + 1);
                                sh.q6_act16.sc[hw][hl] = __ldg(act_scales + static_cast<std::size_t>(hl) * blocks + b);
                            }
                            __syncwarp();
                            if (valid_b && valid_col)
                            {
                                int32_t ww[8];
                                DecodedVerifierBlockScale ws;
                                decodeSingleColBlockWordsAs<8, kForm>(w, meta_planes, b, col, ww, ws);
#pragma unroll
                                for (int r = 0; r < 16; ++r)
                                {
                                    if (r < live_rows)
                                    {
                                        const int4 al = sh.q6_act16.lo[hw][r];
                                        const int4 ah = sh.q6_act16.hi[hw][r];
                                        const int32_t dl = __dp4a(ww[3], al.w, __dp4a(ww[2], al.z, __dp4a(ww[1], al.y, __dp4a(ww[0], al.x, 0))));
                                        const int32_t dh = __dp4a(ww[7], ah.w, __dp4a(ww[6], ah.z, __dp4a(ww[5], ah.y, __dp4a(ww[4], ah.x, 0))));
                                        a[r] = __fadd_rn(a[r], evalReducedTermsPreDecoded<8>(dl, dh, sh.q6_act16.sc[hw][r], ws, 0, 0, 0, 0));
                                    }
                                }
                            }
                            __syncwarp();
                        }
                        __syncthreads();
                        if (active_hw)
                        {
#pragma unroll
                            for (int r = 0; r < 16; ++r)
                                if (r < live_rows) sh.dp16.partials[hw][r][hl] = a[r];
                        }
                        __syncthreads();
                        if (static_cast<int>(hw) < live_rows && valid_col)
                        {
#pragma unroll
                            for (unsigned po = 0u; po < 16u; ++po)
                                if (po < chunk) out_acc = __fadd_rn(out_acc, sh.dp16.partials[po][hw][hl]);
                        }
                        __syncthreads();
                    }
                    if (static_cast<int>(hw) < live_rows && valid_col)
                        store_out(dst_row_base + hw, out_acc);
                    return;
                }
            }

#pragma unroll 1
            for (int r_base = 0; r_base < live_rows; r_base += 8)
            {
                const int rc = min(8, live_rows - r_base);
                float out_acc = 0.0f;
#pragma unroll 1
                for (unsigned p_base = 0u; p_base < kb; p_base += 16u)
                {
                    const unsigned chunk = min(16u, kb - p_base);
                    const bool active_hw = (hw < chunk);
                    const unsigned b_begin = (p_base + hw) * bps;
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                    std::size_t cached_sb_idx = ~std::size_t{0};
                    uint32_t cached_sb_raw = 0u;
#pragma unroll 1
                    for (unsigned bi = 0u; bi < bps; ++bi)
                    {
                        const unsigned b = b_begin + bi;
                        const bool valid_b = active_hw && (b < blocks);
                        if constexpr (Gathered)
                            stageVerifierActBlock8Packed<kNeedsSums, kDualAsym>(
                                sh.dp16.act8[hw], packed_rows, act_codes, act_scales, r_base, rc, b,
                                static_cast<int>(K), static_cast<int>(blocks), hl, valid_b);
                        else
                            stageVerifierActBlock8Contiguous<kNeedsSums, kDualAsym>(
                                sh.dp16.act8[hw], act_codes, act_scales, r_base, rc, b,
                                static_cast<int>(K), static_cast<int>(blocks), hl, valid_b);
                        __syncwarp();
                        if (valid_b && valid_col)
                        {
                            int32_t ww[8];
                            DecodedVerifierBlockScale ws;
                            decodeSingleColBlockWordsAs<CodebookId, kForm>(
                                w, meta_planes, b, col, ww, ws, smem_iq2_lut, &cached_sb_idx, &cached_sb_raw);
                            const auto &st = sh.dp16.act8[hw];
                            a0 = __fadd_rn(a0, evalStagedBlockContribution<CodebookId, kDualAsym>(ww, st, 0, ws));
                            if (rc > 1) a1 = __fadd_rn(a1, evalStagedBlockContribution<CodebookId, kDualAsym>(ww, st, 1, ws));
                            if (rc > 2) a2 = __fadd_rn(a2, evalStagedBlockContribution<CodebookId, kDualAsym>(ww, st, 2, ws));
                            if (rc > 3) a3 = __fadd_rn(a3, evalStagedBlockContribution<CodebookId, kDualAsym>(ww, st, 3, ws));
                            if (rc > 4)
                            {
                                a4 = __fadd_rn(a4, evalStagedBlockContribution<CodebookId, kDualAsym>(ww, st, 4, ws));
                                if (rc > 5) a5 = __fadd_rn(a5, evalStagedBlockContribution<CodebookId, kDualAsym>(ww, st, 5, ws));
                                if (rc > 6) a6 = __fadd_rn(a6, evalStagedBlockContribution<CodebookId, kDualAsym>(ww, st, 6, ws));
                                if (rc > 7) a7 = __fadd_rn(a7, evalStagedBlockContribution<CodebookId, kDualAsym>(ww, st, 7, ws));
                            }
                        }
                        __syncwarp();
                    }
                    if (active_hw)
                    {
                        sh.dp16.partials[hw][0][hl] = a0;
                        if (rc > 1) sh.dp16.partials[hw][1][hl] = a1;
                        if (rc > 2) sh.dp16.partials[hw][2][hl] = a2;
                        if (rc > 3) sh.dp16.partials[hw][3][hl] = a3;
                        if (rc > 4)
                        {
                            sh.dp16.partials[hw][4][hl] = a4;
                            if (rc > 5) sh.dp16.partials[hw][5][hl] = a5;
                            if (rc > 6) sh.dp16.partials[hw][6][hl] = a6;
                            if (rc > 7) sh.dp16.partials[hw][7][hl] = a7;
                        }
                    }
                    __syncthreads();
                    if (static_cast<int>(hw) < rc && valid_col)
                    {
#pragma unroll
                        for (unsigned po = 0u; po < 16u; ++po)
                            if (po < chunk) out_acc = __fadd_rn(out_acc, sh.dp16.partials[po][hw][hl]);
                    }
                    __syncthreads();
                }
                if (static_cast<int>(hw) < rc && valid_col)
                    store_out(dst_row_base + static_cast<unsigned>(r_base) + hw, out_acc);
            }
            }
            }
        });
    }

    /**
     * @brief Transposed 16-col direct-register `mma.sync.m16n8k32.s8` (`W[16x32] x X^T[32x8]`, 0-ULP, 0B spills!).
     *
     * Achieves 100% Tensor Core utilization at `M = 8` (`1` MMA = 16 cols x 8 rows) and `2x` weight-dequant
     * reuse at `M = 9..16` (`2` MMAs sharing `wa[4]`) with `16` cols/CTA (half the CTAs, barriers, and
     * activation reads of 8-col MMA!). Supports `CB = 19 (Q8_0)` and `CB = 7 (Q5_K)`.
     */
    template <uint8_t CB, bool SplitQGate = false, bool PrimaryOnly = false>
    __device__ __forceinline__ void verifierTransposedMmaTile16Raw(
        const DeviceNativeQuantisedMatrixDesc &w,
        unsigned kb,
        unsigned bps,
        unsigned col_base16,
        int live_rows,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        VerifierProjectShared &sh,
        float *__restrict__ dst,
        unsigned dst_row_base = 0u,
        float *__restrict__ dst_q = nullptr,
        float *__restrict__ dst_gate = nullptr,
        int q_dim = 0)
    {
        static_assert(CB == 19u || CB == 7u);
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::native_quantised_scale;
        using Traits = CodebookTraits<CB>;
        constexpr bool kNeedsSums = Traits::is_asymmetric;

        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const unsigned n = static_cast<unsigned>(w.n);
        if (col_base16 >= n)
            return;

        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned K = blocks * 32u;
        const unsigned lane_row = lane >> 2; // 0..7
        const unsigned kword = lane & 3u;    // 0..3
        const unsigned col_lo = col_base16 + lane_row;
        const unsigned col_hi = col_base16 + lane_row + 8u;
        const bool v_lo = col_lo < n;
        const bool v_hi = col_hi < n;
        const bool v_lane16 = (lane < 16u) && ((col_base16 + lane) < n);
        const auto meta_planes = metadataPlanes(w);
        const auto *act_w = reinterpret_cast<const uint32_t *>(act_codes);
        const int r_lo_idx = min(static_cast<int>(lane_row), live_rows - 1);
        const int r_hi_idx = min(static_cast<int>(lane_row) + 8, live_rows - 1);
        const unsigned ab_lo = static_cast<unsigned>(r_lo_idx) * (K >> 2) + kword;
        const unsigned ab_hi = static_cast<unsigned>(r_hi_idx) * (K >> 2) + kword;
        const unsigned r_c0 = kword * 2u;
        const unsigned r_c1 = r_c0 + 1u;
        const unsigned out_r = tid >> 4;   // 0..15
        const unsigned out_c = tid & 15u;  // 0..15
        const bool has_hi = (live_rows > 8);
        float *part = &sh.dp16.partials[0][0][0];

        float out_acc = 0.0f;
        withVerifierMetadataForm<CB, PrimaryOnly>(meta_planes, [&](auto form_tag) __attribute__((always_inline)) {
            constexpr auto kForm = form_tag.value;
#pragma unroll 1
            for (unsigned p_base = 0u; p_base < kb; p_base += 8u)
            {
                const unsigned chunk = min(8u, kb - p_base);
                if (warp < chunk)
                {
                    const unsigned p = p_base + warp;
                    const unsigned b_begin = p * bps;
                    const unsigned b_end = min(blocks, b_begin + bps);
                    float acc_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float acc_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
                    for (unsigned b = b_begin; b < b_end; ++b)
                    {
                        const std::size_t row_b = static_cast<std::size_t>(b) * n;
                        DecodedVerifierBlockScale my_ws{};
                        if (v_lane16)
                        {
                            const StagedBlockMetadata meta = loadBlockMetadataAs<CB, kForm>(
                                meta_planes, blockMajorAddress(meta_planes, b, col_base16 + lane, n));
                            my_ws = decodeBlockScaleOnce<CB>(
                                meta.primary,
                                Traits::requires_secondary_metadata ? meta.secondary : uint16_t{0},
                                0u, uint16_t{0});
                        }

                        uint32_t wa[4] = {0u, 0u, 0u, 0u};
                        if constexpr (CB == 19u)
                        {
                            if (v_lo)
                            {
                                const uint32_t *wp = reinterpret_cast<const uint32_t *>(w.payload) + (row_b + col_lo) * 8u + kword;
                                wa[0] = ldGlobalCsU32(wp);
                                wa[2] = ldGlobalCsU32(wp + 4u);
                            }
                            if (v_hi)
                            {
                                const uint32_t *wp = reinterpret_cast<const uint32_t *>(w.payload) + (row_b + col_hi) * 8u + kword;
                                wa[1] = ldGlobalCsU32(wp);
                                wa[3] = ldGlobalCsU32(wp + 4u);
                            }
                        }
                        else // CB == 7 (Q5_K)
                        {
                            uint32_t qh_l = 0u;
                            if (v_lane16)
                            {
                                const uint32_t *p32 = reinterpret_cast<const uint32_t *>(w.payload + (row_b + col_base16 + lane) * 20u);
                                qh_l = ldGlobalCsU32(p32 + 4);
                            }
                            const uint32_t ql0 = v_lo ? ldGlobalCsU32(reinterpret_cast<const uint32_t *>(w.payload + (row_b + col_lo) * 20u) + kword) : 0u;
                            const uint32_t ql1 = v_hi ? ldGlobalCsU32(reinterpret_cast<const uint32_t *>(w.payload + (row_b + col_hi) * 20u) + kword) : 0u;
                            const uint32_t qh0 = __shfl_sync(0xffffffffu, qh_l, lane_row);
                            const uint32_t qh1 = __shfl_sync(0xffffffffu, qh_l, lane_row + 8u);
                            const unsigned sh4 = kword * 4u;
                            if (v_lo)
                            {
                                wa[0] = (ql0 & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh0 >> sh4) & 0xFu);
                                wa[2] = ((ql0 >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh0 >> (sh4 + 16u)) & 0xFu);
                            }
                            if (v_hi)
                            {
                                wa[1] = (ql1 & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh1 >> sh4) & 0xFu);
                                wa[3] = ((ql1 >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh1 >> (sh4 + 16u)) & 0xFu);
                            }
                        }

                        DecodedVerifierBlockScale ws0{}, ws1{};
                        ws0.s_lo = __shfl_sync(0xffffffffu, my_ws.s_lo, lane_row);
                        ws1.s_lo = __shfl_sync(0xffffffffu, my_ws.s_lo, lane_row + 8u);
                        if constexpr (Traits::is_asymmetric)
                        {
                            ws0.s_hi = __shfl_sync(0xffffffffu, my_ws.s_hi, lane_row);
                            ws1.s_hi = __shfl_sync(0xffffffffu, my_ws.s_hi, lane_row + 8u);
                        }

                        // Rows 0..7
                        {
                            const unsigned a_off = ab_lo + b * 8u;
                            const uint32_t xb[2] = { __ldg(act_w + a_off), __ldg(act_w + a_off + 4u) };
                            int32_t dot[4] = {0, 0, 0, 0};
                            mmaM16N8K32(dot, wa, xb);
                            const float my_sc = (lane < 8u)
                                ? __ldg(act_scales + static_cast<unsigned>(min(static_cast<int>(lane), live_rows - 1)) * blocks + b)
                                : 0.0f;
                            const float sc0 = __shfl_sync(0xffffffffu, my_sc, r_c0);
                            const float sc1 = __shfl_sync(0xffffffffu, my_sc, r_c1);
                            int32_t s0 = 0, s1 = 0;
                            if constexpr (kNeedsSums)
                            {
                                int32_t sl = __dp4a(static_cast<int32_t>(xb[0]), 0x01010101,
                                                    __dp4a(static_cast<int32_t>(xb[1]), 0x01010101, 0));
                                sl += __shfl_xor_sync(0xffffffffu, sl, 1);
                                sl += __shfl_xor_sync(0xffffffffu, sl, 2);
                                s0 = __shfl_sync(0xffffffffu, sl, r_c0 * 4u);
                                s1 = __shfl_sync(0xffffffffu, sl, r_c1 * 4u);
                            }
                            if (v_lo)
                            {
                                acc_lo[0] = __fadd_rn(acc_lo[0], evalReducedTermsPreDecoded<CB>(dot[0], 0, sc0, ws0, s0, 0, 0, 0));
                                acc_lo[1] = __fadd_rn(acc_lo[1], evalReducedTermsPreDecoded<CB>(dot[1], 0, sc1, ws0, s1, 0, 0, 0));
                            }
                            if (v_hi)
                            {
                                acc_lo[2] = __fadd_rn(acc_lo[2], evalReducedTermsPreDecoded<CB>(dot[2], 0, sc0, ws1, s0, 0, 0, 0));
                                acc_lo[3] = __fadd_rn(acc_lo[3], evalReducedTermsPreDecoded<CB>(dot[3], 0, sc1, ws1, s1, 0, 0, 0));
                            }
                        }
                        // Rows 8..15 (reuses already-decoded wa[4], ws0, ws1!)
                        if (has_hi)
                        {
                            const unsigned a_off = ab_hi + b * 8u;
                            const uint32_t xb[2] = { __ldg(act_w + a_off), __ldg(act_w + a_off + 4u) };
                            int32_t dot[4] = {0, 0, 0, 0};
                            mmaM16N8K32(dot, wa, xb);
                            const float my_sc = (lane < 8u)
                                ? __ldg(act_scales + static_cast<unsigned>(min(static_cast<int>(lane) + 8, live_rows - 1)) * blocks + b)
                                : 0.0f;
                            const float sc0 = __shfl_sync(0xffffffffu, my_sc, r_c0);
                            const float sc1 = __shfl_sync(0xffffffffu, my_sc, r_c1);
                            int32_t s0 = 0, s1 = 0;
                            if constexpr (kNeedsSums)
                            {
                                int32_t sl = __dp4a(static_cast<int32_t>(xb[0]), 0x01010101,
                                                    __dp4a(static_cast<int32_t>(xb[1]), 0x01010101, 0));
                                sl += __shfl_xor_sync(0xffffffffu, sl, 1);
                                sl += __shfl_xor_sync(0xffffffffu, sl, 2);
                                s0 = __shfl_sync(0xffffffffu, sl, r_c0 * 4u);
                                s1 = __shfl_sync(0xffffffffu, sl, r_c1 * 4u);
                            }
                            if (v_lo)
                            {
                                acc_hi[0] = __fadd_rn(acc_hi[0], evalReducedTermsPreDecoded<CB>(dot[0], 0, sc0, ws0, s0, 0, 0, 0));
                                acc_hi[1] = __fadd_rn(acc_hi[1], evalReducedTermsPreDecoded<CB>(dot[1], 0, sc1, ws0, s1, 0, 0, 0));
                            }
                            if (v_hi)
                            {
                                acc_hi[2] = __fadd_rn(acc_hi[2], evalReducedTermsPreDecoded<CB>(dot[2], 0, sc0, ws1, s0, 0, 0, 0));
                                acc_hi[3] = __fadd_rn(acc_hi[3], evalReducedTermsPreDecoded<CB>(dot[3], 0, sc1, ws1, s1, 0, 0, 0));
                            }
                        }
                    }
                    part[warp * 256u + r_c0 * 16u + lane_row]      = acc_lo[0];
                    part[warp * 256u + r_c1 * 16u + lane_row]      = acc_lo[1];
                    part[warp * 256u + r_c0 * 16u + lane_row + 8u] = acc_lo[2];
                    part[warp * 256u + r_c1 * 16u + lane_row + 8u] = acc_lo[3];
                    if (has_hi)
                    {
                        part[warp * 256u + (r_c0 + 8u) * 16u + lane_row]      = acc_hi[0];
                        part[warp * 256u + (r_c1 + 8u) * 16u + lane_row]      = acc_hi[1];
                        part[warp * 256u + (r_c0 + 8u) * 16u + lane_row + 8u] = acc_hi[2];
                        part[warp * 256u + (r_c1 + 8u) * 16u + lane_row + 8u] = acc_hi[3];
                    }
                }
                __syncthreads();
                if (static_cast<int>(out_r) < live_rows && (col_base16 + out_c) < n)
                {
#pragma unroll
                    for (unsigned po = 0u; po < 8u; ++po)
                        if (po < chunk) out_acc = __fadd_rn(out_acc, part[po * 256u + out_r * 16u + out_c]);
                }
                __syncthreads();
            }
        });

        if (static_cast<int>(out_r) < live_rows && (col_base16 + out_c) < n)
        {
            const unsigned r = dst_row_base + out_r;
            const unsigned out_gcol = col_base16 + out_c;
            if constexpr (SplitQGate)
            {
                const unsigned head = out_gcol >> 9;
                const unsigned within = out_gcol & 511u;
                if (within < 256u)
                    dst_q[static_cast<std::size_t>(r) * q_dim + head * 256u + within] = out_acc;
                else
                    dst_gate[static_cast<std::size_t>(r) * q_dim + head * 256u + (within - 256u)] = out_acc;
            }
            else
            {
                dst[static_cast<std::size_t>(r) * n + out_gcol] = out_acc;
            }
        }
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    /**
     * @brief Zero-SMEM 1-block-ahead software-pipelined DP4A for Gathered MoE `IQ2_XXS/IQ2_XS/IQ2_S` (`r_cnt = 1..4`, 56 regs, 0-ULP!).
     *
     * Overlaps block `b+1` payload/code loads with block `b` LUT decode + DP4A across ANY `bps`, evaluates
     * `r = 0..live_rows-1` (`<= 4`) directly from L1-resident Q8 activations with ZERO SMEM `act8` staging
     * and ZERO `__syncwarp()`, leaving `sh.iq2_tmma.lut_{xxs,xs,s}` completely intact!
     */
    template <uint8_t CB, bool PrimaryOnly = false>
    __device__ __forceinline__ void verifierTile16Iq2Dp4aPipe1Gathered(
        const DeviceNativeQuantisedMatrixDesc &w,
        unsigned kb,
        unsigned bps,
        unsigned col_base16,
        int live_rows,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        VerifierProjectShared &sh,
        float *__restrict__ dst,
        unsigned dst_row_base,
        const int32_t *__restrict__ packed_rows,
        const uint32_t *__restrict__ smem_iq2_lut)
    {
        static_assert(CB == 15u || CB == 14u || CB == 13u);
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::native_quantised_scale;
        namespace sb = ::llaminar2::native_quantised_superblock;
        using Traits = CodebookTraits<CB>;
        constexpr int kPayloadBytes = Traits::payload_bytes;
        constexpr uint32_t kPositive = 0x002b1908u;
        constexpr uint32_t kNegative = 0x00d5e7f8u;

        const unsigned tid = threadIdx.x;
        const unsigned hw = tid >> 4;
        const unsigned hl = tid & 15u;
        const unsigned n = static_cast<unsigned>(w.n);
        if (col_base16 >= n)
            return;
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned K = blocks * 32u;
        const unsigned col = col_base16 + hl;
        const bool valid_col = (col < n);
        const auto meta_planes = metadataPlanes(w);

        float out_acc = 0.0f;
        withVerifierMetadataForm<CB, PrimaryOnly>(meta_planes, [&](auto form_tag) __attribute__((always_inline)) {
            constexpr auto kForm = form_tag.value;
            constexpr bool kCodedFast =
                (CB == 15u && kForm == NativeQuantisedMetadataReadForm::Coded) ||
                (CB == 14u && kForm == NativeQuantisedMetadataReadForm::Coded) ||
                (CB == 13u && kForm == NativeQuantisedMetadataReadForm::CodedByteAligned);
            const bool aligned4_odd = ((n & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(w.payload) & 3u) == 0u);
            (void)aligned4_odd;
#pragma unroll 1
            for (unsigned p_base = 0u; p_base < kb; p_base += 16u)
            {
                const unsigned chunk = min(16u, kb - p_base);
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                if (hw < chunk && valid_col)
                {
                    const unsigned b_begin = (p_base + hw) * bps;
                    const unsigned b_end = min(blocks, b_begin + bps);
                    if constexpr (kCodedFast)
                    {
                        if (b_begin < b_end)
                        {
                            auto load_blk = [&](unsigned b, uint32_t &out_i, uint32_t &out_s, uint32_t &out_aux) __attribute__((always_inline)) {
                                const std::size_t elem = static_cast<std::size_t>(b) * n + col;
                                const uint8_t *pay = w.payload + elem * kPayloadBytes;
                                if constexpr (CB == 15u)
                                {
                                    const uint2 v = ldGlobalCsU2(reinterpret_cast<const uint2 *>(pay));
                                    out_i = v.x; out_s = v.y; out_aux = 0u;
                                }
                                else
                                {
                                    VerifierOddGridPacket<1> pkt{};
                                    if (aligned4_odd) pkt = load_verifier_odd_grid_packet_aligned4<1>(pay);
                                    else
                                    {
                                        pkt.indices[0] = uint32_t{pay[0]} | (uint32_t{pay[1]} << 8) | (uint32_t{pay[2]} << 16) | (uint32_t{pay[3]} << 24);
                                        pkt.high_indices = pay[4];
                                        pkt.signs = uint32_t{pay[5]} | (uint32_t{pay[6]} << 8) | (uint32_t{pay[7]} << 16) | (uint32_t{pay[8]} << 24);
                                    }
                                    out_i = pkt.indices[0];
                                    out_s = pkt.signs;
                                    uint32_t aux = pkt.high_indices;
                                    if constexpr (CB == 13u)
                                        aux |= static_cast<uint32_t>(static_cast<const uint8_t *>(static_cast<const void *>(meta_planes.primary))[elem]) << 8;
                                    out_aux = aux;
                                }
                            };
                            uint32_t iw_cur = 0u, sw_cur = 0u, aux_cur = 0u;
                            load_blk(b_begin, iw_cur, sw_cur, aux_cur);
                            uint32_t cached_sb_blk = ~0u;
                            uint32_t cached_sb_raw = 0u;
#pragma unroll 1
                            for (unsigned b = b_begin; b < b_end; ++b)
                            {
                                uint32_t iw_nxt = 0u, sw_nxt = 0u, aux_nxt = 0u;
                                if (b + 1u < b_end) load_blk(b + 1u, iw_nxt, sw_nxt, aux_nxt);

                                uint32_t code = 0u;
                                uint32_t sgn_all = sw_cur;
                                if constexpr (CB == 15u)
                                {
                                    code = extractTopBits4(sw_cur);
                                    const uint32_t low = sw_cur & 0x7f7f7f7fu;
                                    uint32_t pp = low ^ (low >> 4); pp ^= (pp >> 2); pp ^= (pp >> 1);
                                    sgn_all = low | ((pp & 0x01010101u) << 7);
                                }
                                else if constexpr (CB == 14u)
                                {
                                    code = extractTopBits4(sw_cur) | (((aux_cur & 0xffu) >> 4) << 4);
                                    const uint32_t low = sw_cur & 0x7f7f7f7fu;
                                    uint32_t pp = low ^ (low >> 4); pp ^= (pp >> 2); pp ^= (pp >> 1);
                                    sgn_all = low | ((pp & 0x01010101u) << 7);
                                }
                                else
                                {
                                    code = (aux_cur >> 8) & 0xffu;
                                }
                                const uint32_t sb_blk = (b + meta_planes.superblock_phase) >> 3;
                                if (sb_blk != cached_sb_blk)
                                {
                                    cached_sb_blk = sb_blk;
                                    const auto addr = blockMajorAddress(meta_planes, b, col, n);
                                    cached_sb_raw = sb::loadSuperblock<CB>(meta_planes.secondary, addr.superblock);
                                }
                                const StagedBlockMetadata meta = sb::decodeSuperblockMetadata<CB>(code, cached_sb_raw);
                                const DecodedVerifierBlockScale ws = decodeBlockScaleOnce<CB>(meta.primary, meta.secondary, meta.emin, 0u);
                                int32_t ww[8];
#pragma unroll
                                for (unsigned g = 0u; g < 4u; ++g)
                                {
                                    uint32_t idx = (iw_cur >> (8u * g)) & 0xffu;
                                    if constexpr (CB != 15u)
                                    {
                                        constexpr unsigned kHighBits = (CB == 13u) ? 2u : 1u;
                                        idx |= (((aux_cur & 0xffu) >> (kHighBits * g)) & ((1u << kHighBits) - 1u)) << 8;
                                    }
                                    uint32_t mag = 0u;
                                    if constexpr (CB == 13u)      mag = smem_iq2_lut ? smem_iq2_lut[idx] : __ldg(verifier_iq2_s_selectors.words + idx);
                                    else if constexpr (CB == 14u) mag = smem_iq2_lut ? smem_iq2_lut[idx] : __ldg(verifier_iq2_xs_selectors.words + idx);
                                    else                          mag = smem_iq2_lut ? smem_iq2_lut[idx] : __ldg(verifier_iq2_xxs_selectors.words + idx);
                                    const uint32_t sel = mag | verifier_iq2_sign_selectors((sgn_all >> (8u * g)) & 0xffu);
                                    ww[2u * g + 0u] = static_cast<int32_t>(__byte_perm(kPositive, kNegative, sel & 0xffffu));
                                    ww[2u * g + 1u] = static_cast<int32_t>(__byte_perm(kPositive, kNegative, sel >> 16));
                                }
                                auto eval_r = [&](int ri) __attribute__((always_inline)) -> float {
                                    const unsigned sr = static_cast<unsigned>(__ldg(packed_rows + ri) >> 8);
                                    return evalDirectBlockContribution<CB>(
                                        ww, act_codes + static_cast<std::size_t>(sr) * K + b * 32u,
                                        __ldg(act_scales + static_cast<std::size_t>(sr) * blocks + b), ws);
                                };
                                a0 = __fadd_rn(a0, eval_r(0));
                                if (live_rows > 1) a1 = __fadd_rn(a1, eval_r(1));
                                if (live_rows > 2) a2 = __fadd_rn(a2, eval_r(2));
                                if (live_rows > 3) a3 = __fadd_rn(a3, eval_r(3));
                                iw_cur = iw_nxt; sw_cur = sw_nxt; aux_cur = aux_nxt;
                            }
                        }
                    }
                    else
                    {
                        std::size_t cached_sb_idx = ~std::size_t{0};
                        uint32_t cached_sb_raw = 0u;
#pragma unroll 1
                        for (unsigned b = b_begin; b < b_end; ++b)
                        {
                            int32_t ww[8];
                            DecodedVerifierBlockScale ws;
                            decodeSingleColBlockWordsAs<CB, kForm>(
                                w, meta_planes, b, col, ww, ws, smem_iq2_lut, &cached_sb_idx, &cached_sb_raw);
                            auto eval_r = [&](int ri) __attribute__((always_inline)) -> float {
                                const unsigned sr = static_cast<unsigned>(__ldg(packed_rows + ri) >> 8);
                                return evalDirectBlockContribution<CB>(
                                    ww, act_codes + static_cast<std::size_t>(sr) * K + b * 32u,
                                    __ldg(act_scales + static_cast<std::size_t>(sr) * blocks + b), ws);
                            };
                            a0 = __fadd_rn(a0, eval_r(0));
                            if (live_rows > 1) a1 = __fadd_rn(a1, eval_r(1));
                            if (live_rows > 2) a2 = __fadd_rn(a2, eval_r(2));
                            if (live_rows > 3) a3 = __fadd_rn(a3, eval_r(3));
                        }
                    }
                }
                if (hw < chunk)
                {
                    sh.iq2_tmma.partials[hw][0][hl] = a0;
                    if (live_rows > 1) sh.iq2_tmma.partials[hw][1][hl] = a1;
                    if (live_rows > 2) sh.iq2_tmma.partials[hw][2][hl] = a2;
                    if (live_rows > 3) sh.iq2_tmma.partials[hw][3][hl] = a3;
                }
                __syncthreads();
                if (static_cast<int>(hw) < live_rows && valid_col)
                {
#pragma unroll
                    for (unsigned po = 0u; po < 16u; ++po)
                        if (po < chunk) out_acc = __fadd_rn(out_acc, sh.iq2_tmma.partials[po][hw][hl]);
                }
                __syncthreads();
            }
        });
        if (static_cast<int>(hw) < live_rows && valid_col)
            dst[static_cast<std::size_t>(dst_row_base + hw) * n + col] = out_acc;
    }

    __device__ __forceinline__ unsigned verifierReadTidFresh()
    {
        unsigned t;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
        return t;
    }

    /** @brief Coalesced 4-lane/col `W[16x32]` `wa[4]` weight loader for LargeQuant Transposed IMMA (zero live scale/meta regs!). */
    template <uint8_t CB, ::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadForm Form>
    __device__ __forceinline__ void loadTmmaLargeQuantWeights16(
        const DeviceNativeQuantisedMatrixDesc &w,
        unsigned b,
        unsigned col_base16,
        unsigned n,
        unsigned lane,
        unsigned lane_row,
        unsigned kword,
        bool v_lo,
        bool v_hi,
        bool v_lane16,
        const uint32_t *__restrict__ smem_iq3_lut,
        uint32_t (&wa)[4],
        uint32_t &in_pay_code_out)
    {
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::native_quantised_scale;
        using Traits = CodebookTraits<CB>;
        constexpr unsigned kPayloadBytes = static_cast<unsigned>(Traits::payload_bytes);
        const std::size_t elem_base = static_cast<std::size_t>(b) * n + col_base16;
        const uint8_t *pay_base = w.payload + elem_base * kPayloadBytes;
        wa[0] = 0u; wa[1] = 0u; wa[2] = 0u; wa[3] = 0u;
        in_pay_code_out = 0u;

        if constexpr (CB == 12u)
        {
            uint32_t iq3_i0 = 0u, iq3_i1 = 0u, iq3_sgn = 0u;
            if (v_lane16)
            {
                const auto *p32 = reinterpret_cast<const uint32_t *>(pay_base + lane * 12u);
                iq3_i0 = ldGlobalCsU32(p32);
                iq3_i1 = ldGlobalCsU32(p32 + 1);
                const uint32_t sraw = ldGlobalCsU32(p32 + 2);
                if constexpr (Form == NativeQuantisedMetadataReadForm::Coded)
                    in_pay_code_out = extractTopBits4(sraw);
                const uint32_t low_s = sraw & 0x7f7f7f7fu;
                uint32_t pp = low_s ^ (low_s >> 4); pp ^= (pp >> 2); pp ^= (pp >> 1);
                iq3_sgn = low_s | ((pp & 0x01010101u) << 7);
            }
            const unsigned sh8 = kword * 8u;
            const unsigned sh4 = kword * 4u;
            auto dec_iq3 = [&](uint32_t idx_w, uint32_t sgn_w, unsigned s_sh) __attribute__((always_inline)) -> uint32_t {
                const uint32_t idx = (idx_w >> sh8) & 0xffu;
                const uint32_t gval = smem_iq3_lut ? smem_iq3_lut[idx] : __ldg(d_iq3xxs_grid + idx);
                return verifier_iq3_apply_signs(gval, (sgn_w >> s_sh) & 0xfu);
            };
            {
                const uint32_t i0 = __shfl_sync(0xffffffffu, iq3_i0,  lane_row);
                const uint32_t i1 = __shfl_sync(0xffffffffu, iq3_i1,  lane_row);
                const uint32_t sg = __shfl_sync(0xffffffffu, iq3_sgn, lane_row);
                if (v_lo) { wa[0] = dec_iq3(i0, sg, sh4); wa[2] = dec_iq3(i1, sg, sh4 + 16u); }
            }
            {
                const uint32_t i0 = __shfl_sync(0xffffffffu, iq3_i0,  lane_row + 8u);
                const uint32_t i1 = __shfl_sync(0xffffffffu, iq3_i1,  lane_row + 8u);
                const uint32_t sg = __shfl_sync(0xffffffffu, iq3_sgn, lane_row + 8u);
                if (v_hi) { wa[1] = dec_iq3(i0, sg, sh4); wa[3] = dec_iq3(i1, sg, sh4 + 16u); }
            }
        }
        else if constexpr (CB == 19u)
        {
            if (v_lo)
            {
                const uint32_t *wp = reinterpret_cast<const uint32_t *>(pay_base + lane_row * 32u) + kword;
                wa[0] = ldGlobalCsU32(wp);
                wa[2] = ldGlobalCsU32(wp + 4u);
            }
            if (v_hi)
            {
                const uint32_t *wp = reinterpret_cast<const uint32_t *>(pay_base + (lane_row + 8u) * 32u) + kword;
                wa[1] = ldGlobalCsU32(wp);
                wa[3] = ldGlobalCsU32(wp + 4u);
            }
        }
        else if constexpr (CB == 5u || CB == 4u || CB == 24u)
        {
            if (v_lo)
            {
                const uint32_t ql0 = ldGlobalCsU32(reinterpret_cast<const uint32_t *>(pay_base + lane_row * 16u) + kword);
                if constexpr (CB == 5u) { wa[0] = ql0 & 0x0F0F0F0Fu; wa[2] = (ql0 >> 4) & 0x0F0F0F0Fu; }
                else                    { nibble_lut_decode_word<CB>(ql0, wa[0], wa[2]); }
            }
            if (v_hi)
            {
                const uint32_t ql1 = ldGlobalCsU32(reinterpret_cast<const uint32_t *>(pay_base + (lane_row + 8u) * 16u) + kword);
                if constexpr (CB == 5u) { wa[1] = ql1 & 0x0F0F0F0Fu; wa[3] = (ql1 >> 4) & 0x0F0F0F0Fu; }
                else                    { nibble_lut_decode_word<CB>(ql1, wa[1], wa[3]); }
            }
        }
        else if constexpr (CB == 7u || CB == 6u)
        {
            uint32_t qh_l = 0u;
            if (v_lane16)
                qh_l = ldGlobalCsU32(reinterpret_cast<const uint32_t *>(pay_base + lane * 20u) + 4);
            const unsigned sh4 = kword * 4u;
            {
                const uint32_t qh = __shfl_sync(0xffffffffu, qh_l, lane_row);
                if (v_lo)
                {
                    const uint32_t ql = ldGlobalCsU32(reinterpret_cast<const uint32_t *>(pay_base + lane_row * 20u) + kword);
                    uint32_t lo = (ql & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> sh4) & 0xFu);
                    uint32_t hi = ((ql >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (sh4 + 16u)) & 0xFu);
                    if constexpr (CB == 6u) { lo = __vsub4(lo, 0x10101010u); hi = __vsub4(hi, 0x10101010u); }
                    wa[0] = lo; wa[2] = hi;
                }
            }
            {
                const uint32_t qh = __shfl_sync(0xffffffffu, qh_l, lane_row + 8u);
                if (v_hi)
                {
                    const uint32_t ql = ldGlobalCsU32(reinterpret_cast<const uint32_t *>(pay_base + (lane_row + 8u) * 20u) + kword);
                    uint32_t lo = (ql & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> sh4) & 0xFu);
                    uint32_t hi = ((ql >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (sh4 + 16u)) & 0xFu);
                    if constexpr (CB == 6u) { lo = __vsub4(lo, 0x10101010u); hi = __vsub4(hi, 0x10101010u); }
                    wa[1] = lo; wa[3] = hi;
                }
            }
        }
        else if constexpr (CB == 8u)
        {
            uint2 qh_l = make_uint2(0u, 0u);
            if (v_lane16)
                qh_l = ldGlobalCsU2(reinterpret_cast<const uint2 *>(pay_base + lane * 24u + 16u));
            const unsigned sh8 = kword * 8u;
            {
                const uint32_t qhl = __shfl_sync(0xffffffffu, qh_l.x, lane_row);
                const uint32_t qhh = __shfl_sync(0xffffffffu, qh_l.y, lane_row);
                if (v_lo)
                {
                    const uint32_t ql = ldGlobalCsU32(reinterpret_cast<const uint32_t *>(pay_base + lane_row * 24u) + kword);
                    wa[0] = q6k_decode_4_signed(ql & 0x0F0F0F0Fu, (qhl >> sh8) & 0xFFu);
                    wa[2] = q6k_decode_4_signed((ql >> 4) & 0x0F0F0F0Fu, (qhh >> sh8) & 0xFFu);
                }
            }
            {
                const uint32_t qhl = __shfl_sync(0xffffffffu, qh_l.x, lane_row + 8u);
                const uint32_t qhh = __shfl_sync(0xffffffffu, qh_l.y, lane_row + 8u);
                if (v_hi)
                {
                    const uint32_t ql = ldGlobalCsU32(reinterpret_cast<const uint32_t *>(pay_base + (lane_row + 8u) * 24u) + kword);
                    wa[1] = q6k_decode_4_signed(ql & 0x0F0F0F0Fu, (qhl >> sh8) & 0xFFu);
                    wa[3] = q6k_decode_4_signed((ql >> 4) & 0x0F0F0F0Fu, (qhh >> sh8) & 0xFFu);
                }
            }
        }
    }

    /** @brief Post-MMA scale loader for LargeQuant Transposed IMMA (zero live `meta_planes` across MMA!). */
    template <uint8_t CB, ::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadForm Form>
    __device__ __forceinline__ void loadTmmaLargeQuantMyScale16(
        const DeviceNativeQuantisedMatrixDesc &w,
        unsigned b,
        unsigned col_base16,
        unsigned n,
        unsigned lane,
        bool v_lane16,
        uint32_t in_pay_code,
        float &my_s_lo,
        float &my_s_hi)
    {
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::native_quantised_scale;
        namespace sb = ::llaminar2::native_quantised_superblock;
        my_s_lo = 0.0f;
        my_s_hi = 0.0f;
        if (v_lane16)
        {
            if constexpr (CB == 19u)
            {
                my_s_lo = __half2float(__ushort_as_half(
                    ldGlobalCsU16(static_cast<const uint16_t *>(w.scales) + static_cast<std::size_t>(b) * n + col_base16 + lane)));
            }
            else if constexpr (CB == 12u && Form == NativeQuantisedMetadataReadForm::Coded)
            {
                const auto mp = metadataPlanes(w);
                const auto addr = blockMajorAddress(mp, b, col_base16 + lane, n);
                const StagedBlockMetadata meta = sb::decodeSuperblockMetadata<12>(
                    in_pay_code, sb::loadSuperblock<12>(mp.secondary, addr.superblock));
                const DecodedVerifierBlockScale my_ws = decodeBlockScaleOnce<12>(meta.primary, 0u, 0u, 0u);
                my_s_lo = my_ws.s_lo;
            }
            else
            {
                const auto mp = metadataPlanes(w);
                const auto addr = blockMajorAddress(mp, b, col_base16 + lane, n);
                const StagedBlockMetadata meta = loadBlockMetadataAs<CB, Form>(mp, addr);
                const DecodedVerifierBlockScale my_ws = decodeBlockScaleOnce<CB>(meta.primary, meta.secondary, meta.emin, uint16_t{0});
                my_s_lo = my_ws.s_lo;
                my_s_hi = my_ws.s_hi;
            }
        }
    }

    /**
     * @brief Gathered MoE 16-col Direct-Register Transposed `mma.sync.m16n8k32.s8` (`W[16x32] x X^T[32x8]`, 64 regs, 0-ULP!).
     *
     * Handles `IQ2_XXS/XS/S (13..15)`, `IQ1_S/M (16..17)`, AND large/medium quants (`Q8_0 (19)`, `Q6_K (8)`,
     * `Q5_K/Q5_1 (7)`, `Q5_0 (6)`, `Q4_K (5)`, `IQ4_XS (24)`, `IQ4_NL (4)`, `IQ3_XXS (12)`) in ONE single
     * pass over weights with ZERO SMEM activation staging, coalesced 4-lane/col loads, and cached superblocks!
     */
    template <uint8_t CB, bool PrimaryOnly = false>
    __device__ __forceinline__ void verifierTransposedMmaTile16Gathered(
        const DeviceNativeQuantisedMatrixDesc &w,
        unsigned kb,
        unsigned bps,
        unsigned col_base16,
        int live_rows,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        VerifierProjectShared &sh,
        float *__restrict__ dst,
        unsigned dst_row_base,
        const int32_t *__restrict__ packed_rows,
        const uint32_t *__restrict__ smem_iq2_lut = nullptr)
    {
        constexpr bool kIsLargeQuant =
            (CB == 19u || CB == 8u || CB == 7u || CB == 6u || CB == 5u || CB == 24u || CB == 4u || CB == 12u);
        static_assert(CB == 15u || CB == 14u || CB == 13u || CB == 16u || CB == 17u || kIsLargeQuant);
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::native_quantised_scale;
        namespace sb = ::llaminar2::native_quantised_superblock;
        using Traits = CodebookTraits<CB>;
        constexpr bool kDualScale = Traits::is_dual_scale;
        constexpr bool kNeedsSum = Traits::is_asymmetric;
        constexpr bool kIsIq1M = Traits::is_iq1_m;
        constexpr int kPayloadBytes = Traits::payload_bytes;

        const unsigned n = static_cast<unsigned>(w.n);
        if (col_base16 >= n)
            return;

        if constexpr (kIsLargeQuant)
        {
            // Lean 8-row-striped Transposed IMMA (1-pass for all r_cnt <= 8 -> 100% of f7 & 99.9999% of f15!).
            // Single acc[4] + single eval_8rows + fresh tid keeps direct & mapped shards strictly 0B spills!
            const unsigned tf = verifierReadTidFresh();
            const unsigned warp = tf >> 5;
            const unsigned lane = tf & 31u;
            const unsigned out_r = tf >> 4;
            const unsigned out_c = tf & 15u;
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const unsigned K = blocks * 32u;
            const auto *act_w = reinterpret_cast<const uint32_t *>(act_codes);
            withVerifierMetadataForm<CB, PrimaryOnly>(metadataPlanes(w), [&](auto form_tag) __attribute__((always_inline)) {
                constexpr auto kForm = form_tag.value;
#pragma unroll 1
                for (int r_base = 0; r_base < live_rows; r_base += 8)
                {
                    const int rc = min(8, live_rows - r_base);
                    const unsigned lane_row = lane >> 2;
                    const unsigned kword = lane & 3u;
                    const unsigned sr_l = static_cast<unsigned>(__ldg(packed_rows + r_base + min(static_cast<int>(lane_row), rc - 1)) >> 8);
                    const unsigned ab_base = sr_l * (K >> 2) + kword;
                    const unsigned sr_sc = (lane < 8u)
                        ? static_cast<unsigned>(__ldg(packed_rows + r_base + min(static_cast<int>(lane), rc - 1)) >> 8) : 0u;
                    const bool v_lo = (col_base16 + lane_row) < n;
                    const bool v_hi = (col_base16 + lane_row + 8u) < n;
                    const bool v_lane16 = (lane < 16u) && ((col_base16 + lane) < n);
                    float out_acc = 0.0f;
#pragma unroll 1
                    for (unsigned p_chunk = 0u; p_chunk < kb; p_chunk += 16u)
                    {
                        const unsigned chunk16 = min(16u, kb - p_chunk);
#pragma unroll 1
                        for (unsigned p_sub = 0u; p_sub < chunk16; p_sub += 8u)
                        {
                            const unsigned p_local = p_sub + warp;
                            if (p_local < chunk16)
                            {
                                const unsigned p = p_chunk + p_local;
                                const unsigned b_begin = p * bps;
                                const unsigned b_end = min(blocks, b_begin + bps);
                                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
                                for (unsigned b = b_begin; b < b_end; ++b)
                                {
                                    uint32_t wa[4];
                                    uint32_t in_pay_code = 0u;
                                    loadTmmaLargeQuantWeights16<CB, kForm>(
                                        w, b, col_base16, n, lane, lane_row, kword,
                                        v_lo, v_hi, v_lane16, smem_iq2_lut, wa, in_pay_code);
                                    const unsigned a_off = ab_base + b * 8u;
                                    int32_t dot_lo[4] = {0, 0, 0, 0};
                                    int32_t dot_hi[4] = {0, 0, 0, 0};
                                    int32_t sl = 0;
                                    if constexpr (kDualScale)
                                    {
                                        const uint32_t wa_lo[4] = { wa[0], wa[1], 0u, 0u };
                                        const uint32_t xb_lo[2] = { __ldg(act_w + a_off), 0u };
                                        mmaM16N8K32(dot_lo, wa_lo, xb_lo);
                                        const uint32_t wa_hi[4] = { 0u, 0u, wa[2], wa[3] };
                                        const uint32_t xb_hi[2] = { 0u, __ldg(act_w + a_off + 4u) };
                                        mmaM16N8K32(dot_hi, wa_hi, xb_hi);
                                    }
                                    else
                                    {
                                        const uint32_t xb[2] = { __ldg(act_w + a_off), __ldg(act_w + a_off + 4u) };
                                        mmaM16N8K32(dot_lo, wa, xb);
                                        if constexpr (kNeedsSum)
                                        {
                                            sl = __dp4a(static_cast<int32_t>(xb[0]), 0x01010101,
                                                        __dp4a(static_cast<int32_t>(xb[1]), 0x01010101, 0));
                                            sl += __shfl_xor_sync(0xffffffffu, sl, 1);
                                            sl += __shfl_xor_sync(0xffffffffu, sl, 2);
                                        }
                                    }
                                    float my_s_lo, my_s_hi;
                                    loadTmmaLargeQuantMyScale16<CB, kForm>(
                                        w, b, col_base16, n, lane, v_lane16, in_pay_code, my_s_lo, my_s_hi);
                                    const float my_sc = (lane < 8u) ? __ldg(act_scales + sr_sc * blocks + b) : 0.0f;
                                    const float sc0 = __shfl_sync(0xffffffffu, my_sc, kword * 2u);
                                    const float sc1 = __shfl_sync(0xffffffffu, my_sc, kword * 2u + 1u);
                                    const int32_t s0_0 = kNeedsSum ? __shfl_sync(0xffffffffu, sl, kword * 8u) : 0;
                                    const int32_t s0_1 = kNeedsSum ? __shfl_sync(0xffffffffu, sl, kword * 8u + 4u) : 0;
                                    {
                                        DecodedVerifierBlockScale ws0{};
                                        ws0.s_lo = __shfl_sync(0xffffffffu, my_s_lo, lane_row);
                                        if constexpr (kDualScale || kNeedsSum) ws0.s_hi = __shfl_sync(0xffffffffu, my_s_hi, lane_row);
                                        if (v_lo)
                                        {
                                            acc[0] = __fadd_rn(acc[0], evalReducedTermsPreDecoded<CB>(dot_lo[0], dot_hi[0], sc0, ws0, s0_0, 0, 0, 0));
                                            acc[1] = __fadd_rn(acc[1], evalReducedTermsPreDecoded<CB>(dot_lo[1], dot_hi[1], sc1, ws0, s0_1, 0, 0, 0));
                                        }
                                    }
                                    {
                                        DecodedVerifierBlockScale ws1{};
                                        ws1.s_lo = __shfl_sync(0xffffffffu, my_s_lo, lane_row + 8u);
                                        if constexpr (kDualScale || kNeedsSum) ws1.s_hi = __shfl_sync(0xffffffffu, my_s_hi, lane_row + 8u);
                                        if (v_hi)
                                        {
                                            acc[2] = __fadd_rn(acc[2], evalReducedTermsPreDecoded<CB>(dot_lo[2], dot_hi[2], sc0, ws1, s0_0, 0, 0, 0));
                                            acc[3] = __fadd_rn(acc[3], evalReducedTermsPreDecoded<CB>(dot_lo[3], dot_hi[3], sc1, ws1, s0_1, 0, 0, 0));
                                        }
                                    }
                                }
                                sh.iq2_tmma.partials[p_local][kword * 2u][lane_row]           = acc[0];
                                sh.iq2_tmma.partials[p_local][kword * 2u + 1u][lane_row]      = acc[1];
                                sh.iq2_tmma.partials[p_local][kword * 2u][lane_row + 8u]      = acc[2];
                                sh.iq2_tmma.partials[p_local][kword * 2u + 1u][lane_row + 8u] = acc[3];
                            }
                        }
                        __syncthreads();
                        if (static_cast<int>(out_r) < rc && (col_base16 + out_c) < n)
                        {
#pragma unroll
                            for (unsigned po = 0u; po < 16u; ++po)
                                if (po < chunk16) out_acc = __fadd_rn(out_acc, sh.iq2_tmma.partials[po][out_r][out_c]);
                        }
                        __syncthreads();
                    }
                    if (static_cast<int>(out_r) < rc && (col_base16 + out_c) < n)
                        dst[static_cast<std::size_t>(dst_row_base + static_cast<unsigned>(r_base) + out_r) * n + (col_base16 + out_c)] = out_acc;
                }
            });
            return;
        }

        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;

        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned K = blocks * 32u;
        const auto meta_planes = metadataPlanes(w);
        const auto *act_w = reinterpret_cast<const uint32_t *>(act_codes);
        const unsigned lane_row0 = lane >> 2;
        const unsigned kword0 = lane & 3u;
        const unsigned sr_lo = static_cast<unsigned>(__ldg(packed_rows + min(static_cast<int>(lane_row0), live_rows - 1)) >> 8);
        const unsigned sr_hi = (live_rows > 8)
            ? static_cast<unsigned>(__ldg(packed_rows + min(static_cast<int>(lane_row0) + 8, live_rows - 1)) >> 8) : 0u;
        const unsigned ab_lo = sr_lo * (K >> 2) + kword0;
        const unsigned ab_hi = sr_hi * (K >> 2) + kword0;
        const unsigned sr_sc_lo = (lane < 8u)
            ? static_cast<unsigned>(__ldg(packed_rows + min(static_cast<int>(lane), live_rows - 1)) >> 8) : 0u;
        const unsigned sr_sc_hi = (lane < 8u && live_rows > 8)
            ? static_cast<unsigned>(__ldg(packed_rows + min(static_cast<int>(lane) + 8, live_rows - 1)) >> 8) : 0u;
        const bool has_hi = (live_rows > 8);
        const bool aligned4_odd = ((n & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(w.payload) & 3u) == 0u);
        (void)aligned4_odd;

        float out_acc = 0.0f;
        withVerifierMetadataForm<CB, PrimaryOnly>(meta_planes, [&](auto form_tag) __attribute__((always_inline)) {
            constexpr auto kForm = form_tag.value;
            // Software-pipelined 1-blk-ahead load for single-scale IQ2_XXS (15) — 64 regs, 0B spills!
            // Dual-scale IQ2_XS (14) / IQ2_S (13) use the superblock-cached path below to stay <= 128 regs (0B spills!).
            constexpr bool kIq2Pipe1 = (CB == 15u && kForm == NativeQuantisedMetadataReadForm::Coded);
#pragma unroll 1
            for (unsigned p_chunk = 0u; p_chunk < kb; p_chunk += 16u)
            {
                const unsigned chunk16 = min(16u, kb - p_chunk);
                std::size_t cached_sb_idx = ~std::size_t{0};
                uint32_t cached_sb_raw = 0u;
#pragma unroll 1
                for (unsigned p_sub = 0u; p_sub < chunk16; p_sub += 8u)
                {
                    const unsigned p_local = p_sub + warp;
                    if (p_local < chunk16)
                    {
                        const unsigned p = p_chunk + p_local;
                        const unsigned b_begin = p * bps;
                        const unsigned b_end = min(blocks, b_begin + bps);
                        const unsigned lane_row = lane >> 2;
                        const unsigned kword = lane & 3u;
                        const unsigned g_lo = kword >> 1;
                        const unsigned g_hi = 2u + g_lo;
                        (void)g_lo; (void)g_hi;
                        const bool v_lo = (col_base16 + lane_row) < n;
                        const bool v_hi = (col_base16 + lane_row + 8u) < n;
                        const bool v_lane16 = (lane < 16u) && ((col_base16 + lane) < n);
                        const unsigned r_c0 = kword * 2u;
                        const unsigned r_c1 = r_c0 + 1u;
                        float acc_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        float acc_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                        auto eval_8rows = [&](unsigned b, const uint32_t (&wa)[4],
                                              const DecodedVerifierBlockScale &ws0, const DecodedVerifierBlockScale &ws1,
                                              unsigned ab_base, unsigned sr_sc, float (&acc)[4]) __attribute__((always_inline)) {
                            const unsigned a_off = ab_base + b * 8u;
                            const uint32_t xb[2] = { __ldg(act_w + a_off), __ldg(act_w + a_off + 4u) };
                            int32_t dot_lo[4] = {0, 0, 0, 0};
                            int32_t dot_hi[4] = {0, 0, 0, 0};
                            if constexpr (kDualScale)
                            {
                                const uint32_t xb_lo[2] = { xb[0], 0u };
                                const uint32_t xb_hi[2] = { 0u, xb[1] };
                                mmaM16N8K32(dot_lo, wa, xb_lo);
                                mmaM16N8K32(dot_hi, wa, xb_hi);
                            }
                            else
                            {
                                mmaM16N8K32(dot_lo, wa, xb);
                            }
                            const float my_sc = (lane < 8u) ? __ldg(act_scales + sr_sc * blocks + b) : 0.0f;
                            const float sc0 = __shfl_sync(0xffffffffu, my_sc, r_c0);
                            const float sc1 = __shfl_sync(0xffffffffu, my_sc, r_c1);
                            if constexpr (kIsIq1M)
                            {
                                int32_t ql = __dp4a(static_cast<int32_t>(xb[0]), 0x01010101, 0);
                                ql += __shfl_xor_sync(0xffffffffu, ql, 1);
                                int32_t qh_s = __dp4a(static_cast<int32_t>(xb[1]), 0x01010101, 0);
                                qh_s += __shfl_xor_sync(0xffffffffu, qh_s, 1);
                                {
                                    const int32_t s0 = __shfl_sync(0xffffffffu, ql,   r_c0 * 4u);
                                    const int32_t s1 = __shfl_sync(0xffffffffu, ql,   r_c0 * 4u + 2u);
                                    const int32_t s2 = __shfl_sync(0xffffffffu, qh_s, r_c0 * 4u);
                                    const int32_t s3 = __shfl_sync(0xffffffffu, qh_s, r_c0 * 4u + 2u);
                                    if (v_lo) acc[0] = __fadd_rn(acc[0], evalReducedTermsPreDecoded<CB>(dot_lo[0], dot_hi[0], sc0, ws0, s0, s1, s2, s3));
                                    if (v_hi) acc[2] = __fadd_rn(acc[2], evalReducedTermsPreDecoded<CB>(dot_lo[2], dot_hi[2], sc0, ws1, s0, s1, s2, s3));
                                }
                                {
                                    const int32_t s0 = __shfl_sync(0xffffffffu, ql,   r_c1 * 4u);
                                    const int32_t s1 = __shfl_sync(0xffffffffu, ql,   r_c1 * 4u + 2u);
                                    const int32_t s2 = __shfl_sync(0xffffffffu, qh_s, r_c1 * 4u);
                                    const int32_t s3 = __shfl_sync(0xffffffffu, qh_s, r_c1 * 4u + 2u);
                                    if (v_lo) acc[1] = __fadd_rn(acc[1], evalReducedTermsPreDecoded<CB>(dot_lo[1], dot_hi[1], sc1, ws0, s0, s1, s2, s3));
                                    if (v_hi) acc[3] = __fadd_rn(acc[3], evalReducedTermsPreDecoded<CB>(dot_lo[3], dot_hi[3], sc1, ws1, s0, s1, s2, s3));
                                }
                            }
                            else
                            {
                                int32_t s0_0 = 0, s0_1 = 0;
                                if constexpr (kNeedsSum)
                                {
                                    int32_t sl = __dp4a(static_cast<int32_t>(xb[0]), 0x01010101,
                                                        __dp4a(static_cast<int32_t>(xb[1]), 0x01010101, 0));
                                    sl += __shfl_xor_sync(0xffffffffu, sl, 1);
                                    sl += __shfl_xor_sync(0xffffffffu, sl, 2);
                                    s0_0 = __shfl_sync(0xffffffffu, sl, r_c0 * 4u);
                                    s0_1 = __shfl_sync(0xffffffffu, sl, r_c1 * 4u);
                                }
                                if (v_lo)
                                {
                                    acc[0] = __fadd_rn(acc[0], evalReducedTermsPreDecoded<CB>(dot_lo[0], dot_hi[0], sc0, ws0, s0_0, 0, 0, 0));
                                    acc[1] = __fadd_rn(acc[1], evalReducedTermsPreDecoded<CB>(dot_lo[1], dot_hi[1], sc1, ws0, s0_1, 0, 0, 0));
                                }
                                if (v_hi)
                                {
                                    acc[2] = __fadd_rn(acc[2], evalReducedTermsPreDecoded<CB>(dot_lo[2], dot_hi[2], sc0, ws1, s0_0, 0, 0, 0));
                                    acc[3] = __fadd_rn(acc[3], evalReducedTermsPreDecoded<CB>(dot_lo[3], dot_hi[3], sc1, ws1, s0_1, 0, 0, 0));
                                }
                            }
                        };

                        auto eval_block_from_words = [&](unsigned b, uint32_t q_w0, uint32_t q_w1, uint32_t q_w2,
                                                         const DecodedVerifierBlockScale &my_ws) __attribute__((always_inline)) {
                            uint32_t wa[4] = {0u, 0u, 0u, 0u};
                            const uint32_t w0_0 = __shfl_sync(0xffffffffu, q_w0, lane_row);
                            const uint32_t w0_1 = __shfl_sync(0xffffffffu, q_w0, lane_row + 8u);
                            const uint32_t w1_0 = __shfl_sync(0xffffffffu, q_w1, lane_row);
                            const uint32_t w1_1 = __shfl_sync(0xffffffffu, q_w1, lane_row + 8u);
                            if constexpr (CB == 15u || CB == 14u || CB == 13u)
                            {
                                const unsigned sh16 = (kword & 1u) << 4;
                                const uint32_t hi_0 = (CB == 15u) ? 0u : __shfl_sync(0xffffffffu, q_w2, lane_row);
                                const uint32_t hi_1 = (CB == 15u) ? 0u : __shfl_sync(0xffffffffu, q_w2, lane_row + 8u);
                                constexpr uint32_t kPositive = 0x002b1908u;
                                constexpr uint32_t kNegative = 0x00d5e7f8u;
                                auto dec_iq2 = [&](uint32_t idx_w, uint32_t sgn_w, uint32_t hi_w, unsigned g) __attribute__((always_inline)) -> uint32_t {
                                    uint32_t idx = (idx_w >> (8u * g)) & 0xffu;
                                    if constexpr (CB != 15u)
                                    {
                                        constexpr unsigned kHighBits = (CB == 13u) ? 2u : 1u;
                                        idx |= ((hi_w >> (kHighBits * g)) & ((1u << kHighBits) - 1u)) << 8;
                                    }
                                    uint32_t mag = 0u;
                                    if constexpr (CB == 13u)      mag = smem_iq2_lut ? smem_iq2_lut[idx] : __ldg(verifier_iq2_s_selectors.words + idx);
                                    else if constexpr (CB == 14u) mag = smem_iq2_lut ? smem_iq2_lut[idx] : __ldg(verifier_iq2_xs_selectors.words + idx);
                                    else                          mag = smem_iq2_lut ? smem_iq2_lut[idx] : __ldg(verifier_iq2_xxs_selectors.words + idx);
                                    const uint32_t sel = (mag | verifier_iq2_sign_selectors((sgn_w >> (8u * g)) & 0xffu)) >> sh16;
                                    return __byte_perm(kPositive, kNegative, sel);
                                };
                                if (v_lo) { wa[0] = dec_iq2(w0_0, w1_0, hi_0, g_lo); wa[2] = dec_iq2(w0_0, w1_0, hi_0, g_hi); }
                                if (v_hi) { wa[1] = dec_iq2(w0_1, w1_1, hi_1, g_lo); wa[3] = dec_iq2(w0_1, w1_1, hi_1, g_hi); }
                            }
                            else if constexpr (CB == 16u || CB == 17u)
                            {
                                constexpr int kHighStride = kIsIq1M ? 4 : 3;
                                const unsigned sh8 = (kword & 1u) << 3;
                                auto dec_iq1 = [&](uint32_t low_idx, uint32_t qh_w, unsigned g) __attribute__((always_inline)) -> uint32_t {
                                    const uint32_t idx = ((low_idx >> (8u * g)) & 0xffu) |
                                                         (((qh_w >> (kHighStride * g)) & 7u) << 8);
                                    const uint32_t tern = __ldg(compact_verifier_iq1_grid.words + idx);
                                    const uint32_t byte = (tern >> sh8) & 0xffu;
                                    const uint32_t pairs = (byte | (byte << 4)) & 0x0f0fu;
                                    const uint32_t selectors = (pairs | (pairs << 2)) & 0x3333u;
                                    return __byte_perm(0xff000100u, 0u, selectors);
                                };
                                if (v_lo) { wa[0] = dec_iq1(w0_0, w1_0, g_lo); wa[2] = dec_iq1(w0_0, w1_0, g_hi); }
                                if (v_hi) { wa[1] = dec_iq1(w0_1, w1_1, g_lo); wa[3] = dec_iq1(w0_1, w1_1, g_hi); }
                            }

                            DecodedVerifierBlockScale ws0{}, ws1{};
                            ws0.s_lo = __shfl_sync(0xffffffffu, my_ws.s_lo, lane_row);
                            ws1.s_lo = __shfl_sync(0xffffffffu, my_ws.s_lo, lane_row + 8u);
                            if constexpr (kDualScale || kNeedsSum)
                            {
                                ws0.s_hi = __shfl_sync(0xffffffffu, my_ws.s_hi, lane_row);
                                ws1.s_hi = __shfl_sync(0xffffffffu, my_ws.s_hi, lane_row + 8u);
                            }
                            if constexpr (kIsIq1M)
                            {
                                ws0.qh = static_cast<uint16_t>(w1_0);
                                ws1.qh = static_cast<uint16_t>(w1_1);
                            }
                            eval_8rows(b, wa, ws0, ws1, ab_lo, sr_sc_lo, acc_lo);
                            if (has_hi) eval_8rows(b, wa, ws0, ws1, ab_hi, sr_sc_hi, acc_hi);
                        };

                        if constexpr (kIq2Pipe1)
                        {
                            const unsigned col_l = col_base16 + lane;
                            uint2 v_cur = make_uint2(0u, 0u);
                            if (b_begin < b_end && v_lane16)
                                v_cur = ldGlobalCsU2(reinterpret_cast<const uint2 *>(w.payload + (static_cast<std::size_t>(b_begin) * n + col_l) * 8u));
                            uint32_t cached_sb_blk = ~0u;
#pragma unroll 1
                            for (unsigned b = b_begin; b < b_end; ++b)
                            {
                                uint2 v_nxt = make_uint2(0u, 0u);
                                if (b + 1u < b_end && v_lane16)
                                    v_nxt = ldGlobalCsU2(reinterpret_cast<const uint2 *>(w.payload + (static_cast<std::size_t>(b + 1u) * n + col_l) * 8u));
                                uint32_t q_w0 = v_cur.x, q_w1 = 0u;
                                DecodedVerifierBlockScale my_ws{};
                                if (v_lane16)
                                {
                                    const uint32_t code = extractTopBits4(v_cur.y);
                                    const uint32_t low = v_cur.y & 0x7f7f7f7fu;
                                    uint32_t pp = low ^ (low >> 4); pp ^= (pp >> 2); pp ^= (pp >> 1);
                                    q_w1 = low | ((pp & 0x01010101u) << 7);
                                    const uint32_t sb_blk = (b + meta_planes.superblock_phase) >> 3;
                                    if (sb_blk != cached_sb_blk)
                                    {
                                        cached_sb_blk = sb_blk;
                                        const auto addr = blockMajorAddress(meta_planes, b, col_l, n);
                                        cached_sb_raw = sb::loadSuperblock<15>(meta_planes.secondary, addr.superblock);
                                    }
                                    const StagedBlockMetadata meta = sb::decodeSuperblockMetadata<15>(code, cached_sb_raw);
                                    my_ws = decodeBlockScaleOnce<15>(meta.primary, meta.secondary, meta.emin, 0u);
                                }
                                eval_block_from_words(b, q_w0, q_w1, 0u, my_ws);
                                v_cur = v_nxt;
                            }
                        }
                        else
                        {
#pragma unroll 1
                            for (unsigned b = b_begin; b < b_end; ++b)
                            {
                                DecodedVerifierBlockScale my_ws{};
                                uint32_t q_w0 = 0u, q_w1 = 0u, q_w2 = 0u;
                                if (v_lane16)
                                {
                                    const std::size_t elem = static_cast<std::size_t>(b) * n + (col_base16 + lane);
                                    const uint8_t *pay = w.payload + elem * kPayloadBytes;
                                    uint32_t in_pay_code = 0u;
                                    uint16_t qh_out = 0u;
                                    if constexpr (CB == 15u)
                                    {
                                        const uint2 v = ldGlobalCsU2(reinterpret_cast<const uint2 *>(pay));
                                        q_w0 = v.x;
                                        if constexpr (kForm == NativeQuantisedMetadataReadForm::Coded)
                                            in_pay_code = extractTopBits4(v.y);
                                        const uint32_t low = v.y & 0x7f7f7f7fu;
                                        uint32_t pp = low ^ (low >> 4); pp ^= (pp >> 2); pp ^= (pp >> 1);
                                        q_w1 = low | ((pp & 0x01010101u) << 7);
                                    }
                                    else if constexpr (CB == 14u || CB == 13u)
                                    {
                                        VerifierOddGridPacket<1> pkt{};
                                        if (aligned4_odd) pkt = load_verifier_odd_grid_packet_aligned4<1>(pay);
                                        else
                                        {
                                            pkt.indices[0] = uint32_t{pay[0]} | (uint32_t{pay[1]} << 8) | (uint32_t{pay[2]} << 16) | (uint32_t{pay[3]} << 24);
                                            pkt.high_indices = pay[4];
                                            pkt.signs = uint32_t{pay[5]} | (uint32_t{pay[6]} << 8) | (uint32_t{pay[7]} << 16) | (uint32_t{pay[8]} << 24);
                                        }
                                        if constexpr (kForm == NativeQuantisedMetadataReadForm::Coded && CB == 14u)
                                            in_pay_code = extractTopBits4(pkt.signs) | ((pkt.high_indices >> 4) << 4);
                                        q_w0 = pkt.indices[0];
                                        q_w2 = pkt.high_indices;
                                        if constexpr (CB == 14u)
                                        {
                                            const uint32_t low = pkt.signs & 0x7f7f7f7fu;
                                            uint32_t pp = low ^ (low >> 4); pp ^= (pp >> 2); pp ^= (pp >> 1);
                                            q_w1 = low | ((pp & 0x01010101u) << 7);
                                        }
                                        else q_w1 = pkt.signs;
                                    }
                                    else
                                    {
                                        const auto *p16 = reinterpret_cast<const uint16_t *>(pay);
                                        const uint16_t a0 = ldGlobalCsU16(p16);
                                        const uint16_t a1 = ldGlobalCsU16(p16 + 1);
                                        const uint16_t qh = ldGlobalCsU16(p16 + 2);
                                        if constexpr (kForm == NativeQuantisedMetadataReadForm::Coded && CB == 16u)
                                            in_pay_code = static_cast<uint32_t>(qh >> 12) & 0xFu;
                                        q_w0 = uint32_t{a0} | (uint32_t{a1} << 16);
                                        q_w1 = static_cast<uint32_t>(qh);
                                        if constexpr (kIsIq1M) qh_out = qh;
                                    }
                                    const auto addr = blockMajorAddress(meta_planes, b, col_base16 + lane, n);
                                    const StagedBlockMetadata meta = loadVerifierBlockMetadataCached<CB, kForm>(
                                        meta_planes, addr, in_pay_code, cached_sb_idx, cached_sb_raw);
                                    my_ws = decodeBlockScaleOnce<CB>(meta.primary, meta.secondary, meta.emin, qh_out);
                                }
                                eval_block_from_words(b, q_w0, q_w1, q_w2, my_ws);
                            }
                        }

                        sh.iq2_tmma.partials[p_local][r_c0][lane_row]      = acc_lo[0];
                        sh.iq2_tmma.partials[p_local][r_c1][lane_row]      = acc_lo[1];
                        sh.iq2_tmma.partials[p_local][r_c0][lane_row + 8u] = acc_lo[2];
                        sh.iq2_tmma.partials[p_local][r_c1][lane_row + 8u] = acc_lo[3];
                        if (has_hi)
                        {
                            sh.iq2_tmma.partials[p_local][r_c0 + 8u][lane_row]      = acc_hi[0];
                            sh.iq2_tmma.partials[p_local][r_c1 + 8u][lane_row]      = acc_hi[1];
                            sh.iq2_tmma.partials[p_local][r_c0 + 8u][lane_row + 8u] = acc_hi[2];
                            sh.iq2_tmma.partials[p_local][r_c1 + 8u][lane_row + 8u] = acc_hi[3];
                        }
                    }
                }
                __syncthreads();
                const unsigned out_r = tid >> 4;
                const unsigned out_c = tid & 15u;
                if (static_cast<int>(out_r) < live_rows && (col_base16 + out_c) < n)
                {
#pragma unroll
                    for (unsigned po = 0u; po < 16u; ++po)
                        if (po < chunk16) out_acc = __fadd_rn(out_acc, sh.iq2_tmma.partials[po][out_r][out_c]);
                }
                __syncthreads();
            }
        });

        const unsigned out_r = tid >> 4;
        const unsigned out_c = tid & 15u;
        if (static_cast<int>(out_r) < live_rows && (col_base16 + out_c) < n)
            dst[static_cast<std::size_t>(dst_row_base + out_r) * n + (col_base16 + out_c)] = out_acc;
    }
#endif

    /**
     * @brief Adaptive roofline 16-col projection dispatcher (`M = 1..16`, strict 0-ULP!):
     *
     * Empirically calibrated on RTX 3090 (sm_86) for every `(CB, live_rows)`:
     * - Dense/Shared `Q8_0 (CB=19)`: `M == 1` -> `FastDp4a16`; `M >= 2` -> `TransposedMmaTile16` (`1.64x`).
     * - Dense/Shared `Q5_K (CB=7)`:  `M <= 4` -> `FastDp4a16`; `M >= 5` -> `TransposedMmaTile16` (`1.58x`).
     * - Dense/Shared `Q6_K (CB=8)`:  `M == 1` -> zero-SMEM `FastDp4a16`; `M = 2..8` -> `act8 FastDp4a16`;
     *                                `M >= 9` -> 1-pass `q6_act16 FastDp4a16` (`1.25x`, 50 regs).
     * - Gathered MoE `IQ2 (13..15)`: `r_cnt == 1..4` -> zero-SMEM 1-blk-pipelined `Dp4aPipe1`; `r_cnt >= 5` -> `TmmaPipe1`!
     * - Gathered MoE `IQ1 (16..17)`: `r_cnt == 1..4` -> `FastDp4a16`; `r_cnt >= 5` -> `TransposedMmaTile16Gathered`!
     */
    template <uint8_t CB, bool SplitQGate = false, bool Gathered = false, bool PrimaryOnly = false,
              bool AllowMma = true, bool EnableQ6M16 = false, bool Row1Only = false>
    __device__ __forceinline__ void verifierTile16BestRaw(
        const DeviceNativeQuantisedMatrixDesc &w,
        unsigned kb,
        unsigned bps,
        unsigned col_base16,
        int live_rows,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        VerifierProjectShared &sh,
        float *__restrict__ dst,
        unsigned dst_row_base = 0u,
        const int32_t *__restrict__ packed_rows = nullptr,
        float *__restrict__ dst_q = nullptr,
        float *__restrict__ dst_gate = nullptr,
        int q_dim = 0,
        const uint32_t *__restrict__ smem_iq2_lut = nullptr)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if constexpr (AllowMma && !Gathered && !Row1Only && (CB == 19u || CB == 7u))
        {
            const bool use_tmma = (CB == 19u) ? (live_rows >= 2) : (live_rows >= 5);
            if (use_tmma)
            {
                verifierTransposedMmaTile16Raw<CB, SplitQGate, PrimaryOnly>(
                    w, kb, bps, col_base16, live_rows, act_codes, act_scales, sh, dst,
                    dst_row_base, dst_q, dst_gate, q_dim);
                return;
            }
        }
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        constexpr bool kGatheredTmma =
            AllowMma && Gathered && !SplitQGate && !Row1Only &&
            (CB == 15u || CB == 14u || CB == 13u || CB == 16u || CB == 17u ||
             CB == 19u || CB == 8u || CB == 7u || CB == 6u || CB == 5u || CB == 24u || CB == 4u || CB == 12u);
        if constexpr (kGatheredTmma)
        {
            constexpr int kTmmaMinRows =
                (CB == 19u || CB == 8u) ? 2 :
                ((CB == 15u || CB == 14u || CB == 13u || CB == 16u || CB == 17u) ? 5 : 3);
            if (live_rows >= kTmmaMinRows)
            {
                verifierTransposedMmaTile16Gathered<CB, PrimaryOnly>(
                    w, kb, bps, col_base16, live_rows, act_codes, act_scales, sh, dst,
                    dst_row_base, packed_rows, smem_iq2_lut);
                return;
            }
            if constexpr (CB == 19u)
            {
                // Coalesced 2-thr/col 512B/warp uint4 fast path for gathered Q8_0 r_cnt == 1 (~90% of f7 experts!).
                const unsigned tid = threadIdx.x;
                const unsigned warp = tid >> 5;
                const unsigned lane = tid & 31u;
                const unsigned half_lane = lane >> 1;
                const unsigned half_part = lane & 1u;
                const unsigned n = static_cast<unsigned>(w.n);
                if (col_base16 >= n) return;
                const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
                const unsigned K = blocks * 32u;
                const unsigned col = col_base16 + half_lane;
                const bool valid_col = col < n;
                const unsigned sr0 = static_cast<unsigned>(__ldg(packed_rows) >> 8);
                const auto *a_i4 = reinterpret_cast<const int4 *>(act_codes + static_cast<std::size_t>(sr0) * K);
                const float *as0 = act_scales + static_cast<std::size_t>(sr0) * blocks;
                const auto *w_u4 = reinterpret_cast<const uint4 *>(w.payload);
                const auto *w_sc = static_cast<const uint16_t *>(w.scales);
                float out_acc = 0.0f;
#pragma unroll 1
                for (unsigned p_base = 0u; p_base < kb; p_base += 16u)
                {
                    const unsigned chunk = min(16u, kb - p_base);
#pragma unroll 1
                    for (unsigned po = warp; po < chunk; po += 8u)
                    {
                        const unsigned b_begin = (p_base + po) * bps;
                        const unsigned b_end = min(blocks, b_begin + bps);
                        float a0 = 0.0f;
                        if (valid_col)
                        {
#pragma unroll 1
                            for (unsigned b = b_begin; b < b_end; ++b)
                            {
                                const std::size_t elem = static_cast<std::size_t>(b) * n + col;
                                const uint4 wu = ldGlobalCsU4(w_u4 + elem * 2u + half_part);
                                const float ws = (half_part == 0u) ? __half2float(__ushort_as_half(ldGlobalCsU16(w_sc + elem))) : 0.0f;
                                const int4 av = __ldg(a_i4 + b * 2u + half_part);
                                int32_t d = __dp4a(static_cast<int32_t>(wu.w), av.w,
                                                   __dp4a(static_cast<int32_t>(wu.z), av.z,
                                                          __dp4a(static_cast<int32_t>(wu.y), av.y,
                                                                 __dp4a(static_cast<int32_t>(wu.x), av.x, 0))));
                                d += __shfl_xor_sync(0xffffffffu, d, 1);
                                if (half_part == 0u)
                                    a0 = __fadd_rn(a0, device_native_quantised_contract::singleScaleBlock(d, ws, __ldg(as0 + b)));
                            }
                            if (half_part == 0u)
                                sh.dp16.partials[po][0][half_lane] = a0;
                        }
                    }
                    __syncthreads();
                    if (tid < 16u && (col_base16 + tid) < n)
                    {
#pragma unroll
                        for (unsigned po = 0u; po < 16u; ++po)
                            if (po < chunk) out_acc = __fadd_rn(out_acc, sh.dp16.partials[po][0][tid]);
                    }
                    __syncthreads();
                }
                if (tid < 16u && (col_base16 + tid) < n)
                    dst[static_cast<std::size_t>(dst_row_base) * n + col_base16 + tid] = out_acc;
                return;
            }
            if constexpr (CB == 15u || CB == 14u || CB == 13u)
            {
                verifierTile16Iq2Dp4aPipe1Gathered<CB, PrimaryOnly>(
                    w, kb, bps, col_base16, live_rows, act_codes, act_scales, sh, dst,
                    dst_row_base, packed_rows, smem_iq2_lut);
                return;
            }
            if constexpr (CB == 8u)
            {
                verifierTile16FastDp4aRaw<8, false, true, PrimaryOnly, false, true, false>(
                    w, kb, bps, col_base16, live_rows, act_codes, act_scales, sh, dst,
                    dst_row_base, packed_rows, dst_q, dst_gate, q_dim, smem_iq2_lut);
                return;
            }
            if constexpr (CB == 7u || CB == 6u || CB == 5u || CB == 24u || CB == 4u || CB == 12u)
            {
                verifierTile16FastDp4aRaw<CB, false, true, PrimaryOnly, false, false, true>(
                    w, kb, bps, col_base16, live_rows, act_codes, act_scales, sh, dst,
                    dst_row_base, packed_rows, dst_q, dst_gate, q_dim, smem_iq2_lut);
                return;
            }
        }
        if constexpr (!(kGatheredTmma && (CB == 19u || CB == 15u || CB == 14u || CB == 13u ||
                                          CB == 8u || CB == 7u || CB == 6u || CB == 5u ||
                                          CB == 24u || CB == 4u || CB == 12u)))
#endif
        {
            verifierTile16FastDp4aRaw<CB, SplitQGate, Gathered, PrimaryOnly, EnableQ6M16, Row1Only, false>(
                w, kb, bps, col_base16, live_rows, act_codes, act_scales, sh, dst,
                dst_row_base, packed_rows, dst_q, dst_gate, q_dim, smem_iq2_lut);
        }
    }

    /** @brief Roofline 16-col dense projection dispatcher (`GDN`/`QSA`, M = 1..16, 1-pass M16 Q6_K, 0-ULP!). */
    template <uint8_t CB, bool SplitQGate = false>
    __device__ __forceinline__ void verifierDenseTile16Best(
        const VerifierProjection &proj,
        unsigned col_base16,
        int live_rows,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        VerifierProjectShared &sh,
        float *__restrict__ dst_q = nullptr,
        float *__restrict__ dst_gate = nullptr,
        int q_dim = 0)
    {
        verifierTile16BestRaw<CB, SplitQGate, false, false, true, (CB == 8u)>(
            proj.weights, static_cast<unsigned>(proj.k_partitions),
            static_cast<unsigned>(proj.blocks_per_partition),
            col_base16, live_rows, act_codes, act_scales, sh, proj.output,
            0u, nullptr, dst_q, dst_gate, q_dim);
    }

    /**
     * @brief 1-PASS M = 1..16 Down engine (`bps == 1`, 0-ULP!):
     *
     * Supports BOTH pre-quantized Q8 (`pre_q8_c != nullptr`, eliminating 10x redundant `SwiGLU` `expf()` across
     * the 10 column-tiles of each routed expert!) AND on-the-fly FP32 `SwiGLU-Q8` (`pre_q8_c == nullptr`):
     * - `Q2_0 (26)` `r_cnt >= 5` + `pre_q8_c`: 56-reg ZERO-SMEM ZERO-BARRIER 1-blk-pipelined Transposed IMMA (`1.66x-2.22x`!).
     * - `Q2_0 (26)` `r_cnt = 1..4`: 47-reg 1-blk-pipelined 1-pass `a0..a3` DP4A (flat `22.5 us` across `r_cnt = 1..4`!).
     * - `IQ1_S (16)` `r_cnt >= 5`: Transposed IMMA reading `sh.shared_act`; `r_cnt = 1..4`: superblock-cached DP4A.
     * - All other codebooks: fast `int4` memcpy of `pre_q8_c` into `sh.shared_act` + `r0 += 4` DP4A.
     */
    template <uint8_t CB, bool PrimaryOnly = false, bool AllowMma = false, bool AllowPreQ8 = true, bool PartitionedBps = false, bool AlwaysPreQ8 = false>
    __device__ __forceinline__ void verifierDirectDownMma256FromF32(
        const DeviceNativeQuantisedMatrixDesc &w,
        unsigned col_base256,
        int r_cnt,
        const std::int32_t *__restrict__ packed_rows,
        const void *__restrict__ act_p0,
        const void *__restrict__ act_p1,
        bool act_is_pre_q8,
        unsigned row_base,
        int inter_dim,
        VerifierProjectShared &sh,
        float *__restrict__ dst_out,
        int dst_stride_n,
        bool scatter_route_partials,
        int top_k,
        unsigned bps = 1u)
    {
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned bps_eff = PartitionedBps ? max(1u, bps) : 1u;
        (void)bps_eff;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        // FAST PATH A: Q2_0 (CB=26) reading pre-quantized Q8 directly via __ldg (ZERO __syncthreads()!).
        // - r_cnt == 1: zero-SMEM 2-block-ahead ld.global.cs DP4A (256 cols/CTA).
        // - r_cnt >= 2: all-32-lane coalesced ld.global.cs.v2.u32 IMMA (32 cols/warp), shared xb across
        //   both 16-col halves, and per-warp SMEM transpose in sh.ldm32.part[warp] (__syncwarp only)
        //   for 100% coalesced 32-lane global stores. Exact ascending b=0..blocks-1 (or exact bps-partitioned)
        //   __fadd_rn order (0-ULP).
        if constexpr (AllowMma && CB == 26u)
        {
            if (act_is_pre_q8)
            {
                const auto *pre_q8_c = static_cast<const int8_t *>(act_p0);
                const auto *pre_q8_s = static_cast<const float *>(act_p1);
                const auto *w_sc = static_cast<const uint16_t *>(w.scales);
                const auto expand_q2_0 = [](uint32_t byte) __attribute__((always_inline)) -> uint32_t {
                    const uint32_t pairs = (byte | (byte << 4)) & 0x0f0fu;
                    const uint32_t sel = (pairs | (pairs << 2)) & 0x3333u;
                    return __byte_perm(0x020100ffu, 0u, sel);
                };
                if (r_cnt == 1)
                {
                    const unsigned col = col_base256 + tid;
                    if (col < n)
                    {
                        uint2 v_c0 = make_uint2(0u, 0u);
                        uint16_t s_c0 = 0u;
                        uint2 v_c1 = make_uint2(0u, 0u);
                        uint16_t s_c1 = 0u;
                        if (blocks > 0u)
                        {
                            v_c0 = ldGlobalCsU2(reinterpret_cast<const uint2 *>(w.payload + static_cast<std::size_t>(col) * 8u));
                            s_c0 = ldGlobalCsU16(w_sc + col);
                        }
                        if (blocks > 1u)
                        {
                            const std::size_t e1 = static_cast<std::size_t>(n) + col;
                            v_c1 = ldGlobalCsU2(reinterpret_cast<const uint2 *>(w.payload + e1 * 8u));
                            s_c1 = ldGlobalCsU16(w_sc + e1);
                        }
                        const int8_t *act_r0 = pre_q8_c + static_cast<std::size_t>(row_base) * static_cast<unsigned>(inter_dim);
                        const float *asc_r0 = pre_q8_s + static_cast<std::size_t>(row_base) * blocks;
                        float a0 = 0.0f;
                        float p0 = 0.0f;
                        unsigned rem = bps_eff;
                        (void)p0; (void)rem;
#pragma unroll 1
                        for (unsigned b = 0u; b < blocks; ++b)
                        {
                            uint2 v_n = make_uint2(0u, 0u);
                            uint16_t s_n = 0u;
                            if (b + 2u < blocks)
                            {
                                const std::size_t en = static_cast<std::size_t>(b + 2u) * n + col;
                                v_n = ldGlobalCsU2(reinterpret_cast<const uint2 *>(w.payload + en * 8u));
                                s_n = ldGlobalCsU16(w_sc + en);
                            }
                            int32_t ww[8];
#pragma unroll
                            for (int g = 0; g < 4; ++g)
                            {
                                ww[g]     = static_cast<int32_t>(expand_q2_0((v_c0.x >> (8 * g)) & 0xffu));
                                ww[g + 4] = static_cast<int32_t>(expand_q2_0((v_c0.y >> (8 * g)) & 0xffu));
                            }
                            const float ws = __half2float(__ushort_as_half(s_c0));
                            const int4 *a4 = reinterpret_cast<const int4 *>(act_r0 + b * 32u);
                            const int4 al = __ldg(a4);
                            const int4 ah = __ldg(a4 + 1);
                            int32_t d = __dp4a(ww[3], al.w, __dp4a(ww[2], al.z, __dp4a(ww[1], al.y, __dp4a(ww[0], al.x, 0))));
                            d = __dp4a(ww[7], ah.w, __dp4a(ww[6], ah.z, __dp4a(ww[5], ah.y, __dp4a(ww[4], ah.x, d))));
                            const float term = device_native_quantised_contract::singleScaleBlock(d, ws, __ldg(asc_r0 + b));
                            if constexpr (PartitionedBps)
                            {
                                p0 = __fadd_rn(p0, term);
                                if (--rem == 0u || b + 1u == blocks)
                                {
                                    a0 = __fadd_rn(a0, p0);
                                    p0 = 0.0f;
                                    rem = bps_eff;
                                }
                            }
                            else
                            {
                                a0 = __fadd_rn(a0, term);
                            }
                            v_c0 = v_c1;
                            s_c0 = s_c1;
                            v_c1 = v_n;
                            s_c1 = s_n;
                        }
                        if constexpr (PartitionedBps)
                            a0 = __fadd_rn(a0, 0.0f);
                        storeVerifierOutputRow(dst_out, dst_stride_n, col, 0, a0, scatter_route_partials, packed_rows, top_k);
                    }
                    return;
                }
                if constexpr (PartitionedBps)
                {
                    // r_cnt in [2, 4] under PartitionedBps: 1-pass zero-SMEM 2-block-ahead coalesced Q2_0 DP4A.
                    // Avoids the 8-row IMMA SMEM partial-fold + transpose overhead when 50-75% of IMMA rows are idle
                    // while still decoding expand_q2_0 once per block across all r_cnt active rows (exact 0-ULP).
                    if (r_cnt <= 4)
                    {
                        const unsigned col = col_base256 + tid;
                        if (col < n)
                        {
                            uint2 v_c0 = make_uint2(0u, 0u);
                            uint2 v_c1 = make_uint2(0u, 0u);
                            uint16_t s0_i = 0u;
                            uint16_t s1_i = 0u;
                            if (blocks > 0u)
                            {
                                v_c0 = ldGlobalCsU2(reinterpret_cast<const uint2 *>(w.payload + static_cast<std::size_t>(col) * 8u));
                                s0_i = ldGlobalCsU16(w_sc + col);
                            }
                            if (blocks > 1u)
                            {
                                const std::size_t e1 = static_cast<std::size_t>(n) + col;
                                v_c1 = ldGlobalCsU2(reinterpret_cast<const uint2 *>(w.payload + e1 * 8u));
                                s1_i = ldGlobalCsU16(w_sc + e1);
                            }
                            uint32_t s01 = static_cast<uint32_t>(s0_i) | (static_cast<uint32_t>(s1_i) << 16);
                            const unsigned row_stride_i8 = static_cast<unsigned>(inter_dim);
                            const int8_t *act_base = pre_q8_c + static_cast<std::size_t>(row_base) * row_stride_i8;
                            const float *asc_base = pre_q8_s + static_cast<std::size_t>(row_base) * blocks;
                            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                            unsigned rem = bps_eff;
#pragma unroll 1
                            for (unsigned b = 0u; b < blocks; ++b)
                            {
                                uint2 v_n = make_uint2(0u, 0u);
                                uint16_t s_n = 0u;
                                if (b + 2u < blocks)
                                {
                                    const std::size_t en = static_cast<std::size_t>(b + 2u) * n + col;
                                    v_n = ldGlobalCsU2(reinterpret_cast<const uint2 *>(w.payload + en * 8u));
                                    s_n = ldGlobalCsU16(w_sc + en);
                                }
                                int32_t ww[8];
#pragma unroll
                                for (int g = 0; g < 4; ++g)
                                {
                                    ww[g]     = static_cast<int32_t>(expand_q2_0((v_c0.x >> (8 * g)) & 0xffu));
                                    ww[g + 4] = static_cast<int32_t>(expand_q2_0((v_c0.y >> (8 * g)) & 0xffu));
                                }
                                const float ws = __half2float(__ushort_as_half(static_cast<uint16_t>(s01 & 0xffffu)));
                                const auto eval_q2_row = [&](unsigned r_off, float &p_acc) __attribute__((always_inline)) {
                                    const int4 *a4 = reinterpret_cast<const int4 *>(
                                        act_base + static_cast<std::size_t>(r_off) * row_stride_i8 + b * 32u);
                                    const int4 al = __ldg(a4);
                                    const int4 ah = __ldg(a4 + 1);
                                    int32_t d = __dp4a(ww[3], al.w, __dp4a(ww[2], al.z, __dp4a(ww[1], al.y, __dp4a(ww[0], al.x, 0))));
                                    d = __dp4a(ww[7], ah.w, __dp4a(ww[6], ah.z, __dp4a(ww[5], ah.y, __dp4a(ww[4], ah.x, d))));
                                    p_acc = __fadd_rn(
                                        p_acc,
                                        device_native_quantised_contract::singleScaleBlock(
                                            d, ws, __ldg(asc_base + static_cast<std::size_t>(r_off) * blocks + b)));
                                };
                                eval_q2_row(0u, p0);
                                eval_q2_row(1u, p1);
                                if (r_cnt > 2) eval_q2_row(2u, p2);
                                if (r_cnt > 3) eval_q2_row(3u, p3);
                                if (--rem == 0u || b + 1u == blocks)
                                {
                                    a0 = __fadd_rn(a0, p0); p0 = 0.0f;
                                    a1 = __fadd_rn(a1, p1); p1 = 0.0f;
                                    if (r_cnt > 2) { a2 = __fadd_rn(a2, p2); p2 = 0.0f; }
                                    if (r_cnt > 3) { a3 = __fadd_rn(a3, p3); p3 = 0.0f; }
                                    rem = bps_eff;
                                }
                                v_c0 = v_c1;
                                v_c1 = v_n;
                                s01 = (s01 >> 16) | (static_cast<uint32_t>(s_n) << 16);
                            }
                            storeVerifierOutputRow(dst_out, dst_stride_n, col, 0, __fadd_rn(a0, 0.0f), scatter_route_partials, packed_rows, top_k);
                            storeVerifierOutputRow(dst_out, dst_stride_n, col, 1, __fadd_rn(a1, 0.0f), scatter_route_partials, packed_rows, top_k);
                            if (r_cnt > 2)
                                storeVerifierOutputRow(dst_out, dst_stride_n, col, 2, __fadd_rn(a2, 0.0f), scatter_route_partials, packed_rows, top_k);
                            if (r_cnt > 3)
                                storeVerifierOutputRow(dst_out, dst_stride_n, col, 3, __fadd_rn(a3, 0.0f), scatter_route_partials, packed_rows, top_k);
                        }
                        return;
                    }
                }

                // r_cnt >= 2 (!PartitionedBps) or r_cnt >= 5 (PartitionedBps): 32-lane all-active coalesced Q2_0 IMMA.
                unsigned tf_q2;
                asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tf_q2));
                const unsigned warp_q2 = tf_q2 >> 5;
                const unsigned lane_q2 = tf_q2 & 31u;
                const unsigned col_base32 = col_base256 + warp_q2 * 32u;
                if (col_base32 < n)
                {
                    const unsigned col_l = col_base32 + lane_q2;
                    const bool v_l = (col_l < n);
                    const unsigned lane_row = lane_q2 >> 2;
                    const unsigned kword = lane_q2 & 3u;
                    const unsigned r_c0 = kword * 2u;
                    const auto *act_w = reinterpret_cast<const uint32_t *>(pre_q8_c);
                    const unsigned inter_w32 = static_cast<unsigned>(inter_dim) >> 2;
                    if constexpr (PartitionedBps)
                    {
                        // 2-block-ahead software-pipelined 8-row-striped PartitionedBps Q2_0 IMMA:
                        // outer accumulators live in sh.ldm32.part[warp_q2][8..15][lane_q2] (0 extra regs, 0B spills!).
#pragma unroll 1
                        for (int r_base = 0; r_base < r_cnt; r_base += 8)
                        {
                            const int rc = min(8, r_cnt - r_base);
                            const unsigned r_lo_idx = static_cast<unsigned>(r_base + min(static_cast<int>(lane_row), rc - 1));
                            const unsigned sc_lo_r = static_cast<unsigned>(r_base + min(static_cast<int>(lane_q2), rc - 1));
#pragma unroll
                            for (unsigned i = 0u; i < 8u; ++i)
                                sh.ldm32.part[warp_q2][8u + i][lane_q2] = 0.0f;
                            float plA[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            float plB[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            uint2 v_c0 = make_uint2(0u, 0u);
                            uint2 v_c1 = make_uint2(0u, 0u);
                            uint16_t s0_i = 0u, s1_i = 0u;
                            if (v_l && blocks > 0u)
                            {
                                v_c0 = ldGlobalCsU2(reinterpret_cast<const uint2 *>(w.payload + static_cast<std::size_t>(col_l) * 8u));
                                s0_i = ldGlobalCsU16(w_sc + col_l);
                            }
                            if (v_l && blocks > 1u)
                            {
                                const std::size_t e1 = static_cast<std::size_t>(n) + col_l;
                                v_c1 = ldGlobalCsU2(reinterpret_cast<const uint2 *>(w.payload + e1 * 8u));
                                s1_i = ldGlobalCsU16(w_sc + e1);
                            }
                            uint32_t s01_q2 = static_cast<uint32_t>(s0_i) | (static_cast<uint32_t>(s1_i) << 16);
                            unsigned rem_q2 = bps_eff;
#pragma unroll 1
                            for (unsigned b = 0u; b < blocks; ++b)
                            {
                                uint2 v_n = make_uint2(0u, 0u);
                                uint16_t s_n = 0u;
                                if (v_l && b + 2u < blocks)
                                {
                                    const std::size_t en = static_cast<std::size_t>(b + 2u) * n + col_l;
                                    v_n = ldGlobalCsU2(reinterpret_cast<const uint2 *>(w.payload + en * 8u));
                                    s_n = ldGlobalCsU16(w_sc + en);
                                }
                                const float my_ws = v_l ? __half2float(__ushort_as_half(static_cast<uint16_t>(s01_q2 & 0xffffu))) : 0.0f;
                                const unsigned ab_lo = (row_base + r_lo_idx) * inter_w32 + b * 8u + kword;
                                const uint32_t xbL[2] = {__ldg(act_w + ab_lo), __ldg(act_w + ab_lo + 4u)};
                                const float my_scL = (lane_q2 < 8u) ? __ldg(pre_q8_s + (row_base + sc_lo_r) * blocks + b) : 0.0f;
                                const float sc0L = __shfl_sync(0xffffffffu, my_scL, r_c0);
                                const float sc1L = __shfl_sync(0xffffffffu, my_scL, r_c0 + 1u);
                                auto do16p = [&](unsigned off16, float (&pl)[4]) __attribute__((always_inline)) {
                                    const unsigned sh8_l = kword * 8u;
                                    const uint32_t vx0 = __shfl_sync(0xffffffffu, v_c0.x, off16 + lane_row);
                                    const uint32_t vy0 = __shfl_sync(0xffffffffu, v_c0.y, off16 + lane_row);
                                    const uint32_t vx1 = __shfl_sync(0xffffffffu, v_c0.x, off16 + lane_row + 8u);
                                    const uint32_t vy1 = __shfl_sync(0xffffffffu, v_c0.y, off16 + lane_row + 8u);
                                    const float ws0 = __shfl_sync(0xffffffffu, my_ws, off16 + lane_row);
                                    const float ws1 = __shfl_sync(0xffffffffu, my_ws, off16 + lane_row + 8u);
                                    const uint32_t wa[4] = {
                                        expand_q2_0((vx0 >> sh8_l) & 0xffu),
                                        expand_q2_0((vx1 >> sh8_l) & 0xffu),
                                        expand_q2_0((vy0 >> sh8_l) & 0xffu),
                                        expand_q2_0((vy1 >> sh8_l) & 0xffu)
                                    };
                                    int32_t dL[4] = {0, 0, 0, 0};
                                    mmaM16N8K32(dL, wa, xbL);
                                    pl[0] = __fadd_rn(pl[0], device_native_quantised_contract::singleScaleBlock(dL[0], ws0, sc0L));
                                    pl[1] = __fadd_rn(pl[1], device_native_quantised_contract::singleScaleBlock(dL[1], ws0, sc1L));
                                    pl[2] = __fadd_rn(pl[2], device_native_quantised_contract::singleScaleBlock(dL[2], ws1, sc0L));
                                    pl[3] = __fadd_rn(pl[3], device_native_quantised_contract::singleScaleBlock(dL[3], ws1, sc1L));
                                };
                                do16p(0u, plA);
                                do16p(16u, plB);
                                if (--rem_q2 == 0u || b + 1u == blocks)
                                {
#pragma unroll
                                    for (unsigned i = 0u; i < 4u; ++i)
                                    {
                                        sh.ldm32.part[warp_q2][8u + i][lane_q2] =
                                            __fadd_rn(sh.ldm32.part[warp_q2][8u + i][lane_q2], plA[i]);
                                        sh.ldm32.part[warp_q2][12u + i][lane_q2] =
                                            __fadd_rn(sh.ldm32.part[warp_q2][12u + i][lane_q2], plB[i]);
                                        plA[i] = 0.0f;
                                        plB[i] = 0.0f;
                                    }
                                    rem_q2 = bps_eff;
                                }
                                v_c0 = v_c1;
                                v_c1 = v_n;
                                s01_q2 = (s01_q2 >> 16) | (static_cast<uint32_t>(s_n) << 16);
                            }
                            const unsigned r_c1 = r_c0 + 1u;
                            sh.ldm32.part[warp_q2][r_c0][lane_row]        = __fadd_rn(sh.ldm32.part[warp_q2][8u][lane_q2], 0.0f);
                            sh.ldm32.part[warp_q2][r_c1][lane_row]        = __fadd_rn(sh.ldm32.part[warp_q2][9u][lane_q2], 0.0f);
                            sh.ldm32.part[warp_q2][r_c0][lane_row + 8u]   = __fadd_rn(sh.ldm32.part[warp_q2][10u][lane_q2], 0.0f);
                            sh.ldm32.part[warp_q2][r_c1][lane_row + 8u]   = __fadd_rn(sh.ldm32.part[warp_q2][11u][lane_q2], 0.0f);
                            sh.ldm32.part[warp_q2][r_c0][16u + lane_row]  = __fadd_rn(sh.ldm32.part[warp_q2][12u][lane_q2], 0.0f);
                            sh.ldm32.part[warp_q2][r_c1][16u + lane_row]  = __fadd_rn(sh.ldm32.part[warp_q2][13u][lane_q2], 0.0f);
                            sh.ldm32.part[warp_q2][r_c0][24u + lane_row]  = __fadd_rn(sh.ldm32.part[warp_q2][14u][lane_q2], 0.0f);
                            sh.ldm32.part[warp_q2][r_c1][24u + lane_row]  = __fadd_rn(sh.ldm32.part[warp_q2][15u][lane_q2], 0.0f);
                            __syncwarp(0xffffffffu);
                            if (v_l)
                            {
                                for (int r = 0; r < rc; ++r)
                                {
                                    storeVerifierOutputRow(
                                        dst_out, dst_stride_n, col_l, r_base + r, sh.ldm32.part[warp_q2][r][lane_q2],
                                        scatter_route_partials, packed_rows, top_k);
                                }
                            }
                            if (r_base + 8 < r_cnt)
                                __syncwarp(0xffffffffu);
                        }
                    }
                    else
                    {
                    const bool has_hi = (r_cnt > 8);
                    float alA[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float ahA[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float alB[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float ahB[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
                    for (unsigned b = 0u; b < blocks; ++b)
                    {
                        uint2 v_cur = make_uint2(0u, 0u);
                        uint16_t s_cur = 0u;
                        if (v_l)
                        {
                            const std::size_t en = static_cast<std::size_t>(b) * n + col_l;
                            v_cur = ldGlobalCsU2(reinterpret_cast<const uint2 *>(w.payload + en * 8u));
                            s_cur = ldGlobalCsU16(w_sc + en);
                        }
                        const float my_ws = v_l ? __half2float(__ushort_as_half(s_cur)) : 0.0f;
                        const unsigned r_lo_idx = static_cast<unsigned>(min(static_cast<int>(lane_row), r_cnt - 1));
                        const unsigned ab_lo = (row_base + r_lo_idx) * inter_w32 + b * 8u + kword;
                        const uint32_t xbL[2] = {__ldg(act_w + ab_lo), __ldg(act_w + ab_lo + 4u)};
                        const unsigned sc_lo_r = static_cast<unsigned>(min(static_cast<int>(lane_q2), r_cnt - 1));
                        const float my_scL = (lane_q2 < 8u) ? __ldg(pre_q8_s + (row_base + sc_lo_r) * blocks + b) : 0.0f;
                        const float sc0L = __shfl_sync(0xffffffffu, my_scL, r_c0);
                        const float sc1L = __shfl_sync(0xffffffffu, my_scL, r_c0 + 1u);
                        auto do16 = [&](unsigned off16, float (&al)[4], float (&ah)[4]) __attribute__((always_inline)) {
                            const unsigned sh8_l = kword * 8u;
                            const uint32_t vx0 = __shfl_sync(0xffffffffu, v_cur.x, off16 + lane_row);
                            const uint32_t vy0 = __shfl_sync(0xffffffffu, v_cur.y, off16 + lane_row);
                            const uint32_t vx1 = __shfl_sync(0xffffffffu, v_cur.x, off16 + lane_row + 8u);
                            const uint32_t vy1 = __shfl_sync(0xffffffffu, v_cur.y, off16 + lane_row + 8u);
                            const float ws0 = __shfl_sync(0xffffffffu, my_ws, off16 + lane_row);
                            const float ws1 = __shfl_sync(0xffffffffu, my_ws, off16 + lane_row + 8u);
                            const uint32_t wa[4] = {
                                expand_q2_0((vx0 >> sh8_l) & 0xffu),
                                expand_q2_0((vx1 >> sh8_l) & 0xffu),
                                expand_q2_0((vy0 >> sh8_l) & 0xffu),
                                expand_q2_0((vy1 >> sh8_l) & 0xffu)
                            };
                            int32_t dL[4] = {0, 0, 0, 0};
                            mmaM16N8K32(dL, wa, xbL);
                            al[0] = __fadd_rn(al[0], device_native_quantised_contract::singleScaleBlock(dL[0], ws0, sc0L));
                            al[1] = __fadd_rn(al[1], device_native_quantised_contract::singleScaleBlock(dL[1], ws0, sc1L));
                            al[2] = __fadd_rn(al[2], device_native_quantised_contract::singleScaleBlock(dL[2], ws1, sc0L));
                            al[3] = __fadd_rn(al[3], device_native_quantised_contract::singleScaleBlock(dL[3], ws1, sc1L));
                            if (has_hi)
                            {
                                const unsigned r_hi_idx = static_cast<unsigned>(min(static_cast<int>(lane_row) + 8, r_cnt - 1));
                                const unsigned ab_hi = (row_base + r_hi_idx) * inter_w32 + b * 8u + kword;
                                const uint32_t xbH[2] = {__ldg(act_w + ab_hi), __ldg(act_w + ab_hi + 4u)};
                                const unsigned sc_hi_r = static_cast<unsigned>(min(static_cast<int>(lane_q2) + 8, r_cnt - 1));
                                const float my_scH = (lane_q2 < 8u) ? __ldg(pre_q8_s + (row_base + sc_hi_r) * blocks + b) : 0.0f;
                                const float sc0H = __shfl_sync(0xffffffffu, my_scH, r_c0);
                                const float sc1H = __shfl_sync(0xffffffffu, my_scH, r_c0 + 1u);
                                int32_t dH[4] = {0, 0, 0, 0};
                                mmaM16N8K32(dH, wa, xbH);
                                ah[0] = __fadd_rn(ah[0], device_native_quantised_contract::singleScaleBlock(dH[0], ws0, sc0H));
                                ah[1] = __fadd_rn(ah[1], device_native_quantised_contract::singleScaleBlock(dH[1], ws0, sc1H));
                                ah[2] = __fadd_rn(ah[2], device_native_quantised_contract::singleScaleBlock(dH[2], ws1, sc0H));
                                ah[3] = __fadd_rn(ah[3], device_native_quantised_contract::singleScaleBlock(dH[3], ws1, sc1H));
                            }
                        };
                        do16(0u, alA, ahA);
                        do16(16u, alB, ahB);
                    }
                    // Per-warp transpose inside sh.ldm32.part[warp_q2] (disjoint per warp -> __syncwarp only!).
                    const unsigned r_c1 = r_c0 + 1u;
                    sh.ldm32.part[warp_q2][r_c0][lane_row]        = alA[0];
                    sh.ldm32.part[warp_q2][r_c1][lane_row]        = alA[1];
                    sh.ldm32.part[warp_q2][r_c0][lane_row + 8u]   = alA[2];
                    sh.ldm32.part[warp_q2][r_c1][lane_row + 8u]   = alA[3];
                    sh.ldm32.part[warp_q2][r_c0][16u + lane_row]  = alB[0];
                    sh.ldm32.part[warp_q2][r_c1][16u + lane_row]  = alB[1];
                    sh.ldm32.part[warp_q2][r_c0][24u + lane_row]  = alB[2];
                    sh.ldm32.part[warp_q2][r_c1][24u + lane_row]  = alB[3];
                    if (has_hi)
                    {
                        sh.ldm32.part[warp_q2][r_c0 + 8u][lane_row]        = ahA[0];
                        sh.ldm32.part[warp_q2][r_c1 + 8u][lane_row]        = ahA[1];
                        sh.ldm32.part[warp_q2][r_c0 + 8u][lane_row + 8u]   = ahA[2];
                        sh.ldm32.part[warp_q2][r_c1 + 8u][lane_row + 8u]   = ahA[3];
                        sh.ldm32.part[warp_q2][r_c0 + 8u][16u + lane_row]  = ahB[0];
                        sh.ldm32.part[warp_q2][r_c1 + 8u][16u + lane_row]  = ahB[1];
                        sh.ldm32.part[warp_q2][r_c0 + 8u][24u + lane_row]  = ahB[2];
                        sh.ldm32.part[warp_q2][r_c1 + 8u][24u + lane_row]  = ahB[3];
                    }
                    __syncwarp(0xffffffffu);
                    if (v_l)
                    {
                        for (int r = 0; r < r_cnt; ++r)
                        {
                            storeVerifierOutputRow(
                                dst_out, dst_stride_n, col_l, r, sh.ldm32.part[warp_q2][r][lane_q2],
                                scatter_route_partials, packed_rows, top_k);
                        }
                    }
                    }
                }
                return;
            }
        }
#endif

        // Stage ALL r_cnt <= 16 rows of Q8 into sh.shared_act ONCE (fast int4 memcpy if pre-quantized, else on-the-fly SwiGLU-Q8!)
        if constexpr (AlwaysPreQ8)
        {
            const auto *pre_q8_c = static_cast<const int8_t *>(act_p0);
            const auto *pre_q8_s = static_cast<const float *>(act_p1);
            const unsigned i4_per_row = static_cast<unsigned>(inter_dim) >> 4;
            const unsigned total_i4 = static_cast<unsigned>(r_cnt) * i4_per_row;
#pragma unroll 1
            for (unsigned idx = tid; idx < total_i4; idx += 256u)
            {
                const unsigned ri = idx / i4_per_row;
                const unsigned j = idx - ri * i4_per_row;
                reinterpret_cast<int4 *>(sh.shared_act.codes[ri])[j] =
                    __ldg(reinterpret_cast<const int4 *>(pre_q8_c + static_cast<std::size_t>(row_base + ri) * static_cast<unsigned>(inter_dim)) + j);
            }
            const unsigned total_sc = static_cast<unsigned>(r_cnt) * blocks;
#pragma unroll 1
            for (unsigned idx = tid; idx < total_sc; idx += 256u)
            {
                const unsigned ri = idx / blocks;
                const unsigned b = idx - ri * blocks;
                sh.shared_act.scales[ri][b] = __ldg(pre_q8_s + static_cast<std::size_t>(row_base + ri) * blocks + b);
            }
        }
        else if constexpr (AllowPreQ8)
        {
            if (act_is_pre_q8)
            {
                const auto *pre_q8_c = static_cast<const int8_t *>(act_p0);
                const auto *pre_q8_s = static_cast<const float *>(act_p1);
                const unsigned i4_per_row = static_cast<unsigned>(inter_dim) >> 4;
                const unsigned total_i4 = static_cast<unsigned>(r_cnt) * i4_per_row;
#pragma unroll 1
                for (unsigned idx = tid; idx < total_i4; idx += 256u)
                {
                    const unsigned ri = idx / i4_per_row;
                    const unsigned j = idx - ri * i4_per_row;
                    reinterpret_cast<int4 *>(sh.shared_act.codes[ri])[j] =
                        __ldg(reinterpret_cast<const int4 *>(pre_q8_c + static_cast<std::size_t>(row_base + ri) * static_cast<unsigned>(inter_dim)) + j);
                }
                const unsigned total_sc = static_cast<unsigned>(r_cnt) * blocks;
#pragma unroll 1
                for (unsigned idx = tid; idx < total_sc; idx += 256u)
                {
                    const unsigned ri = idx / blocks;
                    const unsigned b = idx - ri * blocks;
                    sh.shared_act.scales[ri][b] = __ldg(pre_q8_s + static_cast<std::size_t>(row_base + ri) * blocks + b);
                }
            }
            else
            {
                const auto *g_f32 = static_cast<const float *>(act_p0);
                const auto *u_f32 = static_cast<const float *>(act_p1);
                const unsigned total_blks = static_cast<unsigned>(r_cnt) * blocks;
#pragma unroll 1
                for (unsigned bi = warp; bi < total_blks; bi += 8u)
                {
                    const unsigned ri = bi / blocks;
                    const unsigned b = bi - ri * blocks;
                    const std::size_t off =
                        static_cast<std::size_t>(row_base + ri) * static_cast<unsigned>(inter_dim) + b * 32u + lane;
                    const float g = __ldg(g_f32 + off);
                    const float u = __ldg(u_f32 + off);
                    const float y = (g / (1.0f + expf(-g))) * u;
                    verifierQuantizeBlock32(y, sh.shared_act.codes[ri] + b * 32u, &sh.shared_act.scales[ri][b], lane);
                }
            }
        }
        else
        {
            const auto *g_f32 = static_cast<const float *>(act_p0);
            const auto *u_f32 = static_cast<const float *>(act_p1);
            const unsigned total_blks = static_cast<unsigned>(r_cnt) * blocks;
#pragma unroll 1
            for (unsigned bi = warp; bi < total_blks; bi += 8u)
            {
                const unsigned ri = bi / blocks;
                const unsigned b = bi - ri * blocks;
                const std::size_t off =
                    static_cast<std::size_t>(row_base + ri) * static_cast<unsigned>(inter_dim) + b * 32u + lane;
                const float g = __ldg(g_f32 + off);
                const float u = __ldg(u_f32 + off);
                const float y = (g / (1.0f + expf(-g))) * u;
                verifierQuantizeBlock32(y, sh.shared_act.codes[ri] + b * 32u, &sh.shared_act.scales[ri][b], lane);
            }
        }
        __syncthreads();

        const auto meta_planes = ::llaminar2::native_quantised_scale::metadataPlanes(w);
        withVerifierMetadataForm<CB, PrimaryOnly>(meta_planes, [&](auto form_tag) __attribute__((always_inline)) {
            constexpr auto kForm = form_tag.value;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            constexpr bool kDownLargeQuant = (CB == 19u || CB == 8u || CB == 7u || CB == 6u || CB == 4u);
            constexpr bool kDownTmma = AllowMma && (CB == 16u || CB == 17u || kDownLargeQuant);
            if constexpr (kDownTmma)
            {
                constexpr int kDownTmmaMinRows =
                    (CB == 19u || CB == 8u) ? 2 : ((CB == 16u || CB == 17u) ? 5 : 3);
                if (r_cnt >= kDownTmmaMinRows)
                {
                    using namespace ::llaminar2::cuda_native_quantised;
                    using namespace ::llaminar2::native_quantised_scale;
                    using Traits = CodebookTraits<CB>;
                    constexpr bool kDualScale = Traits::is_dual_scale;
                    constexpr bool kNeedsSum = Traits::is_asymmetric;
                    constexpr bool kIsIq1M = Traits::is_iq1_m;
                    constexpr int kPayloadBytes = Traits::payload_bytes;
                    (void)kPayloadBytes;
                    if constexpr (kDownLargeQuant)
                    {
                        // Lean 8-row-striped Transposed IMMA Down (1-pass for all r_cnt <= 8, 0B spills!).
                        const unsigned tf = verifierReadTidFresh();
                        const unsigned warp_t = tf >> 5;
                        const unsigned lane_t = tf & 31u;
                        const unsigned lane_row = lane_t >> 2;
                        const unsigned kword = lane_t & 3u;
#pragma unroll 1
                        for (int r_base = 0; r_base < r_cnt; r_base += 8)
                        {
                            const int rc = min(8, r_cnt - r_base);
                            const int r_idx = r_base + min(static_cast<int>(lane_row), rc - 1);
                            const int sc_r  = r_base + min(static_cast<int>(lane_t), rc - 1);
#pragma unroll 1
                            for (unsigned sub = 0u; sub < 2u; ++sub)
                            {
                                const unsigned col_base16 = col_base256 + warp_t * 32u + sub * 16u;
                                if (col_base16 >= n) break;
                                const bool v_lo = (col_base16 + lane_row) < n;
                                const bool v_hi = (col_base16 + lane_row + 8u) < n;
                                const bool v_lane16 = (lane_t < 16u) && ((col_base16 + lane_t) < n);
                                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                unsigned rem_b = bps_eff;
                                (void)rem_b;
                                if constexpr (PartitionedBps)
                                {
                                    sh.shared_act.acc_buf[0][tf] = 0.0f;
                                    sh.shared_act.acc_buf[1][tf] = 0.0f;
                                    sh.shared_act.acc_buf[2][tf] = 0.0f;
                                    sh.shared_act.acc_buf[3][tf] = 0.0f;
                                }
#pragma unroll 1
                                for (unsigned b = 0u; b < blocks; ++b)
                                {
                                    uint32_t wa[4];
                                    uint32_t in_pay_code = 0u;
                                    loadTmmaLargeQuantWeights16<CB, kForm>(
                                        w, b, col_base16, n, lane_t, lane_row, kword,
                                        v_lo, v_hi, v_lane16, nullptr, wa, in_pay_code);
                                    const auto *ap = reinterpret_cast<const uint32_t *>(sh.shared_act.codes[r_idx] + b * 32u);
                                    int32_t dot_lo[4] = {0, 0, 0, 0};
                                    int32_t dot_hi[4] = {0, 0, 0, 0};
                                    int32_t sl = 0;
                                    if constexpr (kDualScale)
                                    {
                                        const uint32_t wa_lo[4] = { wa[0], wa[1], 0u, 0u };
                                        const uint32_t xb_lo[2] = { ap[kword], 0u };
                                        mmaM16N8K32(dot_lo, wa_lo, xb_lo);
                                        const uint32_t wa_hi[4] = { 0u, 0u, wa[2], wa[3] };
                                        const uint32_t xb_hi[2] = { 0u, ap[kword + 4u] };
                                        mmaM16N8K32(dot_hi, wa_hi, xb_hi);
                                    }
                                    else
                                    {
                                        const uint32_t xb[2] = { ap[kword], ap[kword + 4u] };
                                        mmaM16N8K32(dot_lo, wa, xb);
                                        if constexpr (kNeedsSum)
                                        {
                                            sl = __dp4a(static_cast<int32_t>(xb[0]), 0x01010101,
                                                        __dp4a(static_cast<int32_t>(xb[1]), 0x01010101, 0));
                                            sl += __shfl_xor_sync(0xffffffffu, sl, 1);
                                            sl += __shfl_xor_sync(0xffffffffu, sl, 2);
                                        }
                                    }
                                    float my_s_lo, my_s_hi;
                                    loadTmmaLargeQuantMyScale16<CB, kForm>(
                                        w, b, col_base16, n, lane_t, v_lane16, in_pay_code, my_s_lo, my_s_hi);
                                    const float my_sc = (lane_t < 8u) ? sh.shared_act.scales[sc_r][b] : 0.0f;
                                    const float sc0 = __shfl_sync(0xffffffffu, my_sc, kword * 2u);
                                    const float sc1 = __shfl_sync(0xffffffffu, my_sc, kword * 2u + 1u);
                                    const int32_t s0_0 = kNeedsSum ? __shfl_sync(0xffffffffu, sl, kword * 8u) : 0;
                                    const int32_t s0_1 = kNeedsSum ? __shfl_sync(0xffffffffu, sl, kword * 8u + 4u) : 0;
                                    {
                                        DecodedVerifierBlockScale ws0{};
                                        ws0.s_lo = __shfl_sync(0xffffffffu, my_s_lo, lane_row);
                                        if constexpr (kDualScale || kNeedsSum) ws0.s_hi = __shfl_sync(0xffffffffu, my_s_hi, lane_row);
                                        if (v_lo)
                                        {
                                            acc[0] = __fadd_rn(acc[0], evalReducedTermsPreDecoded<CB>(dot_lo[0], dot_hi[0], sc0, ws0, s0_0, 0, 0, 0));
                                            acc[1] = __fadd_rn(acc[1], evalReducedTermsPreDecoded<CB>(dot_lo[1], dot_hi[1], sc1, ws0, s0_1, 0, 0, 0));
                                        }
                                    }
                                    {
                                        DecodedVerifierBlockScale ws1{};
                                        ws1.s_lo = __shfl_sync(0xffffffffu, my_s_lo, lane_row + 8u);
                                        if constexpr (kDualScale || kNeedsSum) ws1.s_hi = __shfl_sync(0xffffffffu, my_s_hi, lane_row + 8u);
                                        if (v_hi)
                                        {
                                            acc[2] = __fadd_rn(acc[2], evalReducedTermsPreDecoded<CB>(dot_lo[2], dot_hi[2], sc0, ws1, s0_0, 0, 0, 0));
                                            acc[3] = __fadd_rn(acc[3], evalReducedTermsPreDecoded<CB>(dot_lo[3], dot_hi[3], sc1, ws1, s0_1, 0, 0, 0));
                                        }
                                    }
                                    if constexpr (PartitionedBps)
                                    {
                                        if (--rem_b == 0u || b + 1u == blocks)
                                        {
                                            sh.shared_act.acc_buf[0][tf] = __fadd_rn(sh.shared_act.acc_buf[0][tf], acc[0]); acc[0] = 0.0f;
                                            sh.shared_act.acc_buf[1][tf] = __fadd_rn(sh.shared_act.acc_buf[1][tf], acc[1]); acc[1] = 0.0f;
                                            sh.shared_act.acc_buf[2][tf] = __fadd_rn(sh.shared_act.acc_buf[2][tf], acc[2]); acc[2] = 0.0f;
                                            sh.shared_act.acc_buf[3][tf] = __fadd_rn(sh.shared_act.acc_buf[3][tf], acc[3]); acc[3] = 0.0f;
                                            rem_b = bps_eff;
                                        }
                                    }
                                }
                                if constexpr (PartitionedBps)
                                {
                                    acc[0] = __fadd_rn(sh.shared_act.acc_buf[0][tf], 0.0f);
                                    acc[1] = __fadd_rn(sh.shared_act.acc_buf[1][tf], 0.0f);
                                    acc[2] = __fadd_rn(sh.shared_act.acc_buf[2][tf], 0.0f);
                                    acc[3] = __fadd_rn(sh.shared_act.acc_buf[3][tf], 0.0f);
                                }
                                if (v_lo)
                                {
                                    if (static_cast<int>(kword * 2u) < rc) storeVerifierOutputRow(dst_out, dst_stride_n, col_base16 + lane_row, r_base + static_cast<int>(kword * 2u), acc[0], scatter_route_partials, packed_rows, top_k);
                                    if (static_cast<int>(kword * 2u + 1u) < rc) storeVerifierOutputRow(dst_out, dst_stride_n, col_base16 + lane_row, r_base + static_cast<int>(kword * 2u + 1u), acc[1], scatter_route_partials, packed_rows, top_k);
                                }
                                if (v_hi)
                                {
                                    if (static_cast<int>(kword * 2u) < rc) storeVerifierOutputRow(dst_out, dst_stride_n, col_base16 + lane_row + 8u, r_base + static_cast<int>(kword * 2u), acc[2], scatter_route_partials, packed_rows, top_k);
                                    if (static_cast<int>(kword * 2u + 1u) < rc) storeVerifierOutputRow(dst_out, dst_stride_n, col_base16 + lane_row + 8u, r_base + static_cast<int>(kword * 2u + 1u), acc[3], scatter_route_partials, packed_rows, top_k);
                                }
                            }
                        }
                        __syncthreads();
                        return;
                    }
                    const unsigned lane_row = lane >> 2;
                    const unsigned kword = lane & 3u;
                    const unsigned g_lo = kword >> 1;
                    const unsigned g_hi = 2u + g_lo;
                    (void)g_lo; (void)g_hi;
                    const unsigned r_c0 = kword * 2u;
                    const unsigned r_c1 = r_c0 + 1u;

                    auto run_iq1_stripe = [&](int r_base) __attribute__((always_inline)) {
                    const int rc_stripe = PartitionedBps ? min(8, r_cnt - r_base) : r_cnt;
                    const int r_lo_idx = r_base + min(static_cast<int>(lane_row), rc_stripe - 1);
                    const int r_hi_idx = min(static_cast<int>(lane_row) + 8, r_cnt - 1);
                    const int sc_lo_r = r_base + min(static_cast<int>(lane), rc_stripe - 1);
                    const int sc_hi_r = min(static_cast<int>(lane) + 8, r_cnt - 1);
                    const bool has_hi = (!PartitionedBps) && (r_cnt > 8);

#pragma unroll 1
                    for (unsigned sub = 0u; sub < 2u; ++sub)
                    {
                        const unsigned col_base16 = col_base256 + warp * 32u + sub * 16u;
                        if (col_base16 >= n) break;
                        const unsigned col_lo = col_base16 + lane_row;
                        const unsigned col_hi = col_base16 + lane_row + 8u;
                        const bool v_lo = col_lo < n;
                        const bool v_hi = col_hi < n;
                        const bool v_lane16 = (lane < 16u) && ((col_base16 + lane) < n);
                        float acc_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        float acc_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        unsigned rem_iq1 = bps_eff;
                        (void)rem_iq1;
                        std::size_t cached_sb_idx = ~std::size_t{0};
                        uint32_t cached_sb_raw = 0u;
#pragma unroll 1
                        for (unsigned b = 0u; b < blocks; ++b)
                        {
                            uint32_t wa[4] = {0u, 0u, 0u, 0u};
                            DecodedVerifierBlockScale ws0{}, ws1{};
                            {
                                uint32_t q_w0 = 0u, q_w1 = 0u;
                                DecodedVerifierBlockScale my_ws{};
                                if (v_lane16)
                                {
                                    const std::size_t elem = static_cast<std::size_t>(b) * n + (col_base16 + lane);
                                    const auto *p16 = reinterpret_cast<const uint16_t *>(w.payload + elem * kPayloadBytes);
                                    const uint16_t a0 = ldGlobalCsU16(p16);
                                    const uint16_t a1 = ldGlobalCsU16(p16 + 1);
                                    const uint16_t qh = ldGlobalCsU16(p16 + 2);
                                    uint32_t in_pay_code = 0u;
                                    if constexpr (kForm == NativeQuantisedMetadataReadForm::Coded && CB == 16u)
                                        in_pay_code = static_cast<uint32_t>(qh >> 12) & 0xFu;
                                    q_w0 = uint32_t{a0} | (uint32_t{a1} << 16);
                                    q_w1 = static_cast<uint32_t>(qh);
                                    const auto addr = blockMajorAddress(meta_planes, b, col_base16 + lane, n);
                                    const StagedBlockMetadata meta = loadVerifierBlockMetadataCached<CB, kForm>(
                                        meta_planes, addr, in_pay_code, cached_sb_idx, cached_sb_raw);
                                    my_ws = decodeBlockScaleOnce<CB>(meta.primary, meta.secondary, meta.emin, kIsIq1M ? qh : uint16_t{0});
                                }
                                const uint32_t w0_0 = __shfl_sync(0xffffffffu, q_w0, lane_row);
                                const uint32_t w0_1 = __shfl_sync(0xffffffffu, q_w0, lane_row + 8u);
                                const uint32_t w1_0 = __shfl_sync(0xffffffffu, q_w1, lane_row);
                                const uint32_t w1_1 = __shfl_sync(0xffffffffu, q_w1, lane_row + 8u);
                                constexpr int kHighStride = kIsIq1M ? 4 : 3;
                                const unsigned sh8 = (kword & 1u) << 3;
                                auto dec_iq1 = [&](uint32_t low_idx, uint32_t qh_w, unsigned g) __attribute__((always_inline)) -> uint32_t {
                                    const uint32_t idx = ((low_idx >> (8u * g)) & 0xffu) | (((qh_w >> (kHighStride * g)) & 7u) << 8);
                                    const uint32_t tern = __ldg(compact_verifier_iq1_grid.words + idx);
                                    const uint32_t byte = (tern >> sh8) & 0xffu;
                                    const uint32_t pairs = (byte | (byte << 4)) & 0x0f0fu;
                                    const uint32_t selectors = (pairs | (pairs << 2)) & 0x3333u;
                                    return __byte_perm(0xff000100u, 0u, selectors);
                                };
                                wa[0] = v_lo ? dec_iq1(w0_0, w1_0, g_lo) : 0u;
                                wa[1] = v_hi ? dec_iq1(w0_1, w1_1, g_lo) : 0u;
                                wa[2] = v_lo ? dec_iq1(w0_0, w1_0, g_hi) : 0u;
                                wa[3] = v_hi ? dec_iq1(w0_1, w1_1, g_hi) : 0u;
                                ws0.s_lo = __shfl_sync(0xffffffffu, my_ws.s_lo, lane_row);
                                ws1.s_lo = __shfl_sync(0xffffffffu, my_ws.s_lo, lane_row + 8u);
                                ws0.s_hi = __shfl_sync(0xffffffffu, my_ws.s_hi, lane_row);
                                ws1.s_hi = __shfl_sync(0xffffffffu, my_ws.s_hi, lane_row + 8u);
                                if constexpr (kIsIq1M) { ws0.qh = static_cast<uint16_t>(w1_0); ws1.qh = static_cast<uint16_t>(w1_1); }
                            }

                            auto eval_smem8 = [&](int r_idx, int sc_r, float (&acc)[4]) __attribute__((always_inline)) {
                                const auto *ap = reinterpret_cast<const uint32_t *>(sh.shared_act.codes[r_idx] + b * 32u);
                                const uint32_t xb[2] = { ap[kword], ap[kword + 4u] };
                                int32_t dot_lo[4] = {0, 0, 0, 0};
                                int32_t dot_hi[4] = {0, 0, 0, 0};
                                if constexpr (kDualScale)
                                {
                                    const uint32_t xb_lo[2] = { xb[0], 0u };
                                    const uint32_t xb_hi[2] = { 0u, xb[1] };
                                    mmaM16N8K32(dot_lo, wa, xb_lo);
                                    mmaM16N8K32(dot_hi, wa, xb_hi);
                                }
                                else
                                {
                                    mmaM16N8K32(dot_lo, wa, xb);
                                }
                                const float my_sc = (lane < 8u) ? sh.shared_act.scales[sc_r][b] : 0.0f;
                                const float sc0 = __shfl_sync(0xffffffffu, my_sc, r_c0);
                                const float sc1 = __shfl_sync(0xffffffffu, my_sc, r_c1);
                                if constexpr (kIsIq1M)
                                {
                                    int32_t ql = __dp4a(static_cast<int32_t>(xb[0]), 0x01010101, 0);
                                    ql += __shfl_xor_sync(0xffffffffu, ql, 1);
                                    int32_t qh_s = __dp4a(static_cast<int32_t>(xb[1]), 0x01010101, 0);
                                    qh_s += __shfl_xor_sync(0xffffffffu, qh_s, 1);
                                    {
                                        const int32_t s0 = __shfl_sync(0xffffffffu, ql,   r_c0 * 4u);
                                        const int32_t s1 = __shfl_sync(0xffffffffu, ql,   r_c0 * 4u + 2u);
                                        const int32_t s2 = __shfl_sync(0xffffffffu, qh_s, r_c0 * 4u);
                                        const int32_t s3 = __shfl_sync(0xffffffffu, qh_s, r_c0 * 4u + 2u);
                                        if (v_lo) acc[0] = __fadd_rn(acc[0], evalReducedTermsPreDecoded<CB>(dot_lo[0], dot_hi[0], sc0, ws0, s0, s1, s2, s3));
                                        if (v_hi) acc[2] = __fadd_rn(acc[2], evalReducedTermsPreDecoded<CB>(dot_lo[2], dot_hi[2], sc0, ws1, s0, s1, s2, s3));
                                    }
                                    {
                                        const int32_t s0 = __shfl_sync(0xffffffffu, ql,   r_c1 * 4u);
                                        const int32_t s1 = __shfl_sync(0xffffffffu, ql,   r_c1 * 4u + 2u);
                                        const int32_t s2 = __shfl_sync(0xffffffffu, qh_s, r_c1 * 4u);
                                        const int32_t s3 = __shfl_sync(0xffffffffu, qh_s, r_c1 * 4u + 2u);
                                        if (v_lo) acc[1] = __fadd_rn(acc[1], evalReducedTermsPreDecoded<CB>(dot_lo[1], dot_hi[1], sc1, ws0, s0, s1, s2, s3));
                                        if (v_hi) acc[3] = __fadd_rn(acc[3], evalReducedTermsPreDecoded<CB>(dot_lo[3], dot_hi[3], sc1, ws1, s0, s1, s2, s3));
                                    }
                                }
                                else
                                {
                                    int32_t s0_0 = 0, s0_1 = 0;
                                    if constexpr (kNeedsSum)
                                    {
                                        int32_t sl = __dp4a(static_cast<int32_t>(xb[0]), 0x01010101,
                                                            __dp4a(static_cast<int32_t>(xb[1]), 0x01010101, 0));
                                        sl += __shfl_xor_sync(0xffffffffu, sl, 1);
                                        sl += __shfl_xor_sync(0xffffffffu, sl, 2);
                                        s0_0 = __shfl_sync(0xffffffffu, sl, r_c0 * 4u);
                                        s0_1 = __shfl_sync(0xffffffffu, sl, r_c1 * 4u);
                                    }
                                    if (v_lo)
                                    {
                                        acc[0] = __fadd_rn(acc[0], evalReducedTermsPreDecoded<CB>(dot_lo[0], dot_hi[0], sc0, ws0, s0_0, 0, 0, 0));
                                        acc[1] = __fadd_rn(acc[1], evalReducedTermsPreDecoded<CB>(dot_lo[1], dot_hi[1], sc1, ws0, s0_1, 0, 0, 0));
                                    }
                                    if (v_hi)
                                    {
                                        acc[2] = __fadd_rn(acc[2], evalReducedTermsPreDecoded<CB>(dot_lo[2], dot_hi[2], sc0, ws1, s0_0, 0, 0, 0));
                                        acc[3] = __fadd_rn(acc[3], evalReducedTermsPreDecoded<CB>(dot_lo[3], dot_hi[3], sc1, ws1, s0_1, 0, 0, 0));
                                    }
                                }
                            };
                            if constexpr (PartitionedBps)
                            {
                                // Reuse acc_hi[4] as partition accumulator (0 net extra regs!)
                                eval_smem8(r_lo_idx, sc_lo_r, acc_hi);
                                if (--rem_iq1 == 0u || b + 1u == blocks)
                                {
                                    acc_lo[0] = __fadd_rn(acc_lo[0], acc_hi[0]); acc_hi[0] = 0.0f;
                                    acc_lo[1] = __fadd_rn(acc_lo[1], acc_hi[1]); acc_hi[1] = 0.0f;
                                    acc_lo[2] = __fadd_rn(acc_lo[2], acc_hi[2]); acc_hi[2] = 0.0f;
                                    acc_lo[3] = __fadd_rn(acc_lo[3], acc_hi[3]); acc_hi[3] = 0.0f;
                                    rem_iq1 = bps_eff;
                                }
                            }
                            else
                            {
                                eval_smem8(r_lo_idx, sc_lo_r, acc_lo);
                                if (has_hi) eval_smem8(r_hi_idx, sc_hi_r, acc_hi);
                            }
                        }
                        if constexpr (PartitionedBps)
                        {
                            acc_lo[0] = __fadd_rn(acc_lo[0], 0.0f);
                            acc_lo[1] = __fadd_rn(acc_lo[1], 0.0f);
                            acc_lo[2] = __fadd_rn(acc_lo[2], 0.0f);
                            acc_lo[3] = __fadd_rn(acc_lo[3], 0.0f);
                        }

                        if (v_lo)
                        {
                            if (static_cast<int>(r_c0) < rc_stripe) storeVerifierOutputRow(dst_out, dst_stride_n, col_lo, r_base + static_cast<int>(r_c0), acc_lo[0], scatter_route_partials, packed_rows, top_k);
                            if (static_cast<int>(r_c1) < rc_stripe) storeVerifierOutputRow(dst_out, dst_stride_n, col_lo, r_base + static_cast<int>(r_c1), acc_lo[1], scatter_route_partials, packed_rows, top_k);
                        }
                        if (v_hi)
                        {
                            if (static_cast<int>(r_c0) < rc_stripe) storeVerifierOutputRow(dst_out, dst_stride_n, col_hi, r_base + static_cast<int>(r_c0), acc_lo[2], scatter_route_partials, packed_rows, top_k);
                            if (static_cast<int>(r_c1) < rc_stripe) storeVerifierOutputRow(dst_out, dst_stride_n, col_hi, r_base + static_cast<int>(r_c1), acc_lo[3], scatter_route_partials, packed_rows, top_k);
                        }
                        if (has_hi)
                        {
                            if (v_lo)
                            {
                                if (static_cast<int>(r_c0) + 8 < r_cnt) storeVerifierOutputRow(dst_out, dst_stride_n, col_lo, static_cast<int>(r_c0) + 8, acc_hi[0], scatter_route_partials, packed_rows, top_k);
                                if (static_cast<int>(r_c1) + 8 < r_cnt) storeVerifierOutputRow(dst_out, dst_stride_n, col_lo, static_cast<int>(r_c1) + 8, acc_hi[1], scatter_route_partials, packed_rows, top_k);
                            }
                            if (v_hi)
                            {
                                if (static_cast<int>(r_c0) + 8 < r_cnt) storeVerifierOutputRow(dst_out, dst_stride_n, col_hi, static_cast<int>(r_c0) + 8, acc_hi[2], scatter_route_partials, packed_rows, top_k);
                                if (static_cast<int>(r_c1) + 8 < r_cnt) storeVerifierOutputRow(dst_out, dst_stride_n, col_hi, static_cast<int>(r_c1) + 8, acc_hi[3], scatter_route_partials, packed_rows, top_k);
                            }
                        }
                    }
                    };
                    if constexpr (PartitionedBps)
                    {
#pragma unroll 1
                        for (int r_base = 0; r_base < r_cnt; r_base += 8)
                            run_iq1_stripe(r_base);
                    }
                    else
                    {
                        run_iq1_stripe(0);
                    }
                    __syncthreads();
                    return;
                }
                if constexpr (CB == 19u)
                {
                    // Coalesced 2-thr/col 512B/warp uint4 for Q8_0 r_cnt == 1 (zero extra prefetch regs!).
                    const unsigned half_lane = lane >> 1;
                    const unsigned half_part = lane & 1u;
                    const auto *w_u4 = reinterpret_cast<const uint4 *>(w.payload);
                    const auto *w_sc = static_cast<const uint16_t *>(w.scales);
                    const auto *a_i4 = reinterpret_cast<const int4 *>(sh.shared_act.codes[0]);
#pragma unroll 1
                    for (unsigned sub = 0u; sub < 2u; ++sub)
                    {
                        const unsigned col = col_base256 + sub * 128u + warp * 16u + half_lane;
                        if (col < n && blocks > 0u)
                        {
                            std::size_t elem = static_cast<std::size_t>(col);
                            float a0 = 0.0f;
                            float p0 = 0.0f;
                            unsigned rem_q8 = bps_eff;
                            (void)p0; (void)rem_q8;
#pragma unroll 1
                            for (unsigned b = 0u; b < blocks; ++b)
                            {
                                const uint4 w_cur = ldGlobalCsU4(w_u4 + elem * 2u + half_part);
                                const uint16_t sc_cur = (half_part == 0u) ? ldGlobalCsU16(w_sc + elem) : 0u;
                                const int4 av = a_i4[b * 2u + half_part];
                                int32_t d = __dp4a(static_cast<int32_t>(w_cur.w), av.w,
                                                   __dp4a(static_cast<int32_t>(w_cur.z), av.z,
                                                          __dp4a(static_cast<int32_t>(w_cur.y), av.y,
                                                                 __dp4a(static_cast<int32_t>(w_cur.x), av.x, 0))));
                                d += __shfl_xor_sync(0xffffffffu, d, 1);
                                if (half_part == 0u)
                                {
                                    const float ws = __half2float(__ushort_as_half(sc_cur));
                                    const float term = device_native_quantised_contract::singleScaleBlock(d, ws, sh.shared_act.scales[0][b]);
                                    if constexpr (PartitionedBps)
                                    {
                                        p0 = __fadd_rn(p0, term);
                                        if (--rem_q8 == 0u || b + 1u == blocks)
                                        {
                                            a0 = __fadd_rn(a0, p0);
                                            p0 = 0.0f;
                                            rem_q8 = bps_eff;
                                        }
                                    }
                                    else
                                    {
                                        a0 = __fadd_rn(a0, term);
                                    }
                                }
                                elem += n;
                            }
                            if (half_part == 0u)
                            {
                                if constexpr (PartitionedBps)
                                    a0 = __fadd_rn(a0, 0.0f);
                                storeVerifierOutputRow(dst_out, dst_stride_n, col, 0, a0, scatter_route_partials, packed_rows, top_k);
                            }
                        }
                    }
                    __syncthreads();
                    return;
                }
            }
            if constexpr (AllowMma && CB == 19u)
            {
                return;
            }
            else
#endif
            {
            const unsigned col = col_base256 + tid;
            if (col < n)
            {
                using Traits = ::llaminar2::cuda_native_quantised::CodebookTraits<CB>;
                constexpr bool kNeedsSums = Traits::is_asymmetric || Traits::is_dual_scale_asym || Traits::is_iq1_m;
                const auto eval_row = [&](int r_idx, const int32_t (&ww)[8], unsigned b, const DecodedVerifierBlockScale &ws)
                    __attribute__((always_inline)) -> float {
                    const int4 *a4 = reinterpret_cast<const int4 *>(sh.shared_act.codes[r_idx] + b * 32u);
                    const int4 al = a4[0];
                    const int4 ah = a4[1];
                    const int32_t dl = __dp4a(ww[3], al.w, __dp4a(ww[2], al.z, __dp4a(ww[1], al.y, __dp4a(ww[0], al.x, 0))));
                    const int32_t dh = __dp4a(ww[7], ah.w, __dp4a(ww[6], ah.z, __dp4a(ww[5], ah.y, __dp4a(ww[4], ah.x, 0))));
                    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                    if constexpr (kNeedsSums)
                    {
                        s0 = __dp4a(al.y, 0x01010101, __dp4a(al.x, 0x01010101, 0));
                        s1 = __dp4a(al.w, 0x01010101, __dp4a(al.z, 0x01010101, 0));
                        s2 = __dp4a(ah.y, 0x01010101, __dp4a(ah.x, 0x01010101, 0));
                        s3 = __dp4a(ah.w, 0x01010101, __dp4a(ah.z, 0x01010101, 0));
                    }
                    return evalReducedTermsPreDecoded<CB>(dl, dh, sh.shared_act.scales[r_idx][b], ws, s0, s1, s2, s3);
                };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                if constexpr (AllowMma && CB == 26u)
                {
                    // 47-reg 1-block-ahead software-pipelined Q2_0 DP4A for r_cnt = 1..4 (and fallback r0+=4 if !act_is_pre_q8!)
                    const auto expand_q2_0 = [](uint32_t byte) __attribute__((always_inline)) -> int32_t {
                        const uint32_t pairs = (byte | (byte << 4)) & 0x0f0fu;
                        const uint32_t sel = (pairs | (pairs << 2)) & 0x3333u;
                        return static_cast<int32_t>(__byte_perm(0x020100ffu, 0u, sel));
                    };
#pragma unroll 1
                    for (int r0 = 0; r0 < r_cnt; r0 += 4)
                    {
                        const int rc = min(4, r_cnt - r0);
                        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                        unsigned rem_b = bps_eff;
                        (void)p0; (void)p1; (void)p2; (void)p3; (void)rem_b;
                        uint2 v_cur = make_uint2(0u, 0u);
                        uint16_t sc_cur = 0u;
                        if (blocks > 0u)
                        {
                            v_cur = ldGlobalCsU2(reinterpret_cast<const uint2 *>(w.payload + static_cast<std::size_t>(col) * 8u));
                            sc_cur = ldGlobalCsU16(static_cast<const uint16_t *>(w.scales) + col);
                        }
#pragma unroll 1
                        for (unsigned b = 0u; b < blocks; ++b)
                        {
                            uint2 v_nxt = make_uint2(0u, 0u);
                            uint16_t sc_nxt = 0u;
                            if (b + 1u < blocks)
                            {
                                const std::size_t en = static_cast<std::size_t>(b + 1u) * n + col;
                                v_nxt = ldGlobalCsU2(reinterpret_cast<const uint2 *>(w.payload + en * 8u));
                                sc_nxt = ldGlobalCsU16(static_cast<const uint16_t *>(w.scales) + en);
                            }
                            int32_t ww[8];
#pragma unroll
                            for (int g = 0; g < 4; ++g)
                            {
                                ww[g]     = expand_q2_0((v_cur.x >> (8 * g)) & 0xffu);
                                ww[g + 4] = expand_q2_0((v_cur.y >> (8 * g)) & 0xffu);
                            }
                            DecodedVerifierBlockScale ws{};
                            ws.s_lo = __half2float(__ushort_as_half(sc_cur));
                            if constexpr (PartitionedBps)
                            {
                                p0 = __fadd_rn(p0, eval_row(r0 + 0, ww, b, ws));
                                if (rc > 1) p1 = __fadd_rn(p1, eval_row(r0 + 1, ww, b, ws));
                                if (rc > 2) p2 = __fadd_rn(p2, eval_row(r0 + 2, ww, b, ws));
                                if (rc > 3) p3 = __fadd_rn(p3, eval_row(r0 + 3, ww, b, ws));
                                if (--rem_b == 0u || b + 1u == blocks)
                                {
                                    a0 = __fadd_rn(a0, p0); p0 = 0.0f;
                                    if (rc > 1) { a1 = __fadd_rn(a1, p1); p1 = 0.0f; }
                                    if (rc > 2) { a2 = __fadd_rn(a2, p2); p2 = 0.0f; }
                                    if (rc > 3) { a3 = __fadd_rn(a3, p3); p3 = 0.0f; }
                                    rem_b = bps_eff;
                                }
                            }
                            else
                            {
                                a0 = __fadd_rn(a0, eval_row(r0 + 0, ww, b, ws));
                                if (rc > 1) a1 = __fadd_rn(a1, eval_row(r0 + 1, ww, b, ws));
                                if (rc > 2) a2 = __fadd_rn(a2, eval_row(r0 + 2, ww, b, ws));
                                if (rc > 3) a3 = __fadd_rn(a3, eval_row(r0 + 3, ww, b, ws));
                            }
                            v_cur = v_nxt;
                            sc_cur = sc_nxt;
                        }
                        if constexpr (PartitionedBps)
                        {
                            a0 = __fadd_rn(a0, 0.0f);
                            if (rc > 1) a1 = __fadd_rn(a1, 0.0f);
                            if (rc > 2) a2 = __fadd_rn(a2, 0.0f);
                            if (rc > 3) a3 = __fadd_rn(a3, 0.0f);
                        }
                        storeVerifierOutputRow(dst_out, dst_stride_n, col, r0 + 0, a0, scatter_route_partials, packed_rows, top_k);
                        if (rc > 1) storeVerifierOutputRow(dst_out, dst_stride_n, col, r0 + 1, a1, scatter_route_partials, packed_rows, top_k);
                        if (rc > 2) storeVerifierOutputRow(dst_out, dst_stride_n, col, r0 + 2, a2, scatter_route_partials, packed_rows, top_k);
                        if (rc > 3) storeVerifierOutputRow(dst_out, dst_stride_n, col, r0 + 3, a3, scatter_route_partials, packed_rows, top_k);
                    }
                }
                else if constexpr (AllowMma && (CB == 16u || CB == 17u))
                {
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                    unsigned rem_b = bps_eff;
                    (void)p0; (void)p1; (void)p2; (void)p3; (void)rem_b;
                    std::size_t cached_sb_idx = ~std::size_t{0};
                    uint32_t cached_sb_raw = 0u;
#pragma unroll 1
                    for (unsigned b = 0u; b < blocks; ++b)
                    {
                        int32_t ww[8];
                        DecodedVerifierBlockScale ws;
                        decodeSingleColBlockWordsAs<CB, kForm>(w, meta_planes, b, col, ww, ws, nullptr, &cached_sb_idx, &cached_sb_raw);
                        if constexpr (PartitionedBps)
                        {
                            p0 = __fadd_rn(p0, eval_row(0, ww, b, ws));
                            if (r_cnt > 1) p1 = __fadd_rn(p1, eval_row(1, ww, b, ws));
                            if (r_cnt > 2) p2 = __fadd_rn(p2, eval_row(2, ww, b, ws));
                            if (r_cnt > 3) p3 = __fadd_rn(p3, eval_row(3, ww, b, ws));
                            if (--rem_b == 0u || b + 1u == blocks)
                            {
                                a0 = __fadd_rn(a0, p0); p0 = 0.0f;
                                if (r_cnt > 1) { a1 = __fadd_rn(a1, p1); p1 = 0.0f; }
                                if (r_cnt > 2) { a2 = __fadd_rn(a2, p2); p2 = 0.0f; }
                                if (r_cnt > 3) { a3 = __fadd_rn(a3, p3); p3 = 0.0f; }
                                rem_b = bps_eff;
                            }
                        }
                        else
                        {
                            a0 = __fadd_rn(a0, eval_row(0, ww, b, ws));
                            if (r_cnt > 1) a1 = __fadd_rn(a1, eval_row(1, ww, b, ws));
                            if (r_cnt > 2) a2 = __fadd_rn(a2, eval_row(2, ww, b, ws));
                            if (r_cnt > 3) a3 = __fadd_rn(a3, eval_row(3, ww, b, ws));
                        }
                    }
                    if constexpr (PartitionedBps)
                    {
                        a0 = __fadd_rn(a0, 0.0f);
                        if (r_cnt > 1) a1 = __fadd_rn(a1, 0.0f);
                        if (r_cnt > 2) a2 = __fadd_rn(a2, 0.0f);
                        if (r_cnt > 3) a3 = __fadd_rn(a3, 0.0f);
                    }
                    storeVerifierOutputRow(dst_out, dst_stride_n, col, 0, a0, scatter_route_partials, packed_rows, top_k);
                    if (r_cnt > 1) storeVerifierOutputRow(dst_out, dst_stride_n, col, 1, a1, scatter_route_partials, packed_rows, top_k);
                    if (r_cnt > 2) storeVerifierOutputRow(dst_out, dst_stride_n, col, 2, a2, scatter_route_partials, packed_rows, top_k);
                    if (r_cnt > 3) storeVerifierOutputRow(dst_out, dst_stride_n, col, 3, a3, scatter_route_partials, packed_rows, top_k);
                }
                else if constexpr (AllowMma && CB == 8u)
                {
                    float a0 = 0.0f;
                    float p0 = 0.0f;
                    unsigned rem_b = bps_eff;
                    (void)p0; (void)rem_b;
#pragma unroll 1
                    for (unsigned b = 0u; b < blocks; ++b)
                    {
                        int32_t ww[8];
                        DecodedVerifierBlockScale ws;
                        decodeSingleColBlockWordsAs<8, kForm>(w, meta_planes, b, col, ww, ws);
                        if constexpr (PartitionedBps)
                        {
                            p0 = __fadd_rn(p0, eval_row(0, ww, b, ws));
                            if (--rem_b == 0u || b + 1u == blocks)
                            {
                                a0 = __fadd_rn(a0, p0); p0 = 0.0f;
                                rem_b = bps_eff;
                            }
                        }
                        else
                        {
                            a0 = __fadd_rn(a0, eval_row(0, ww, b, ws));
                        }
                    }
                    if constexpr (PartitionedBps) a0 = __fadd_rn(a0, 0.0f);
                    storeVerifierOutputRow(dst_out, dst_stride_n, col, 0, a0, scatter_route_partials, packed_rows, top_k);
                }
                else if constexpr (AllowMma && (CB == 7u || CB == 6u || CB == 4u))
                {
                    float a0 = 0.0f, a1 = 0.0f;
                    float p0 = 0.0f, p1 = 0.0f;
                    unsigned rem_b = bps_eff;
                    (void)p0; (void)p1; (void)rem_b;
#pragma unroll 1
                    for (unsigned b = 0u; b < blocks; ++b)
                    {
                        int32_t ww[8];
                        DecodedVerifierBlockScale ws;
                        decodeSingleColBlockWordsAs<CB, kForm>(w, meta_planes, b, col, ww, ws);
                        if constexpr (PartitionedBps)
                        {
                            p0 = __fadd_rn(p0, eval_row(0, ww, b, ws));
                            if (r_cnt > 1) p1 = __fadd_rn(p1, eval_row(1, ww, b, ws));
                            if (--rem_b == 0u || b + 1u == blocks)
                            {
                                a0 = __fadd_rn(a0, p0); p0 = 0.0f;
                                if (r_cnt > 1) { a1 = __fadd_rn(a1, p1); p1 = 0.0f; }
                                rem_b = bps_eff;
                            }
                        }
                        else
                        {
                            a0 = __fadd_rn(a0, eval_row(0, ww, b, ws));
                            if (r_cnt > 1) a1 = __fadd_rn(a1, eval_row(1, ww, b, ws));
                        }
                    }
                    if constexpr (PartitionedBps)
                    {
                        a0 = __fadd_rn(a0, 0.0f);
                        if (r_cnt > 1) a1 = __fadd_rn(a1, 0.0f);
                    }
                    storeVerifierOutputRow(dst_out, dst_stride_n, col, 0, a0, scatter_route_partials, packed_rows, top_k);
                    if (r_cnt > 1) storeVerifierOutputRow(dst_out, dst_stride_n, col, 1, a1, scatter_route_partials, packed_rows, top_k);
                }
                else
#endif
                if (r_cnt == 1)
                {
                    float a0 = 0.0f;
                    float p0 = 0.0f;
                    unsigned rem_b = bps_eff;
                    (void)p0; (void)rem_b;
                    std::size_t cached_sb_idx = ~std::size_t{0};
                    uint32_t cached_sb_raw = 0u;
#pragma unroll 1
                    for (unsigned b = 0u; b < blocks; ++b)
                    {
                        int32_t ww[8];
                        DecodedVerifierBlockScale ws;
                        decodeSingleColBlockWordsAs<CB, kForm>(w, meta_planes, b, col, ww, ws, nullptr, &cached_sb_idx, &cached_sb_raw);
                        if constexpr (PartitionedBps)
                        {
                            p0 = __fadd_rn(p0, eval_row(0, ww, b, ws));
                            if (--rem_b == 0u || b + 1u == blocks)
                            {
                                a0 = __fadd_rn(a0, p0); p0 = 0.0f;
                                rem_b = bps_eff;
                            }
                        }
                        else
                        {
                            a0 = __fadd_rn(a0, eval_row(0, ww, b, ws));
                        }
                    }
                    if constexpr (PartitionedBps) a0 = __fadd_rn(a0, 0.0f);
                    storeVerifierOutputRow(dst_out, dst_stride_n, col, 0, a0, scatter_route_partials, packed_rows, top_k);
                }
                else
                {
                    if constexpr (PartitionedBps)
                    {
                        // 1-row loop over sh.shared_act (0 extra regs vs a0..a3+p0..p3!).
#pragma unroll 1
                        for (int r0 = 0; r0 < r_cnt; ++r0)
                        {
                            float a0 = 0.0f;
                            float p0 = 0.0f;
                            unsigned rem_b = bps_eff;
                            std::size_t cached_sb_idx = ~std::size_t{0};
                            uint32_t cached_sb_raw = 0u;
#pragma unroll 1
                            for (unsigned b = 0u; b < blocks; ++b)
                            {
                                int32_t ww[8];
                                DecodedVerifierBlockScale ws;
                                decodeSingleColBlockWordsAs<CB, kForm>(w, meta_planes, b, col, ww, ws, nullptr, &cached_sb_idx, &cached_sb_raw);
                                p0 = __fadd_rn(p0, eval_row(r0, ww, b, ws));
                                if (--rem_b == 0u || b + 1u == blocks)
                                {
                                    a0 = __fadd_rn(a0, p0); p0 = 0.0f;
                                    rem_b = bps_eff;
                                }
                            }
                            a0 = __fadd_rn(a0, 0.0f);
                            storeVerifierOutputRow(dst_out, dst_stride_n, col, r0, a0, scatter_route_partials, packed_rows, top_k);
                        }
                    }
                    else
                    {
#pragma unroll 1
                    for (int r0 = 0; r0 < r_cnt; r0 += 4)
                    {
                        const int rc = min(4, r_cnt - r0);
                        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                        std::size_t cached_sb_idx = ~std::size_t{0};
                        uint32_t cached_sb_raw = 0u;
#pragma unroll 1
                        for (unsigned b = 0u; b < blocks; ++b)
                        {
                            int32_t ww[8];
                            DecodedVerifierBlockScale ws;
                            decodeSingleColBlockWordsAs<CB, kForm>(w, meta_planes, b, col, ww, ws, nullptr, &cached_sb_idx, &cached_sb_raw);
                            a0 = __fadd_rn(a0, eval_row(r0 + 0, ww, b, ws));
                            if (rc > 1) a1 = __fadd_rn(a1, eval_row(r0 + 1, ww, b, ws));
                            if (rc > 2) a2 = __fadd_rn(a2, eval_row(r0 + 2, ww, b, ws));
                            if (rc > 3) a3 = __fadd_rn(a3, eval_row(r0 + 3, ww, b, ws));
                        }
                        storeVerifierOutputRow(dst_out, dst_stride_n, col, r0 + 0, a0, scatter_route_partials, packed_rows, top_k);
                        if (rc > 1) storeVerifierOutputRow(dst_out, dst_stride_n, col, r0 + 1, a1, scatter_route_partials, packed_rows, top_k);
                        if (rc > 2) storeVerifierOutputRow(dst_out, dst_stride_n, col, r0 + 2, a2, scatter_route_partials, packed_rows, top_k);
                        if (rc > 3) storeVerifierOutputRow(dst_out, dst_stride_n, col, r0 + 3, a3, scatter_route_partials, packed_rows, top_k);
                    }
                    }
                }
            }
            __syncthreads();
            }
        });
    }

    /**
     * @brief Roofline 1-CTA all-256-thread-active Q8_0 `N=4` HC Injection (`1L MTP` sidecar, 0-ULP!).
     *
     * Uses all 8 warps (`4 cols x 8 lanes/col`, 100% active lanes, ZERO SMEM activation staging,
     * `ld.global.cs`) to drop `1L MTP` Q8_0 injection from `18 us -> ~3.5 us`, hiding it completely
     * behind concurrent `verifierHCDownQ8AllWarps`!
     */
    __device__ __forceinline__ void verifierHCQuantInjQ8Fast(
        const VerifierProjection &proj,
        int live_rows,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        VerifierProjectShared &sh)
    {
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;       // 0..7 K-partition slot
        const unsigned lane = tid & 31u;
        const unsigned col = lane >> 3;       // 0..3
        const unsigned q8 = lane & 7u;        // 0..7 (each lane handles 4 bytes = 1 int32 per K32 block!)
        const auto &w = proj.weights;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned K = blocks * 32u;
        const unsigned kb = static_cast<unsigned>(proj.k_partitions);
        const unsigned bps = static_cast<unsigned>(proj.blocks_per_partition);
        const auto *w_scales = static_cast<const uint16_t *>(w.scales);
        const auto *wt_w = reinterpret_cast<const uint32_t *>(w.payload);
        const auto *act_w = reinterpret_cast<const uint32_t *>(act_codes);

#pragma unroll 1
        for (int r0 = 0; r0 < live_rows; r0 += 4)
        {
            const int rc = min(4, live_rows - r0);
            float out_tot = 0.0f;
#pragma unroll 1
            for (unsigned p_base = 0u; p_base < kb; p_base += 8u)
            {
                const unsigned chunk = min(8u, kb - p_base);
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                if (warp < chunk)
                {
                    const unsigned b_begin = (p_base + warp) * bps;
                    const unsigned b_end = min(blocks, b_begin + bps);
                    const bool valid_col = (col < n);
#pragma unroll 1
                    for (unsigned b = b_begin; b < b_end; ++b)
                    {
                        const std::size_t elem = static_cast<std::size_t>(b) * n + col;
                        const int32_t wv = valid_col ? static_cast<int32_t>(ldGlobalCsU32(wt_w + elem * 8u + q8)) : 0;
                        const float ws = (q8 == 0u && valid_col) ? __half2float(__ushort_as_half(ldGlobalCsU16(w_scales + elem))) : 0.0f;
                        const auto step_r = [&](int ri, float &acc) __attribute__((always_inline)) {
                            const int r = r0 + ri;
                            const int32_t av = static_cast<int32_t>(__ldg(act_w + static_cast<std::size_t>(r) * (K >> 2) + b * 8u + q8));
                            int32_t d = __dp4a(wv, av, 0);
                            d += __shfl_xor_sync(0xffffffffu, d, 1);
                            d += __shfl_xor_sync(0xffffffffu, d, 2);
                            d += __shfl_xor_sync(0xffffffffu, d, 4);
                            if (q8 == 0u && valid_col)
                                acc = __fadd_rn(acc, device_native_quantised_contract::singleScaleBlock(
                                    d, ws, __ldg(act_scales + static_cast<std::size_t>(r) * blocks + b)));
                        };
                        step_r(0, a0);
                        if (rc > 1) step_r(1, a1);
                        if (rc > 2) step_r(2, a2);
                        if (rc > 3) step_r(3, a3);
                    }
                    if (q8 == 0u && valid_col)
                    {
                        sh.dp16.partials[warp][0][col] = a0;
                        if (rc > 1) sh.dp16.partials[warp][1][col] = a1;
                        if (rc > 2) sh.dp16.partials[warp][2][col] = a2;
                        if (rc > 3) sh.dp16.partials[warp][3][col] = a3;
                    }
                }
                __syncthreads();
                const unsigned out_ri = tid >> 2;
                const unsigned out_c = tid & 3u;
                if (static_cast<int>(out_ri) < rc && out_c < n)
                {
#pragma unroll
                    for (unsigned po = 0u; po < 8u; ++po)
                        if (po < chunk) out_tot = __fadd_rn(out_tot, sh.dp16.partials[po][out_ri][out_c]);
                }
                __syncthreads();
            }
            const unsigned out_ri = tid >> 2;
            const unsigned out_c = tid & 3u;
            if (static_cast<int>(out_ri) < rc && out_c < n)
                proj.output[static_cast<std::size_t>(r0 + static_cast<int>(out_ri)) * n + out_c] = out_tot;
        }
    }

    __device__ __forceinline__ void verifierLdmatrixX4(uint32_t (&d)[4], uint32_t smem_addr)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(smem_addr));
#else
        (void)smem_addr;
        d[0] = d[1] = d[2] = d[3] = 0u;
#endif
    }

    __device__ __forceinline__ void verifierLdmatrixX2(uint32_t (&d)[2], uint32_t smem_addr)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(d[0]), "=r"(d[1]) : "r"(smem_addr));
#else
        (void)smem_addr;
        d[0] = d[1] = 0u;
#endif
    }

    /**
     * @brief Roofline Zero-SHFL Coalesced-Decode + `ldmatrix` + `mma.sync.m16n8k32.s8` 32-col dense projection (`0-ULP!`).
     *
     * Unifies ALL 4 dense codebooks (`Q8_0=19, Q6_K=8, Q5_K=7, Q4_K=5`) onto `sm_86` Tensor Cores:
     * - All 32 lanes decode 32 consecutive columns (100% coalesced, SB-cached, ZERO `__shfl_sync`s!) into
     *   XOR-swizzled bank-conflict-free SMEM `sh.ldm32.s` (`15,104 B`, overlaid with `part[8][16][32]` = `16,384 B`).
     * - `ldmatrix.x2` loads activations ONCE and reuses across BOTH 16-col `ldmatrix.x4` weight halves.
     * - Executes 512 dot products in 4 Tensor Core MMAs (`~78` regs, `0B` spills, `2` CTAs/SM!).
     */
    template <uint8_t CB, bool SplitQGate = false, bool LeanQ8 = false>
    __device__ __forceinline__ void verifierDenseTile32LdmTmma(
        const VerifierProjection &proj,
        unsigned col_base32,
        int live_rows,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        VerifierProjectShared &sh,
        float *__restrict__ dst_q = nullptr,
        float *__restrict__ dst_gate = nullptr,
        int q_dim = 0)
    {
        static_assert(CB == 19u || CB == 8u || CB == 7u || CB == 5u);
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::native_quantised_scale;
        using Traits = CodebookTraits<CB>;
        constexpr bool kNeedsSums = Traits::is_asymmetric;
        constexpr bool kDualScale = Traits::is_dual_scale;

        const auto &w = proj.weights;
        const unsigned n = static_cast<unsigned>(w.n);
        if (col_base32 >= n)
            return;
        const unsigned kb = static_cast<unsigned>(proj.k_partitions);
        const unsigned bps = static_cast<unsigned>(proj.blocks_per_partition);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned K = blocks * 32u;
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const unsigned col = col_base32 + lane;
        const bool valid_col = (col < n);
        const auto meta_planes = metadataPlanes(w);

        const unsigned ldm_row = lane & 15u;
        const unsigned ldm_half = lane >> 4;
        const unsigned ldm_b_row = lane & 7u;
        const unsigned ldm_b_half = (lane >> 3) & 1u;
        const unsigned lane_row = lane >> 2;
        const unsigned kword = lane & 3u;
        const unsigned r_c0 = kword * 2u;
        const unsigned r_c1 = r_c0 + 1u;
        const bool has_hi = (live_rows > 8);
        const bool has_col_hi = (col_base32 + 16u < n);

        const uint32_t wA_addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sh.ldm32.s.w_u4[warp][ldm_row][ldm_half ^ (ldm_row & 1u)]));
        const uint32_t aL_addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sh.ldm32.s.a_u4[warp][ldm_b_row][ldm_b_half ^ (ldm_b_row & 1u)]));
        static_assert(sizeof(sh.ldm32.s.w_u4[0][0]) == 32u && sizeof(sh.ldm32.s.a_u4[0][0]) == 32u);

        float o0 = 0.0f, o1 = 0.0f;
        withVerifierMetadataForm<CB, false>(meta_planes, [&](auto form_tag) __attribute__((always_inline)) {
            constexpr auto kForm = form_tag.value;
#pragma unroll 1
            for (unsigned p_base = 0u; p_base < kb; p_base += 8u)
            {
                const unsigned chunk = min(8u, kb - p_base);
                const bool active_w = (warp < chunk);
                const unsigned b_begin = (p_base + warp) * bps;
                float alA[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float ahA[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float alB[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float ahB[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (active_w)
                {
                    if constexpr (LeanQ8 && CB == 19u && kForm == ::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadForm::PerBlock)
                    {
                        // Lean coalesced 512B ld.global.cg.v4.u32 + L2-prefetched Q8_0 path (HCFFN P2a ShGU32 ONLY;
                        // QSA_E0/GDN use LeanQ8=false). Coalesces 32B-strided sectors & hits 0B spill on E0..E11,E13!
                        const auto *w_sc16 = static_cast<const uint16_t *>(w.scales);
                        const unsigned b_end = min(blocks, b_begin + bps);
                        const bool full_tile = (col_base32 + 32u <= n);
                        if (full_tile)
                        {
                            const unsigned pf_bk = b_begin + 1u + (lane >> 3);
                            if (pf_bk < b_end)
                            {
                                const auto *pf_p = w.payload + (static_cast<std::size_t>(pf_bk) * n + col_base32) * 32u + (lane & 7u) * 128u;
                                asm volatile("prefetch.global.L2 [%0];\n" :: "l"(pf_p));
                            }
                        }
#pragma unroll 1
                        for (unsigned b = b_begin; b < b_end; ++b)
                        {
                            uint4 cwl = make_uint4(0u, 0u, 0u, 0u), cwh = make_uint4(0u, 0u, 0u, 0u);
                            uint16_t cws = 0u;
                            if (full_tile)
                            {
                                const std::size_t base_e = static_cast<std::size_t>(b) * n + col_base32;
                                const auto *wp = reinterpret_cast<const uint4 *>(w.payload + base_e * 32u);
                                asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                                             : "=r"(cwl.x), "=r"(cwl.y), "=r"(cwl.z), "=r"(cwl.w) : "l"(wp + lane));
                                asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                                             : "=r"(cwh.x), "=r"(cwh.y), "=r"(cwh.z), "=r"(cwh.w) : "l"(wp + lane + 32u));
                                asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(cws) : "l"(w_sc16 + base_e + lane));
                            }
                            else if (valid_col)
                            {
                                const std::size_t elem = static_cast<std::size_t>(b) * n + col;
                                const auto *wp = reinterpret_cast<const uint4 *>(w.payload + elem * 32u);
                                asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                                             : "=r"(cwl.x), "=r"(cwl.y), "=r"(cwl.z), "=r"(cwl.w) : "l"(wp));
                                asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                                             : "=r"(cwh.x), "=r"(cwh.y), "=r"(cwh.z), "=r"(cwh.w) : "l"(wp + 1));
                                asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(cws) : "l"(w_sc16 + elem));
                            }
                            if (static_cast<int>(lane) < live_rows)
                            {
                                const uint4 *a4 = reinterpret_cast<const uint4 *>(
                                    act_codes + static_cast<std::size_t>(lane) * K + b * 32u);
                                sh.ldm32.s.a_u4[warp][lane][0u ^ (lane & 1u)] = __ldg(a4);
                                sh.ldm32.s.a_u4[warp][lane][1u ^ (lane & 1u)] = __ldg(a4 + 1);
                                sh.ldm32.s.a_sc[warp][lane] = __ldg(act_scales + static_cast<std::size_t>(lane) * blocks + b);
                            }
                            else if (lane < 16u)
                            {
                                sh.ldm32.s.a_sc[warp][lane] = 0.0f;
                            }
                            if (full_tile)
                            {
                                const unsigned c_lo = lane >> 1;
                                const unsigned sw_lo = (lane & 1u) ^ (c_lo & 1u);
                                sh.ldm32.s.w_u4[warp][c_lo][sw_lo] = cwl;
                                sh.ldm32.s.w_u4[warp][16u + c_lo][sw_lo] = cwh;
                            }
                            else
                            {
                                sh.ldm32.s.w_u4[warp][lane][0u ^ (lane & 1u)] = cwl;
                                sh.ldm32.s.w_u4[warp][lane][1u ^ (lane & 1u)] = cwh;
                            }
                            sh.ldm32.s.w_slo[warp][lane] = valid_col ? __half2float(__ushort_as_half(cws)) : 0.0f;
                            __syncwarp(0xffffffffu);
                            auto run_half_q8 = [&](uint32_t w_addr, unsigned c_off, float (&al)[4], float (&ah)[4]) __attribute__((always_inline)) {
                                uint32_t wa[4];
                                verifierLdmatrixX4(wa, w_addr);
                                const float ws0 = sh.ldm32.s.w_slo[warp][c_off + lane_row];
                                const float ws1 = sh.ldm32.s.w_slo[warp][c_off + lane_row + 8u];
                                auto dmq = [&](uint32_t ab_addr, unsigned r_off, float (&acc)[4]) __attribute__((always_inline)) {
                                    uint32_t xb[2];
                                    verifierLdmatrixX2(xb, ab_addr);
                                    int32_t dl[4] = {0, 0, 0, 0};
                                    mmaM16N8K32(dl, wa, xb);
                                    const float sc0 = sh.ldm32.s.a_sc[warp][r_off + r_c0];
                                    const float sc1 = sh.ldm32.s.a_sc[warp][r_off + r_c1];
                                    acc[0] = __fadd_rn(acc[0], device_native_quantised_contract::singleScaleBlock(dl[0], ws0, sc0));
                                    acc[1] = __fadd_rn(acc[1], device_native_quantised_contract::singleScaleBlock(dl[1], ws0, sc1));
                                    acc[2] = __fadd_rn(acc[2], device_native_quantised_contract::singleScaleBlock(dl[2], ws1, sc0));
                                    acc[3] = __fadd_rn(acc[3], device_native_quantised_contract::singleScaleBlock(dl[3], ws1, sc1));
                                };
                                dmq(aL_addr, 0u, al);
                                if (has_hi) dmq(aL_addr + 256u, 8u, ah);
                            };
                            run_half_q8(wA_addr, 0u, alA, ahA);
                            if (has_col_hi) run_half_q8(wA_addr + 512u, 16u, alB, ahB);
                            __syncwarp(0xffffffffu);
                        }
                    }
                    else
                    {
                    std::size_t sb_idx = ~std::size_t{0};
                    uint32_t sb_raw = 0u;
#pragma unroll 1
                    for (unsigned bi = 0u; bi < bps; ++bi)
                    {
                        const unsigned b = b_begin + bi;
                        if (b >= blocks)
                            break;
                        if (static_cast<int>(lane) < live_rows)
                        {
                            const uint4 *a4 = reinterpret_cast<const uint4 *>(
                                act_codes + static_cast<std::size_t>(lane) * K + b * 32u);
                            const uint4 al = __ldg(a4);
                            const uint4 ah = __ldg(a4 + 1);
                            sh.ldm32.s.a_u4[warp][lane][0u ^ (lane & 1u)] = al;
                            sh.ldm32.s.a_u4[warp][lane][1u ^ (lane & 1u)] = ah;
                            sh.ldm32.s.a_sc[warp][lane] = __ldg(act_scales + static_cast<std::size_t>(lane) * blocks + b);
                            if constexpr (kNeedsSums)
                            {
                                int32_t sm = __dp4a(static_cast<int32_t>(al.x), 0x01010101, 0);
                                sm = __dp4a(static_cast<int32_t>(al.y), 0x01010101, sm);
                                sm = __dp4a(static_cast<int32_t>(al.z), 0x01010101, sm);
                                sm = __dp4a(static_cast<int32_t>(al.w), 0x01010101, sm);
                                sm = __dp4a(static_cast<int32_t>(ah.x), 0x01010101, sm);
                                sm = __dp4a(static_cast<int32_t>(ah.y), 0x01010101, sm);
                                sm = __dp4a(static_cast<int32_t>(ah.z), 0x01010101, sm);
                                sm = __dp4a(static_cast<int32_t>(ah.w), 0x01010101, sm);
                                sh.ldm32.s.a_sm[warp][lane] = static_cast<int16_t>(sm);
                            }
                        }
                        else if (lane < 16u)
                        {
                            sh.ldm32.s.a_sc[warp][lane] = 0.0f;
                            if constexpr (kNeedsSums) sh.ldm32.s.a_sm[warp][lane] = 0;
                        }
                        if (valid_col)
                        {
                            int32_t ww[8];
                            DecodedVerifierBlockScale ws;
                            decodeSingleColBlockWordsAs<CB, kForm>(
                                w, meta_planes, b, col, ww, ws, nullptr, &sb_idx, &sb_raw);
                            sh.ldm32.s.w_u4[warp][lane][0u ^ (lane & 1u)] = make_uint4(ww[0], ww[1], ww[2], ww[3]);
                            sh.ldm32.s.w_u4[warp][lane][1u ^ (lane & 1u)] = make_uint4(ww[4], ww[5], ww[6], ww[7]);
                            sh.ldm32.s.w_slo[warp][lane] = ws.s_lo;
                            if constexpr (kNeedsSums || kDualScale) sh.ldm32.s.w_shi[warp][lane] = ws.s_hi;
                        }
                        else
                        {
                            sh.ldm32.s.w_slo[warp][lane] = 0.0f;
                            if constexpr (kNeedsSums || kDualScale) sh.ldm32.s.w_shi[warp][lane] = 0.0f;
                        }
                        __syncwarp(0xffffffffu);

                        uint32_t xbL[2], xbH[2];
                        verifierLdmatrixX2(xbL, aL_addr);
                        if (has_hi) verifierLdmatrixX2(xbH, aL_addr + 256u);

                        auto run_half = [&](uint32_t w_addr, unsigned c_off, float (&al)[4], float (&ah)[4]) __attribute__((always_inline)) {
                            uint32_t wa[4];
                            verifierLdmatrixX4(wa, w_addr);
                            DecodedVerifierBlockScale ws0{}, ws1{};
                            ws0.s_lo = sh.ldm32.s.w_slo[warp][c_off + lane_row];
                            ws1.s_lo = sh.ldm32.s.w_slo[warp][c_off + lane_row + 8u];
                            if constexpr (kNeedsSums || kDualScale)
                            {
                                ws0.s_hi = sh.ldm32.s.w_shi[warp][c_off + lane_row];
                                ws1.s_hi = sh.ldm32.s.w_shi[warp][c_off + lane_row + 8u];
                            }
                            auto dm = [&](const uint32_t (&xb)[2], unsigned r_off, float (&acc)[4]) __attribute__((always_inline)) {
                                int32_t dl[4] = {0, 0, 0, 0}, dh[4] = {0, 0, 0, 0};
                                if constexpr (kDualScale)
                                {
                                    const uint32_t x0[2] = {xb[0], 0u};
                                    const uint32_t x1[2] = {0u, xb[1]};
                                    mmaM16N8K32(dl, wa, x0);
                                    mmaM16N8K32(dh, wa, x1);
                                }
                                else
                                {
                                    mmaM16N8K32(dl, wa, xb);
                                }
                                const float sc0 = sh.ldm32.s.a_sc[warp][r_off + r_c0];
                                const float sc1 = sh.ldm32.s.a_sc[warp][r_off + r_c1];
                                const int32_t s0 = kNeedsSums ? static_cast<int32_t>(sh.ldm32.s.a_sm[warp][r_off + r_c0]) : 0;
                                const int32_t s1 = kNeedsSums ? static_cast<int32_t>(sh.ldm32.s.a_sm[warp][r_off + r_c1]) : 0;
                                acc[0] = __fadd_rn(acc[0], evalReducedTermsPreDecoded<CB>(dl[0], dh[0], sc0, ws0, s0, 0, 0, 0));
                                acc[1] = __fadd_rn(acc[1], evalReducedTermsPreDecoded<CB>(dl[1], dh[1], sc1, ws0, s1, 0, 0, 0));
                                acc[2] = __fadd_rn(acc[2], evalReducedTermsPreDecoded<CB>(dl[2], dh[2], sc0, ws1, s0, 0, 0, 0));
                                acc[3] = __fadd_rn(acc[3], evalReducedTermsPreDecoded<CB>(dl[3], dh[3], sc1, ws1, s1, 0, 0, 0));
                            };
                            dm(xbL, 0u, al);
                            if (has_hi) dm(xbH, 8u, ah);
                        };
                        run_half(wA_addr, 0u, alA, ahA);
                        if (has_col_hi) run_half(wA_addr + 512u, 16u, alB, ahB);
                        __syncwarp(0xffffffffu);
                    }
                    }
                }
                __syncthreads();
                if (active_w)
                {
                    auto st_p = [&](unsigned c_off, const float (&al)[4], const float (&ah)[4]) __attribute__((always_inline)) {
                        sh.ldm32.part[warp][r_c0][c_off + lane_row]      = al[0];
                        sh.ldm32.part[warp][r_c1][c_off + lane_row]      = al[1];
                        sh.ldm32.part[warp][r_c0][c_off + lane_row + 8u] = al[2];
                        sh.ldm32.part[warp][r_c1][c_off + lane_row + 8u] = al[3];
                        if (has_hi)
                        {
                            sh.ldm32.part[warp][r_c0 + 8u][c_off + lane_row]      = ah[0];
                            sh.ldm32.part[warp][r_c1 + 8u][c_off + lane_row]      = ah[1];
                            sh.ldm32.part[warp][r_c0 + 8u][c_off + lane_row + 8u] = ah[2];
                            sh.ldm32.part[warp][r_c1 + 8u][c_off + lane_row + 8u] = ah[3];
                        }
                    };
                    st_p(0u, alA, ahA);
                    if (has_col_hi) st_p(16u, alB, ahB);
                }
                __syncthreads();
                const unsigned out_c = tid & 31u;
                const unsigned out_r0 = tid >> 5;
                if (col_base32 + out_c < n)
                {
                    if (static_cast<int>(out_r0) < live_rows)
                    {
#pragma unroll
                        for (unsigned po = 0u; po < 8u; ++po)
                            if (po < chunk) o0 = __fadd_rn(o0, sh.ldm32.part[po][out_r0][out_c]);
                    }
                    if (static_cast<int>(out_r0 + 8u) < live_rows)
                    {
#pragma unroll
                        for (unsigned po = 0u; po < 8u; ++po)
                            if (po < chunk) o1 = __fadd_rn(o1, sh.ldm32.part[po][out_r0 + 8u][out_c]);
                    }
                }
                __syncthreads();
            }
        });

        const unsigned out_c = tid & 31u;
        const unsigned out_r0 = tid >> 5;
        const unsigned gcol = col_base32 + out_c;
        if (gcol < n)
        {
            if constexpr (SplitQGate)
            {
                if (dst_q != nullptr)
                {
                    if (static_cast<int>(out_r0) < live_rows)
                        storeDenseOrSplitQGateRow<true>(
                            proj.output, n, gcol, static_cast<int>(out_r0), o0, dst_q, dst_gate, q_dim);
                    if (static_cast<int>(out_r0 + 8u) < live_rows)
                        storeDenseOrSplitQGateRow<true>(
                            proj.output, n, gcol, static_cast<int>(out_r0 + 8u), o1, dst_q, dst_gate, q_dim);
                }
                else
                {
                    if (static_cast<int>(out_r0) < live_rows)
                        proj.output[static_cast<std::size_t>(out_r0) * n + gcol] = o0;
                    if (static_cast<int>(out_r0 + 8u) < live_rows)
                        proj.output[static_cast<std::size_t>(out_r0 + 8u) * n + gcol] = o1;
                }
            }
            else
            {
                if (static_cast<int>(out_r0) < live_rows)
                    proj.output[static_cast<std::size_t>(out_r0) * n + gcol] = o0;
                if (static_cast<int>(out_r0 + 8u) < live_rows)
                    proj.output[static_cast<std::size_t>(out_r0 + 8u) * n + gcol] = o1;
            }
        }
    }

    /**
     * @brief Roofline 1-pass `kb <= 16` Zero-SHFL `ldmatrix` + `mma.sync.m16n8k32.s8` 16-col dense projection (`0-ULP!`).
     *
     * Maps 160 16-col tiles (`N = 2560`, `ssm_out` / `Wo`) onto 1.000 exact wave on sm_86 with 1 single pass
     * for `kb <= 16` (`lanes 0..15` decode partition `2*warp`, `lanes 16..31` decode partition `2*warp+1`,
     * `56–72` regs, `0B` spills, `19,968 B` SMEM -> 2 CTAs/SM!).
     */
    template <uint8_t CB, bool SplitQGate = false>
    __device__ __forceinline__ void verifierDenseTile16Kb16LdmTmma(
        const VerifierProjection &proj,
        unsigned col_base16,
        int live_rows,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        VerifierProjectShared &sh,
        float *__restrict__ dst_q = nullptr,
        float *__restrict__ dst_gate = nullptr,
        int q_dim = 0)
    {
        static_assert(CB == 19u || CB == 8u || CB == 7u || CB == 5u);
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::native_quantised_scale;
        using Traits = CodebookTraits<CB>;
        constexpr bool kNeedsSums = Traits::is_asymmetric;
        constexpr bool kDualScale = Traits::is_dual_scale;

        const auto &w = proj.weights;
        const unsigned n = static_cast<unsigned>(w.n);
        if (col_base16 >= n)
            return;
        const unsigned kb = static_cast<unsigned>(proj.k_partitions);
        const unsigned bps = static_cast<unsigned>(proj.blocks_per_partition);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned K = blocks * 32u;
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const unsigned hl = lane & 15u;
        const unsigned hi_hw = lane >> 4;
        const unsigned hw = (warp << 1) | hi_hw;
        const unsigned col = col_base16 + hl;
        const bool valid_col = (col < n);
        const auto meta_planes = metadataPlanes(w);

        const unsigned ldm_row = lane & 15u;
        const unsigned ldm_half = lane >> 4;
        const unsigned ldm_b_row = lane & 7u;
        const unsigned ldm_b_half = (lane >> 3) & 1u;
        const unsigned lane_row = lane >> 2;
        const unsigned kword = lane & 3u;
        const unsigned r_c0 = kword * 2u;
        const unsigned r_c1 = r_c0 + 1u;
        const bool has_hi = (live_rows > 8);
        const unsigned p0_slot = warp * 2u;
        const unsigned p1_slot = warp * 2u + 1u;

        const uint32_t w0_addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sh.ldm16.s.w_u4[warp][ldm_row][ldm_half ^ (ldm_row & 1u)]));
        const uint32_t w1_addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sh.ldm16.s.w_u4[warp][16u + ldm_row][ldm_half ^ (ldm_row & 1u)]));
        const uint32_t a0L_addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sh.ldm16.s.a_u4[p0_slot][ldm_b_row][ldm_b_half ^ (ldm_b_row & 1u)]));
        const uint32_t a0H_addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sh.ldm16.s.a_u4[p0_slot][8u + ldm_b_row][ldm_b_half ^ (ldm_b_row & 1u)]));
        const uint32_t a1L_addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sh.ldm16.s.a_u4[p1_slot][ldm_b_row][ldm_b_half ^ (ldm_b_row & 1u)]));
        const uint32_t a1H_addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sh.ldm16.s.a_u4[p1_slot][8u + ldm_b_row][ldm_b_half ^ (ldm_b_row & 1u)]));

        float out_acc = 0.0f;
        withVerifierMetadataForm<CB, false>(meta_planes, [&](auto form_tag) __attribute__((always_inline)) {
            constexpr auto kForm = form_tag.value;
#pragma unroll 1
            for (unsigned p_base = 0u; p_base < kb; p_base += 16u)
            {
                const unsigned chunk = min(16u, kb - p_base);
                const bool active_p0 = (p0_slot < chunk);
                const bool active_p1 = (p1_slot < chunk);
                float al0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float ah0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float al1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float ah1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (active_p0)
                {
                    std::size_t sb_idx = ~std::size_t{0};
                    uint32_t sb_raw = 0u;
#pragma unroll 1
                    for (unsigned bi = 0u; bi < bps; ++bi)
                    {
                        const unsigned b0 = (p_base + p0_slot) * bps + bi;
                        const unsigned b1 = (p_base + p1_slot) * bps + bi;
                        const bool v0 = (b0 < blocks);
                        const bool v1 = active_p1 && (b1 < blocks);
                        if (!v0 && !v1)
                            break;
                        const unsigned b_me = hi_hw ? b1 : b0;
                        const bool v_me = hi_hw ? v1 : v0;
                        if (v_me)
                        {
                            if (static_cast<int>(hl) < live_rows)
                            {
                                const uint4 *a4 = reinterpret_cast<const uint4 *>(
                                    act_codes + static_cast<std::size_t>(hl) * K + b_me * 32u);
                                const uint4 al = __ldg(a4);
                                const uint4 ah = __ldg(a4 + 1);
                                sh.ldm16.s.a_u4[hw][hl][0u ^ (hl & 1u)] = al;
                                sh.ldm16.s.a_u4[hw][hl][1u ^ (hl & 1u)] = ah;
                                sh.ldm16.s.a_sc[hw][hl] = __ldg(act_scales + static_cast<std::size_t>(hl) * blocks + b_me);
                                if constexpr (kNeedsSums)
                                {
                                    int32_t sm = __dp4a(static_cast<int32_t>(al.x), 0x01010101, 0);
                                    sm = __dp4a(static_cast<int32_t>(al.y), 0x01010101, sm);
                                    sm = __dp4a(static_cast<int32_t>(al.z), 0x01010101, sm);
                                    sm = __dp4a(static_cast<int32_t>(al.w), 0x01010101, sm);
                                    sm = __dp4a(static_cast<int32_t>(ah.x), 0x01010101, sm);
                                    sm = __dp4a(static_cast<int32_t>(ah.y), 0x01010101, sm);
                                    sm = __dp4a(static_cast<int32_t>(ah.z), 0x01010101, sm);
                                    sm = __dp4a(static_cast<int32_t>(ah.w), 0x01010101, sm);
                                    sh.ldm16.s.a_sm[hw][hl] = static_cast<int16_t>(sm);
                                }
                            }
                            else
                            {
                                sh.ldm16.s.a_sc[hw][hl] = 0.0f;
                                if constexpr (kNeedsSums) sh.ldm16.s.a_sm[hw][hl] = 0;
                            }
                            if (valid_col)
                            {
                                int32_t ww[8];
                                DecodedVerifierBlockScale ws;
                                decodeSingleColBlockWordsAs<CB, kForm>(
                                    w, meta_planes, b_me, col, ww, ws, nullptr, &sb_idx, &sb_raw);
                                sh.ldm16.s.w_u4[warp][lane][0u ^ (hl & 1u)] = make_uint4(ww[0], ww[1], ww[2], ww[3]);
                                sh.ldm16.s.w_u4[warp][lane][1u ^ (hl & 1u)] = make_uint4(ww[4], ww[5], ww[6], ww[7]);
                                sh.ldm16.s.w_slo[warp][lane] = ws.s_lo;
                                if constexpr (kNeedsSums || kDualScale) sh.ldm16.s.w_shi[warp][lane] = ws.s_hi;
                            }
                            else
                            {
                                sh.ldm16.s.w_slo[warp][lane] = 0.0f;
                                if constexpr (kNeedsSums || kDualScale) sh.ldm16.s.w_shi[warp][lane] = 0.0f;
                            }
                        }
                        __syncwarp(0xffffffffu);
                        auto run_part = [&](uint32_t w_addr, unsigned w_off, unsigned p_slot,
                                            uint32_t aL_addr, uint32_t aH_addr,
                                            float (&al)[4], float (&ah)[4]) __attribute__((always_inline)) {
                            uint32_t wa[4];
                            verifierLdmatrixX4(wa, w_addr);
                            uint32_t xbL[2];
                            verifierLdmatrixX2(xbL, aL_addr);
                            DecodedVerifierBlockScale ws0{}, ws1{};
                            ws0.s_lo = sh.ldm16.s.w_slo[warp][w_off + lane_row];
                            ws1.s_lo = sh.ldm16.s.w_slo[warp][w_off + lane_row + 8u];
                            if constexpr (kNeedsSums || kDualScale)
                            {
                                ws0.s_hi = sh.ldm16.s.w_shi[warp][w_off + lane_row];
                                ws1.s_hi = sh.ldm16.s.w_shi[warp][w_off + lane_row + 8u];
                            }
                            auto dm = [&](const uint32_t (&xb)[2], float sc0, float sc1, int32_t s0, int32_t s1, float (&acc)[4]) __attribute__((always_inline)) {
                                int32_t dl[4] = {0, 0, 0, 0}, dh[4] = {0, 0, 0, 0};
                                if constexpr (kDualScale)
                                {
                                    const uint32_t x0[2] = {xb[0], 0u};
                                    const uint32_t x1[2] = {0u, xb[1]};
                                    mmaM16N8K32(dl, wa, x0);
                                    mmaM16N8K32(dh, wa, x1);
                                }
                                else
                                {
                                    mmaM16N8K32(dl, wa, xb);
                                }
                                acc[0] = __fadd_rn(acc[0], evalReducedTermsPreDecoded<CB>(dl[0], dh[0], sc0, ws0, s0, 0, 0, 0));
                                acc[1] = __fadd_rn(acc[1], evalReducedTermsPreDecoded<CB>(dl[1], dh[1], sc1, ws0, s1, 0, 0, 0));
                                acc[2] = __fadd_rn(acc[2], evalReducedTermsPreDecoded<CB>(dl[2], dh[2], sc0, ws1, s0, 0, 0, 0));
                                acc[3] = __fadd_rn(acc[3], evalReducedTermsPreDecoded<CB>(dl[3], dh[3], sc1, ws1, s1, 0, 0, 0));
                            };
                            dm(xbL, sh.ldm16.s.a_sc[p_slot][r_c0], sh.ldm16.s.a_sc[p_slot][r_c1],
                               kNeedsSums ? static_cast<int32_t>(sh.ldm16.s.a_sm[p_slot][r_c0]) : 0,
                               kNeedsSums ? static_cast<int32_t>(sh.ldm16.s.a_sm[p_slot][r_c1]) : 0, al);
                            if (has_hi)
                            {
                                uint32_t xbH[2];
                                verifierLdmatrixX2(xbH, aH_addr);
                                dm(xbH, sh.ldm16.s.a_sc[p_slot][8u + r_c0], sh.ldm16.s.a_sc[p_slot][8u + r_c1],
                                   kNeedsSums ? static_cast<int32_t>(sh.ldm16.s.a_sm[p_slot][8u + r_c0]) : 0,
                                   kNeedsSums ? static_cast<int32_t>(sh.ldm16.s.a_sm[p_slot][8u + r_c1]) : 0, ah);
                            }
                        };
                        if (v0) run_part(w0_addr, 0u,  p0_slot, a0L_addr, a0H_addr, al0, ah0);
                        if (v1) run_part(w1_addr, 16u, p1_slot, a1L_addr, a1H_addr, al1, ah1);
                        __syncwarp(0xffffffffu);
                    }
                }
                __syncthreads();
                auto st_p = [&](unsigned p_slot, const float (&al)[4], const float (&ah)[4]) __attribute__((always_inline)) {
                    sh.ldm16.part[p_slot][r_c0][lane_row]      = al[0];
                    sh.ldm16.part[p_slot][r_c1][lane_row]      = al[1];
                    sh.ldm16.part[p_slot][r_c0][lane_row + 8u] = al[2];
                    sh.ldm16.part[p_slot][r_c1][lane_row + 8u] = al[3];
                    if (has_hi)
                    {
                        sh.ldm16.part[p_slot][r_c0 + 8u][lane_row]      = ah[0];
                        sh.ldm16.part[p_slot][r_c1 + 8u][lane_row]      = ah[1];
                        sh.ldm16.part[p_slot][r_c0 + 8u][lane_row + 8u] = ah[2];
                        sh.ldm16.part[p_slot][r_c1 + 8u][lane_row + 8u] = ah[3];
                    }
                };
                if (active_p0) st_p(p0_slot, al0, ah0);
                if (active_p1) st_p(p1_slot, al1, ah1);
                __syncthreads();
                if (static_cast<int>(hw) < live_rows && valid_col)
                {
#pragma unroll
                    for (unsigned po = 0u; po < 16u; ++po)
                        if (po < chunk) out_acc = __fadd_rn(out_acc, sh.ldm16.part[po][hw][hl]);
                }
                __syncthreads();
            }
        });

        if (static_cast<int>(hw) < live_rows && valid_col)
            storeDenseOrSplitQGateRow<SplitQGate>(
                proj.output, n, col, static_cast<int>(hw), out_acc, dst_q, dst_gate, q_dim);
    }

    /**
     * @brief Roofline Phase 1b: Same-Wave-Balanced All-Warp Q8_0 HC Down || Concurrent HC Injection!
     *
     * Computes exact minimum CTAs `hd_min_ctas` needed to preserve `HCDown`'s exact wave count on `num_ctas`
     * (e.g., for `low_rank=320, kb=46` -> `1,840` warps = `2` waves on `160` CTAs, `hd_min_ctas = 115` ->
     * `45` FREE CTAs for up to `44` concurrent `HC_Inj` CTAs!), hiding `HC_Inj` 100% inside `P1b` while
     * keeping `P1b_red` completely clean (`~2.5 us`)!
     */
    template <bool Compat>
    __device__ __forceinline__ void phaseVerifierHCDownAndInj(
        const VerifierProjection &hc_down,
        int live_rows,
        int hidden,
        int low_rank,
        unsigned hd_slots0,
        float *__restrict__ tmp0,
        float *__restrict__ tmp1,
        unsigned hd_slots1,
        bool has_float_inj,
        bool has_quant_inj,
        const float *__restrict__ normalized_out,
        const void *__restrict__ hc_injection_weights,
        std::uint8_t hc_injection_encoding,
        float *__restrict__ injection_out,
        const VerifierProjection &hc_injection_quant,
        const int8_t *__restrict__ norm_codes,
        const float *__restrict__ norm_scales,
        VerifierProjectShared &sh,
        int cta_id,
        int num_ctas,
        float *__restrict__ tmp2 = nullptr,
        unsigned hd_slots2 = 0u,
        float *__restrict__ tmp3 = nullptr,
        unsigned hd_slots3 = 0u)
    {
        const unsigned hd_kb = static_cast<unsigned>(hc_down.k_partitions);
        const bool use_hd16 = (!Compat) && (live_rows >= 2) &&
            ((static_cast<unsigned>(low_rank) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(hc_down.weights.payload) & 15u) == 0u);
        const unsigned hd_tiles = (live_rows >= 2)
            ? (use_hd16 ? (static_cast<unsigned>(low_rank) >> 4) : (static_cast<unsigned>(low_rank) >> 3))
            : (static_cast<unsigned>(low_rank) >> 4);
        const unsigned hd_tasks = hd_tiles * hd_kb;
        const unsigned full_warps = static_cast<unsigned>(num_ctas) * 8u;
        const unsigned hd_waves = max(1u, (hd_tasks + full_warps - 1u) / full_warps);
        const unsigned per_wave_warps = (hd_tasks + hd_waves - 1u) / hd_waves;
        const unsigned hd_min_ctas = max(1u, (per_wave_warps + 7u) >> 3);
        const unsigned avail_inj = (static_cast<unsigned>(num_ctas) > hd_min_ctas)
            ? (static_cast<unsigned>(num_ctas) - hd_min_ctas) : 0u;
        const unsigned min_inj = has_float_inj ? 4u : (has_quant_inj ? 1u : 0u);
        const bool overlap_inj = (min_inj > 0u) && (avail_inj >= min_inj);
        const unsigned inj_groups = (overlap_inj && has_float_inj)
            ? min(static_cast<unsigned>(live_rows), min(16u, max(1u, avail_inj >> 2)))
            : 1u;
        const int hd_ctas = overlap_inj
            ? (num_ctas - static_cast<int>(has_float_inj ? (4u * inj_groups) : 1u))
            : num_ctas;

        if (cta_id < hd_ctas)
        {
            verifierHCDownQ8AllWarps<!Compat>(
                hc_down, live_rows, norm_codes, norm_scales,
                hd_slots0, tmp0, tmp1, hd_slots1,
                cta_id, hd_ctas, tmp2, hd_slots2,
                Compat ? nullptr : &sh, tmp3, hd_slots3);
        }

        const bool run_inj = overlap_inj
            ? (cta_id >= hd_ctas)
            : (has_float_inj ? (cta_id < 4) : (has_quant_inj && cta_id == 0));
        if (run_inj)
        {
            if (has_float_inj)
            {
                const unsigned task = overlap_inj ? static_cast<unsigned>(cta_id - hd_ctas) : static_cast<unsigned>(cta_id);
                const unsigned col_start = overlap_inj ? (task & 3u) : task;
                const unsigned col_step  = overlap_inj ? 4u : static_cast<unsigned>(num_ctas);
                const unsigned grp = overlap_inj ? (task >> 2) : 0u;
                const int r_begin = static_cast<int>((grp * static_cast<unsigned>(live_rows)) / inj_groups);
                const int r_end   = static_cast<int>(((grp + 1u) * static_cast<unsigned>(live_rows)) / inj_groups);
#pragma unroll 1
                for (unsigned col = col_start; col < 4u; col += col_step)
                {
                    verifierFloatingRowProjectionSlice<Compat>(
                        normalized_out, hc_injection_weights, hc_injection_encoding,
                        injection_out, r_begin, r_end, 4, hidden * 4, sh,
                        static_cast<int>(col));
                }
            }
            else if (has_quant_inj)
            {
                if constexpr (Compat)
                {
                    verifierProjectTile32Dynamic(
                        hc_injection_quant, 0u, live_rows, norm_codes, norm_scales, sh);
                }
                else
                {
                    if (hc_injection_quant.weights.n <= 4)
                        verifierHCQuantInjQ8Fast(
                            hc_injection_quant, live_rows, norm_codes, norm_scales, sh);
                    else
                        verifierProjectTile32<19, false, false>(
                            hc_injection_quant, 0u, live_rows, norm_codes, norm_scales, sh);
                }
            }
        }
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __device__ __forceinline__ uint32_t ldGlobalCsU8(const uint8_t *p) noexcept
    {
        uint32_t v;
        asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(p));
        return v;
    }

    /** @brief True iff an IQ2_{XXS,XS,S} matrix is eligible for the streaming aligned4 primary-coded 32-col path. */
    template <uint8_t CB>
    __device__ __forceinline__ bool verifierIq2FastPrimaryEligible(const DeviceNativeQuantisedMatrixDesc &w) noexcept
    {
        static_assert(CB == 13u || CB == 14u || CB == 15u);
        if (!verifierUsesPrimaryMetadataForm<CB>(w))
            return false;
        if constexpr (CB == 15u)
            return (reinterpret_cast<uintptr_t>(w.payload) & 7u) == 0u;
        else
            return ((w.n & 3) == 0) && ((reinterpret_cast<uintptr_t>(w.payload) & 3u) == 0u);
    }

    /** @brief True iff runtime `w.codebook_id` in `{13,14,15}` (or `{13}` when `!AllowAll`) is fast-path eligible. */
    template <bool AllowAll>
    __device__ __forceinline__ bool verifierIq2FastEligibleDyn(const DeviceNativeQuantisedMatrixDesc &w) noexcept
    {
        if constexpr (AllowAll)
        {
            if (w.codebook_id == 15u) return verifierIq2FastPrimaryEligible<15>(w);
            if (w.codebook_id == 14u) return verifierIq2FastPrimaryEligible<14>(w);
        }
        if (w.codebook_id == 13u) return verifierIq2FastPrimaryEligible<13>(w);
        return false;
    }

    /** @brief Decode half (16 elements = 4 int32s, g_base = 0 or 2) of an IQ2_{XXS,XS,S} block (cuts live regs by 4!). */
    template <bool AllowAll>
    __device__ __forceinline__ void decodeVerifierIq2HalfDyn(
        uint8_t cb,
        unsigned g_base,
        uint32_t iw,
        uint32_t sw,
        uint32_t hi,
        const VerifierProjectShared &sh,
        int32_t &w0,
        int32_t &w1,
        int32_t &w2,
        int32_t &w3)
    {
        const uint32_t kPos = verifierLoadImmReg<0x002b1908u>();
        constexpr uint32_t kNeg = 0x00d5e7f8u;
        auto dec_g = [&](unsigned g, int32_t &lo, int32_t &hi_o) __attribute__((always_inline)) {
            uint32_t idx = (iw >> (8u * g)) & 0xffu;
            uint32_t sel;
            if constexpr (AllowAll)
            {
                if (cb == 15u)
                {
                    sel = sh.ldm_iq2.lut_xxs[idx] |
                        __ldg(verifier_iq2_sign7_selectors.words + ((sw >> (8u * g)) & 0x7fu));
                }
                else if (cb == 14u)
                {
                    idx |= ((hi >> g) & 1u) << 8u;
                    sel = sh.ldm_iq2.lut_xs[idx] |
                        __ldg(verifier_iq2_sign7_selectors.words + ((sw >> (8u * g)) & 0x7fu));
                }
                else
                {
                    idx |= ((hi >> (2u * g)) & 3u) << 8u;
                    sel = sh.ldm_iq2.lut_s[idx] |
                        __ldg(verifier_iq2_sign8_selectors.words + ((sw >> (8u * g)) & 0xffu));
                }
            }
            else
            {
                idx |= ((hi >> (2u * g)) & 3u) << 8u;
                sel = sh.ldm_iq2.lut_s[idx] |
                    __ldg(verifier_iq2_sign8_selectors.words + ((sw >> (8u * g)) & 0xffu));
            }
            lo   = verifierPrmtRaw(kPos, kNeg, sel);
            hi_o = verifierPrmtRaw(kPos, kNeg, sel >> 16u);
        };
        dec_g(g_base, w0, w1);
        dec_g(g_base + 1u, w2, w3);
    }

    /**
     * @brief Issue raw streaming global loads for one primary-coded IQ2_{XXS,XS,S} block with ZERO ALU
     *        dependency on the loaded words so `ptxas` never stalls on the long scoreboard during prefetch!
     */
    template <bool AllowAll>
    __device__ __forceinline__ void issueVerifierIq2RawCsDyn(
        uint8_t cb,
        const DeviceNativeQuantisedMatrixDesc &w,
        const ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes &mp,
        unsigned b,
        unsigned col,
        unsigned n,
        uint32_t &r0,
        uint32_t &r1,
        uint32_t &r2,
        uint32_t &c13)
    {
        const std::size_t e = static_cast<std::size_t>(b) * n + col;
        if constexpr (AllowAll)
        {
            if (cb == 15u)
            {
                const uint2 v = ldGlobalCsU2(reinterpret_cast<const uint2 *>(w.payload + e * 8u));
                r0 = v.x;
                r1 = v.y;
                r2 = 0u;
                c13 = 0u;
                return;
            }
        }
        const uint8_t *pay = w.payload + e * 9u;
        const auto *words = reinterpret_cast<const uint32_t *>(pay - (col & 3u));
        r0 = ldGlobalCsU32(words);
        r1 = ldGlobalCsU32(words + 1);
        r2 = ldGlobalCsU32(words + 2);
        c13 = (!AllowAll || cb == 13u)
            ? ldGlobalCsU8(reinterpret_cast<const uint8_t *>(mp.primary) + e)
            : 0u;
    }

    /** @brief Unpack deferred raw IQ2_{XXS,XS,S} words into `(iw, sw, hw)` right before decode (requires aligned4 `n%4==0`). */
    template <bool AllowAll>
    __device__ __forceinline__ void unpackVerifierIq2RawDyn(
        uint8_t cb,
        unsigned col,
        uint32_t r0,
        uint32_t r1,
        uint32_t r2,
        uint32_t c13,
        uint32_t &iw,
        uint32_t &sw,
        uint32_t &hw)
    {
        if constexpr (AllowAll)
        {
            if (cb == 15u)
            {
                iw = r0;
                sw = r1;
                hw = 0u;
                return;
            }
        }
        const unsigned sh = (col & 3u) << 3u;
        iw = __funnelshift_r(r0, r1, sh);
        hw = (r1 >> sh) & 0xffu;
        sw = __funnelshift_rc(r1, r2, sh + 8u);
        if (!AllowAll || cb == 13u)
            hw |= (c13 << 8u);
    }

    /** @brief Load one IQ2_{XXS,XS,S} 16-bit FP16 superblock word with non-polluting streaming `ld.global.cs.u16`. */
    template <bool AllowAll>
    __device__ __forceinline__ uint32_t loadVerifierIq2SbDyn(
        uint8_t cb,
        const void *secondary,
        std::size_t sb_idx)
    {
        namespace sb = ::llaminar2::native_quantised_superblock;
        static_assert(!sb::superblockHasDmin(15) && !sb::superblockHasDmin(14) && !sb::superblockHasDmin(13));
        (void)cb;
        return ldGlobalCsU16(static_cast<const uint16_t *>(secondary) + sb_idx);
    }

    /** @brief Decode IQ2_{XXS,XS,S} block scale from payload code and raw superblock word. */
    template <bool AllowAll>
    __device__ __forceinline__ DecodedVerifierBlockScale decodeVerifierIq2ScaleDyn(
        uint8_t cb,
        uint32_t sw,
        uint32_t hw_in,
        uint32_t sbr)
    {
        namespace sb = ::llaminar2::native_quantised_superblock;
        if constexpr (AllowAll)
        {
            if (cb == 15u)
            {
                const auto meta = sb::decodeSuperblockMetadata<15>(extractTopBits4(sw), sbr);
                return decodeBlockScaleOnce<15>(meta.primary, meta.secondary, meta.emin, 0u);
            }
            if (cb == 14u)
            {
                const uint32_t code = extractTopBits4(sw) | (((hw_in & 0xffu) >> 4u) << 4u);
                const auto meta = sb::decodeSuperblockMetadata<14>(code, sbr);
                return decodeBlockScaleOnce<14>(meta.primary, meta.secondary, meta.emin, 0u);
            }
        }
        const auto meta = sb::decodeSuperblockMetadata<13>(hw_in >> 8u, sbr);
        return decodeBlockScaleOnce<13>(meta.primary, meta.secondary, meta.emin, 0u);
    }

    /**
     * @brief Continuous 2-partition/warp (`10` contiguous K32 blocks/warp!) 2-ahead IQ2_XXS (CB=15, `bps==5`)
     *        Dual Gate+Up DP4A (`1 <= r_cnt <= 4`, `699 GB/s` on sm_86, 0-ULP exact, ZERO wave cliff!).
     *
     * Replaces burst all-5 preload + ALU sign7 + 4w/tile (beats both at every active-expert count `n=35..139`!):
     * - `r_cnt <= 2`: steady 2-ahead `ld.global.cs.v2.u32` (reusing `w0..w3` decode regs across Gate/Up), shared `int4`
     *   activations + `act_scales`, and `__ldg(verifier_iq2_sign7_selectors)` (saves `+3..+9 us/L` vs ALU sign7!).
     * - `r_cnt = 3, 4`: sequential Gate-then-Up low-reg 2-ahead DP4A (-16 peak regs, L1-hot acts, 0-ULP exact).
     * - Caller overlaps idle warp 7 `fetch_next_iq2_task` right after return with `dp_part` reduction + quant.
     */
    /** @brief Reads `%tid.x` fresh to stop global CSE from pinning `warp`/`lane`/SMEM offsets across unrelated phases. */
    template <unsigned UnsafeByteOff = 0u, unsigned SrPackByteOff = 0u>
    __device__ __forceinline__ void verifierIq2XxsBps5DualGateUpDp4a32(
        const DeviceNativeQuantisedMatrixDesc &wg,
        const DeviceNativeQuantisedMatrixDesc &wu,
        unsigned kb,
        unsigned col_base32,
        int r_cnt,
        const std::int32_t *__restrict__ packed_rows,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        VerifierProjectShared &sh,
        float &g_out,
        float &u_out)
    {
        namespace sb = ::llaminar2::native_quantised_superblock;
        using namespace ::llaminar2::native_quantised_scale;
        const unsigned tf = verifierReadTidFresh();
        const unsigned warp = tf >> 5;
        const unsigned lane = tf & 31u;
        const unsigned n = static_cast<unsigned>(wg.n);
        const unsigned blocks = static_cast<unsigned>(wg.blocks_per_row);
        const unsigned K = blocks * 32u;
        const unsigned col = col_base32 + lane;
        const bool valid_col = (col < n);
        const auto mg = metadataPlanes(wg);
        const auto mu = metadataPlanes(wu);
        constexpr uint32_t kNeg = 0x00d5e7f8u;
        auto dec_g_k = [&](uint2 v, unsigned g, uint32_t kp, int32_t &lo, int32_t &hi_o) __attribute__((always_inline)) {
            const uint32_t sel = sh.ldm_iq2.lut_xxs[(v.x >> (8u * g)) & 0xffu] |
                __ldg(verifier_iq2_sign7_selectors.words + ((v.y >> (8u * g)) & 0x7fu));
            lo   = verifierPrmtRaw(kp, kNeg, sel);
            hi_o = verifierPrmtRaw(kp, kNeg, sel >> 16u);
        };
        auto dec_g = [&](uint2 v, unsigned g, int32_t &lo, int32_t &hi_o) __attribute__((always_inline)) {
            dec_g_k(v, g, verifierLoadImmLocal<0x002b1908u>(), lo, hi_o);
        };

        g_out = 0.0f;
        u_out = 0.0f;
        if (kb == 0u)
            return;

        auto read_sr_pack = [&]() __attribute__((always_inline)) -> uint32_t {
            if constexpr (SrPackByteOff != 0u)
            {
                uint32_t sp;
                const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh)) + SrPackByteOff;
                asm volatile("ld.shared.u32 %0, [%1];" : "=r"(sp) : "r"(sa));
                return sp;
            }
            else
            {
                uint32_t sp = static_cast<unsigned>(__ldg(packed_rows + 0) >> 8) & 0xffu;
                if (r_cnt > 1) sp |= (static_cast<unsigned>(__ldg(packed_rows + 1) >> 8) & 0xffu) << 8u;
                if (r_cnt > 2) sp |= (static_cast<unsigned>(__ldg(packed_rows + 2) >> 8) & 0xffu) << 16u;
                if (r_cnt > 3) sp |= (static_cast<unsigned>(__ldg(packed_rows + 3) >> 8) & 0xffu) << 24u;
                return sp;
            }
        };

        if (r_cnt <= 2)
        {
            const auto *gp = reinterpret_cast<const uint2 *>(wg.payload) + col;
            const auto *up = reinterpret_cast<const uint2 *>(wu.payload) + col;
#pragma unroll 1
            for (unsigned p_chunk = 0u; p_chunk < kb; p_chunk += 16u)
            {
                const unsigned chunk16 = min(16u, kb - p_chunk);
                const unsigned p_start = warp * 2u;
                if (p_start < chunk16)
                {
                    const unsigned p_cnt = min(2u, chunk16 - p_start);
                    const unsigned b_start = (p_chunk + p_start) * 5u;
                    const unsigned b_end = min(blocks, b_start + p_cnt * 5u);
                    if (valid_col && b_start < b_end)
                    {
                        uint2 gc0 = ldGlobalCsU2(gp + static_cast<std::size_t>(b_start) * n);
                        uint2 uc0 = ldGlobalCsU2(up + static_cast<std::size_t>(b_start) * n);
                        uint2 gc1 = make_uint2(0u, 0u), uc1 = make_uint2(0u, 0u);
                        if (b_start + 1u < b_end)
                        {
                            gc1 = ldGlobalCsU2(gp + static_cast<std::size_t>(b_start + 1u) * n);
                            uc1 = ldGlobalCsU2(up + static_cast<std::size_t>(b_start + 1u) * n);
                        }
                        // Preload all <= 3 16-bit FP16 superblocks spanning b_start..b_end-1 (<= 10 blocks) ONCE
                        // via non-polluting ld.global.cs.u16 alongside gc0/uc0/gc1/uc1 (eliminates pi=1 reload!).
                        const auto *g_sec16 = static_cast<const uint16_t *>(mg.secondary) + col;
                        const auto *u_sec16 = static_cast<const uint16_t *>(mu.secondary) + col;
                        const unsigned g_sbf = (b_start + mg.superblock_phase) >> 3u;
                        const unsigned g_sbl = (b_end - 1u + mg.superblock_phase) >> 3u;
                        const unsigned u_sbf = (b_start + mu.superblock_phase) >> 3u;
                        const unsigned u_sbl = (b_end - 1u + mu.superblock_phase) >> 3u;
                        const uint32_t sbf_pack = (g_sbf & 0xffffu) | ((u_sbf & 0xffffu) << 16u);
                        const uint32_t g_sr0 = ldGlobalCsU16(g_sec16 + static_cast<std::size_t>(g_sbf) * n);
                        const uint32_t g_sr1 = (g_sbl > g_sbf)
                            ? ldGlobalCsU16(g_sec16 + static_cast<std::size_t>(g_sbf + 1u) * n) : g_sr0;
                        const uint32_t g_s2 = (g_sbl > g_sbf + 1u)
                            ? ldGlobalCsU16(g_sec16 + static_cast<std::size_t>(g_sbf + 2u) * n) : g_sr1;
                        const uint32_t g_s01 = g_sr0 | (g_sr1 << 16u);
                        const uint32_t u_sr0 = ldGlobalCsU16(u_sec16 + static_cast<std::size_t>(u_sbf) * n);
                        const uint32_t u_sr1 = (u_sbl > u_sbf)
                            ? ldGlobalCsU16(u_sec16 + static_cast<std::size_t>(u_sbf + 1u) * n) : u_sr0;
                        const uint32_t u_s2 = (u_sbl > u_sbf + 1u)
                            ? ldGlobalCsU16(u_sec16 + static_cast<std::size_t>(u_sbf + 2u) * n) : u_sr1;
                        const uint32_t u_s01 = u_sr0 | (u_sr1 << 16u);
                        if constexpr (UnsafeByteOff != 0u)
                        {
                            if (!(verifierIq2SbIsSafe(g_sr0) && verifierIq2SbIsSafe(g_sr1) && verifierIq2SbIsSafe(g_s2) &&
                                  verifierIq2SbIsSafe(u_sr0) && verifierIq2SbIsSafe(u_sr1) && verifierIq2SbIsSafe(u_s2)))
                            {
                                const uint32_t ua = static_cast<uint32_t>(__cvta_generic_to_shared(&sh)) + UnsafeByteOff;
                                asm volatile("{ .reg .u32 _tmp; atom.shared.exch.b32 _tmp, [%0], 2; }" :: "r"(ua) : "memory");
                            }
                        }
                        if (r_cnt == 1 && (b_start + p_cnt * 5u) <= blocks)
                        {
                            // Dedicated rc==1 unrolled-5 rotating 3-slot schedule: eliminates gc0=gc1 MOV copy,
                            // hoists row-0 pointers inside rc==1 only, and reuses w0/w1 (0B spill!).
                            const unsigned sr0 = read_sr_pack() & 0xffu;
                            const int8_t *ac_r0 = act_codes + static_cast<std::size_t>(sr0) * K;
                            const float *as_r0 = act_scales + static_cast<std::size_t>(sr0) * blocks;
                            auto eval_rc1 = [&](uint2 gv, uint2 uv, unsigned b, float &ga0, float &ua0) __attribute__((always_inline)) {
                                const uint32_t kp = verifierLoadImmLocal<0x002b1908u>();
                                const int4 *ap = reinterpret_cast<const int4 *>(ac_r0 + b * 32u);
                                const int4 al = __ldg(ap);
                                int32_t w0, w1;
                                dec_g_k(gv, 0u, kp, w0, w1);
                                int32_t gdl0 = __dp4a(w1, al.y, __dp4a(w0, al.x, 0));
                                dec_g_k(gv, 1u, kp, w0, w1);
                                gdl0 = __dp4a(w1, al.w, __dp4a(w0, al.z, gdl0));
                                dec_g_k(uv, 0u, kp, w0, w1);
                                int32_t udl0 = __dp4a(w1, al.y, __dp4a(w0, al.x, 0));
                                dec_g_k(uv, 1u, kp, w0, w1);
                                udl0 = __dp4a(w1, al.w, __dp4a(w0, al.z, udl0));
                                const int4 ah = __ldg(ap + 1);
                                const float s0 = __ldg(as_r0 + b);
                                {
                                    dec_g_k(gv, 2u, kp, w0, w1);
                                    int32_t gdh0 = __dp4a(w1, ah.y, __dp4a(w0, ah.x, 0));
                                    dec_g_k(gv, 3u, kp, w0, w1);
                                    gdh0 = __dp4a(w1, ah.w, __dp4a(w0, ah.z, gdh0));
                                    const unsigned gd = ((b + mg.superblock_phase) >> 3u) - (sbf_pack & 0xffffu);
                                    const uint32_t gsbr = (gd == 0u) ? (g_s01 & 0xffffu) : ((gd == 1u) ? (g_s01 >> 16u) : g_s2);
                                    const float gd_f = __half2float(__ushort_as_half(static_cast<uint16_t>(gsbr)));
                                    DecodedVerifierBlockScale gws{};
                                    gws.s_lo = verifierIq2SafeScaleF32(gd_f, extractTopBits4(gv.y) & 15u);
                                    ga0 = __fadd_rn(ga0, evalReducedTermsPreDecoded<15>(gdl0, gdh0, s0, gws, 0, 0, 0, 0));
                                }
                                {
                                    dec_g_k(uv, 2u, kp, w0, w1);
                                    int32_t udh0 = __dp4a(w1, ah.y, __dp4a(w0, ah.x, 0));
                                    dec_g_k(uv, 3u, kp, w0, w1);
                                    udh0 = __dp4a(w1, ah.w, __dp4a(w0, ah.z, udh0));
                                    const unsigned ud = ((b + mu.superblock_phase) >> 3u) - (sbf_pack >> 16u);
                                    const uint32_t usbr = (ud == 0u) ? (u_s01 & 0xffffu) : ((ud == 1u) ? (u_s01 >> 16u) : u_s2);
                                    const float ud_f = __half2float(__ushort_as_half(static_cast<uint16_t>(usbr)));
                                    DecodedVerifierBlockScale uws{};
                                    uws.s_lo = verifierIq2SafeScaleF32(ud_f, extractTopBits4(uv.y) & 15u);
                                    ua0 = __fadd_rn(ua0, evalReducedTermsPreDecoded<15>(udl0, udh0, s0, uws, 0, 0, 0, 0));
                                }
                            };
#pragma unroll 1
                            for (unsigned pi = 0u; pi < p_cnt; ++pi)
                            {
                                const unsigned b0 = b_start + pi * 5u;
                                float ga0 = 0.0f, ua0 = 0.0f;
                                uint2 g2 = ldGlobalCsU2(gp + static_cast<std::size_t>(b0 + 2u) * n);
                                uint2 u2 = ldGlobalCsU2(up + static_cast<std::size_t>(b0 + 2u) * n);
                                eval_rc1(gc0, uc0, b0 + 0u, ga0, ua0);
                                gc0 = ldGlobalCsU2(gp + static_cast<std::size_t>(b0 + 3u) * n);
                                uc0 = ldGlobalCsU2(up + static_cast<std::size_t>(b0 + 3u) * n);
                                eval_rc1(gc1, uc1, b0 + 1u, ga0, ua0);
                                gc1 = ldGlobalCsU2(gp + static_cast<std::size_t>(b0 + 4u) * n);
                                uc1 = ldGlobalCsU2(up + static_cast<std::size_t>(b0 + 4u) * n);
                                eval_rc1(g2, u2, b0 + 2u, ga0, ua0);
                                if (pi + 1u < p_cnt)
                                {
                                    g2 = ldGlobalCsU2(gp + static_cast<std::size_t>(b0 + 5u) * n);
                                    u2 = ldGlobalCsU2(up + static_cast<std::size_t>(b0 + 5u) * n);
                                }
                                eval_rc1(gc0, uc0, b0 + 3u, ga0, ua0);
                                if (pi + 1u < p_cnt)
                                {
                                    gc0 = ldGlobalCsU2(gp + static_cast<std::size_t>(b0 + 6u) * n);
                                    uc0 = ldGlobalCsU2(up + static_cast<std::size_t>(b0 + 6u) * n);
                                }
                                eval_rc1(gc1, uc1, b0 + 4u, ga0, ua0);
                                gc1 = gc0; uc1 = uc0; gc0 = g2; uc0 = u2;
                                const unsigned p_loc = p_start + pi;
                                sh.ldm_iq2.dp_part[0][p_loc][0][lane] = ga0;
                                sh.ldm_iq2.dp_part[1][p_loc][0][lane] = ua0;
                            }
                        }
                        else
                        {
                        const uint32_t sp12 = read_sr_pack();
                        const unsigned sr0 = sp12 & 0xffu;
                        const unsigned sr1 = (sp12 >> 8u) & 0xffu;
#pragma unroll 1
                        for (unsigned pi = 0u; pi < p_cnt; ++pi)
                        {
                            const unsigned b0 = b_start + pi * 5u;
                            const unsigned b1 = min(b_end, b0 + 5u);
                            float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
                            if (b0 < b1)
                            {
#pragma unroll 1
                                for (unsigned b = b0; b < b1; ++b)
                                {
                                    uint2 gn = make_uint2(0u, 0u), un = make_uint2(0u, 0u);
                                    if (b + 2u < b_end)
                                    {
                                        gn = ldGlobalCsU2(gp + static_cast<std::size_t>(b + 2u) * n);
                                        un = ldGlobalCsU2(up + static_cast<std::size_t>(b + 2u) * n);
                                    }
                                    const uint32_t kp = verifierLoadImmLocal<0x002b1908u>();
                                    int32_t gdl0, gdl1 = 0, udl0, udl1 = 0;
                                    {
                                        const int4 a0 = __ldg(reinterpret_cast<const int4 *>(act_codes + static_cast<std::size_t>(sr0) * K + b * 32u));
                                        int4 a1{};
                                        if (r_cnt > 1)
                                            a1 = __ldg(reinterpret_cast<const int4 *>(act_codes + static_cast<std::size_t>(sr1) * K + b * 32u));
                                        int32_t w0, w1;
                                        dec_g_k(gc0, 0u, kp, w0, w1);
                                        gdl0 = __dp4a(w1, a0.y, __dp4a(w0, a0.x, 0));
                                        if (r_cnt > 1) gdl1 = __dp4a(w1, a1.y, __dp4a(w0, a1.x, 0));
                                        dec_g_k(gc0, 1u, kp, w0, w1);
                                        gdl0 = __dp4a(w1, a0.w, __dp4a(w0, a0.z, gdl0));
                                        if (r_cnt > 1) gdl1 = __dp4a(w1, a1.w, __dp4a(w0, a1.z, gdl1));
                                        dec_g_k(uc0, 0u, kp, w0, w1);
                                        udl0 = __dp4a(w1, a0.y, __dp4a(w0, a0.x, 0));
                                        if (r_cnt > 1) udl1 = __dp4a(w1, a1.y, __dp4a(w0, a1.x, 0));
                                        dec_g_k(uc0, 1u, kp, w0, w1);
                                        udl0 = __dp4a(w1, a0.w, __dp4a(w0, a0.z, udl0));
                                        if (r_cnt > 1) udl1 = __dp4a(w1, a1.w, __dp4a(w0, a1.z, udl1));
                                    }
                                    {
                                        const int4 a0 = __ldg(reinterpret_cast<const int4 *>(act_codes + static_cast<std::size_t>(sr0) * K + b * 32u) + 1);
                                        const float s0 = __ldg(act_scales + static_cast<std::size_t>(sr0) * blocks + b);
                                        int4 a1{};
                                        float s1 = 0.0f;
                                        if (r_cnt > 1)
                                        {
                                            a1 = __ldg(reinterpret_cast<const int4 *>(act_codes + static_cast<std::size_t>(sr1) * K + b * 32u) + 1);
                                            s1 = __ldg(act_scales + static_cast<std::size_t>(sr1) * blocks + b);
                                        }
                                        {
                                            int32_t w4, w5;
                                            dec_g_k(gc0, 2u, kp, w4, w5);
                                            int32_t gdh0 = __dp4a(w5, a0.y, __dp4a(w4, a0.x, 0));
                                            int32_t gdh1 = (r_cnt > 1) ? __dp4a(w5, a1.y, __dp4a(w4, a1.x, 0)) : 0;
                                            dec_g_k(gc0, 3u, kp, w4, w5);
                                            gdh0 = __dp4a(w5, a0.w, __dp4a(w4, a0.z, gdh0));
                                            if (r_cnt > 1) gdh1 = __dp4a(w5, a1.w, __dp4a(w4, a1.z, gdh1));
                                            const unsigned gd = ((b + mg.superblock_phase) >> 3u) - (sbf_pack & 0xffffu);
                                            const uint32_t gsbr = (gd == 0u) ? (g_s01 & 0xffffu) : ((gd == 1u) ? (g_s01 >> 16u) : g_s2);
                                            const float gd_f = __half2float(__ushort_as_half(static_cast<uint16_t>(gsbr)));
                                            DecodedVerifierBlockScale gws{};
                                            gws.s_lo = verifierIq2SafeScaleF32(gd_f, extractTopBits4(gc0.y) & 15u);
                                            ga0 = __fadd_rn(ga0, evalReducedTermsPreDecoded<15>(gdl0, gdh0, s0, gws, 0, 0, 0, 0));
                                            if (r_cnt > 1)
                                                ga1 = __fadd_rn(ga1, evalReducedTermsPreDecoded<15>(gdl1, gdh1, s1, gws, 0, 0, 0, 0));
                                        }
                                        {
                                            int32_t w4, w5;
                                            dec_g_k(uc0, 2u, kp, w4, w5);
                                            int32_t udh0 = __dp4a(w5, a0.y, __dp4a(w4, a0.x, 0));
                                            int32_t udh1 = (r_cnt > 1) ? __dp4a(w5, a1.y, __dp4a(w4, a1.x, 0)) : 0;
                                            dec_g_k(uc0, 3u, kp, w4, w5);
                                            udh0 = __dp4a(w5, a0.w, __dp4a(w4, a0.z, udh0));
                                            if (r_cnt > 1) udh1 = __dp4a(w5, a1.w, __dp4a(w4, a1.z, udh1));
                                            const unsigned ud = ((b + mu.superblock_phase) >> 3u) - (sbf_pack >> 16u);
                                            const uint32_t usbr = (ud == 0u) ? (u_s01 & 0xffffu) : ((ud == 1u) ? (u_s01 >> 16u) : u_s2);
                                            const float ud_f = __half2float(__ushort_as_half(static_cast<uint16_t>(usbr)));
                                            DecodedVerifierBlockScale uws{};
                                            uws.s_lo = verifierIq2SafeScaleF32(ud_f, extractTopBits4(uc0.y) & 15u);
                                            ua0 = __fadd_rn(ua0, evalReducedTermsPreDecoded<15>(udl0, udh0, s0, uws, 0, 0, 0, 0));
                                            if (r_cnt > 1)
                                                ua1 = __fadd_rn(ua1, evalReducedTermsPreDecoded<15>(udl1, udh1, s1, uws, 0, 0, 0, 0));
                                        }
                                    }
                                    gc0 = gc1; gc1 = gn;
                                    uc0 = uc1; uc1 = un;
                                }
                            }
                            const unsigned p_loc = p_start + pi;
                            sh.ldm_iq2.dp_part[0][p_loc][0][lane] = ga0;
                            sh.ldm_iq2.dp_part[1][p_loc][0][lane] = ua0;
                            if (r_cnt > 1)
                            {
                                sh.ldm_iq2.dp_part[0][p_loc][1][lane] = ga1;
                                sh.ldm_iq2.dp_part[1][p_loc][1][lane] = ua1;
                            }
                        }
                        }
                    }
                    else
                    {
                        for (unsigned pi = 0u; pi < p_cnt; ++pi)
                        {
                            const unsigned p_loc = p_start + pi;
                            sh.ldm_iq2.dp_part[0][p_loc][0][lane] = 0.0f;
                            sh.ldm_iq2.dp_part[1][p_loc][0][lane] = 0.0f;
                            if (r_cnt > 1)
                            {
                                sh.ldm_iq2.dp_part[0][p_loc][1][lane] = 0.0f;
                                sh.ldm_iq2.dp_part[1][p_loc][1][lane] = 0.0f;
                            }
                        }
                    }
                }
                __syncthreads();
                if (static_cast<int>(warp) < r_cnt && valid_col)
                {
#pragma unroll
                    for (unsigned po = 0u; po < 16u; ++po)
                    {
                        if (po < chunk16)
                        {
                            g_out = __fadd_rn(g_out, sh.ldm_iq2.dp_part[0][po][warp][lane]);
                            u_out = __fadd_rn(u_out, sh.ldm_iq2.dp_part[1][po][warp][lane]);
                        }
                    }
                }
                if (p_chunk + 16u < kb)
                    __syncthreads();
            }
            return;
        }

        // Low-register r_cnt == 3, 4 path: sequential side 0 (Gate) then side 1 (Up)
        // with continuous 2-ahead ldGlobalCsU2 + __ldg(sign7) (-16 peak regs vs dual live payloads/accs; L1-hot acts!).
        auto sr_of = [&](unsigned ri) __attribute__((always_inline)) -> unsigned { return (read_sr_pack() >> (8u * ri)) & 0xffu; };
#pragma unroll 1
        for (unsigned p_chunk = 0u; p_chunk < kb; p_chunk += 16u)
        {
            const unsigned chunk16 = min(16u, kb - p_chunk);
            const unsigned p_start = warp * 2u;
            if (p_start < chunk16)
            {
                const unsigned p_cnt = min(2u, chunk16 - p_start);
                const unsigned b_start = (p_chunk + p_start) * 5u;
                const unsigned b_end = min(blocks, b_start + p_cnt * 5u);
                if (valid_col && b_start < b_end)
                {
#pragma unroll 1
                    for (unsigned side = 0u; side < 2u; ++side)
                    {
                        const auto *wp = reinterpret_cast<const uint2 *>((side == 0u) ? wg.payload : wu.payload) + col;
                        const auto *sec16 = static_cast<const uint16_t *>((side == 0u) ? mg.secondary : mu.secondary) + col;
                        const unsigned sb_phase = (side == 0u) ? mg.superblock_phase : mu.superblock_phase;
                        uint2 c0 = ldGlobalCsU2(wp + static_cast<std::size_t>(b_start) * n);
                        uint2 c1 = (b_start + 1u < b_end) ? ldGlobalCsU2(wp + static_cast<std::size_t>(b_start + 1u) * n) : make_uint2(0u, 0u);
#pragma unroll 1
                        for (unsigned pi = 0u; pi < p_cnt; ++pi)
                        {
                            const unsigned b0 = b_start + pi * 5u;
                            const unsigned b1 = min(b_end, b0 + 5u);
                            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                            if (b0 < b1)
                            {
#pragma unroll 1
                                for (unsigned b = b0; b < b1; ++b)
                                {
                                    uint2 cn = (b + 2u < b_end) ? ldGlobalCsU2(wp + static_cast<std::size_t>(b + 2u) * n) : make_uint2(0u, 0u);
                                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                                    {
                                        int32_t w0, w1;
                                        dec_g(c0, 0u, w0, w1);
                                        auto dl0 = [&](unsigned ri) __attribute__((always_inline)) -> int32_t {
                                            const int2 al = __ldg(reinterpret_cast<const int2 *>(act_codes + static_cast<std::size_t>(sr_of(ri)) * K + b * 32u));
                                            return __dp4a(w1, al.y, __dp4a(w0, al.x, 0));
                                        };
                                        d0 = dl0(0u); d1 = dl0(1u); d2 = dl0(2u);
                                        if (r_cnt > 3) d3 = dl0(3u);
                                        dec_g(c0, 1u, w0, w1);
                                        auto dl1 = [&](unsigned ri, int32_t cur) __attribute__((always_inline)) -> int32_t {
                                            const int2 al = __ldg(reinterpret_cast<const int2 *>(act_codes + static_cast<std::size_t>(sr_of(ri)) * K + b * 32u) + 1);
                                            return __dp4a(w1, al.y, __dp4a(w0, al.x, cur));
                                        };
                                        d0 = dl1(0u, d0); d1 = dl1(1u, d1); d2 = dl1(2u, d2);
                                        if (r_cnt > 3) d3 = dl1(3u, d3);
                                    }
                                    {
                                        int32_t w4, w5, w6, w7;
                                        dec_g(c0, 2u, w4, w5); dec_g(c0, 3u, w6, w7);
                                        const uint32_t sbr = __ldg(sec16 + static_cast<std::size_t>((b + sb_phase) >> 3u) * n);
                                        const auto m = sb::decodeSuperblockMetadata<15>(extractTopBits4(c0.y), sbr);
                                        const auto ws = decodeBlockScaleOnce<15>(m.primary, m.secondary, m.emin, 0u);
                                        auto fr = [&](unsigned ri, int32_t dl_v, float &ac) __attribute__((always_inline)) {
                                            const unsigned sr = sr_of(ri);
                                            const int4 ah = __ldg(reinterpret_cast<const int4 *>(act_codes + static_cast<std::size_t>(sr) * K + b * 32u) + 1);
                                            const int32_t dh = __dp4a(w7, ah.w, __dp4a(w6, ah.z, __dp4a(w5, ah.y, __dp4a(w4, ah.x, 0))));
                                            ac = __fadd_rn(ac, evalReducedTermsPreDecoded<15>(dl_v, dh, __ldg(act_scales + static_cast<std::size_t>(sr) * blocks + b), ws, 0, 0, 0, 0));
                                        };
                                        fr(0u, d0, a0); fr(1u, d1, a1); fr(2u, d2, a2);
                                        if (r_cnt > 3) fr(3u, d3, a3);
                                    }
                                    c0 = c1; c1 = cn;
                                }
                            }
                            const unsigned p_loc = p_start + pi;
                            sh.ldm_iq2.dp_part[side][p_loc][0][lane] = a0;
                            sh.ldm_iq2.dp_part[side][p_loc][1][lane] = a1;
                            sh.ldm_iq2.dp_part[side][p_loc][2][lane] = a2;
                            if (r_cnt > 3) sh.ldm_iq2.dp_part[side][p_loc][3][lane] = a3;
                        }
                    }
                }
                else
                {
                    for (unsigned pi = 0u; pi < p_cnt; ++pi)
                    {
                        const unsigned p_loc = p_start + pi;
                        sh.ldm_iq2.dp_part[0][p_loc][0][lane] = 0.0f; sh.ldm_iq2.dp_part[1][p_loc][0][lane] = 0.0f;
                        sh.ldm_iq2.dp_part[0][p_loc][1][lane] = 0.0f; sh.ldm_iq2.dp_part[1][p_loc][1][lane] = 0.0f;
                        sh.ldm_iq2.dp_part[0][p_loc][2][lane] = 0.0f; sh.ldm_iq2.dp_part[1][p_loc][2][lane] = 0.0f;
                        if (r_cnt > 3) { sh.ldm_iq2.dp_part[0][p_loc][3][lane] = 0.0f; sh.ldm_iq2.dp_part[1][p_loc][3][lane] = 0.0f; }
                    }
                }
            }
            __syncthreads();
            if (static_cast<int>(warp) < r_cnt && valid_col)
            {
#pragma unroll
                for (unsigned po = 0u; po < 16u; ++po)
                {
                    if (po < chunk16)
                    {
                        g_out = __fadd_rn(g_out, sh.ldm_iq2.dp_part[0][po][warp][lane]);
                        u_out = __fadd_rn(u_out, sh.ldm_iq2.dp_part[1][po][warp][lane]);
                    }
                }
            }
            if (p_chunk + 16u < kb)
                __syncthreads();
        }
    }

    /**
     * @brief Continuous 2-partition/warp (`10` contiguous K32 blocks/warp) 8-warp/tile 9-byte/col
     *        IQ2_XS (14) / IQ2_S (13) Dual Gate+Up DP4A (`1 <= r_cnt <= 4`, 0-ULP exact, 0B spills).
     */
    template <uint8_t CB>
    __device__ __forceinline__ void verifierIq2NineByteDualGateUpDp4a32(
        const DeviceNativeQuantisedMatrixDesc &wg,
        const DeviceNativeQuantisedMatrixDesc &wu,
        unsigned kb,
        unsigned bps,
        unsigned col_base32,
        int r_cnt,
        const std::int32_t *__restrict__ packed_rows,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        VerifierProjectShared &sh,
        float &g_out,
        float &u_out,
        uint32_t unsafe_saddr = 0xffffffffu)
    {
        static_assert(CB == 13u || CB == 14u);
        namespace sb = ::llaminar2::native_quantised_superblock;
        using namespace ::llaminar2::native_quantised_scale;
        const unsigned tf = verifierReadTidFresh();
        const unsigned warp = tf >> 5;
        const unsigned lane = tf & 31u;
        const unsigned n = static_cast<unsigned>(wg.n);
        const unsigned blocks = static_cast<unsigned>(wg.blocks_per_row);
        const unsigned K = blocks * 32u;
        const unsigned col = col_base32 + lane;
        const bool valid_col = (col < n);
        const unsigned sh_b = (col & 3u) << 3u;
        const auto mg = metadataPlanes(wg);
        const auto mu = metadataPlanes(wu);
        const uint32_t kPos = verifierLoadImmReg<0x002b1908u>();
        constexpr uint32_t kNeg = 0x00d5e7f8u;

        auto dec_g_k = [&](uint32_t iw, uint32_t sw, uint32_t hi, unsigned g, uint32_t kp, int32_t &lo, int32_t &hi_o) __attribute__((always_inline)) {
            uint32_t idx = (iw >> (8u * g)) & 0xffu;
            uint32_t sel;
            if constexpr (CB == 13u)
            {
                idx |= ((hi >> (2u * g)) & 3u) << 8u;
                sel = sh.ldm_iq2.lut_s[idx] |
                    __ldg(verifier_iq2_sign8_selectors.words + ((sw >> (8u * g)) & 0xffu));
            }
            else
            {
                idx |= ((hi >> g) & 1u) << 8u;
                sel = sh.ldm_iq2.lut_xs[idx] |
                    __ldg(verifier_iq2_sign7_selectors.words + ((sw >> (8u * g)) & 0x7fu));
            }
            lo   = verifierPrmtRaw(kp, kNeg, sel);
            hi_o = verifierPrmtRaw(kp, kNeg, sel >> 16u);
        };
        auto dec_g = [&](uint32_t iw, uint32_t sw, uint32_t hi, unsigned g, int32_t &lo, int32_t &hi_o) __attribute__((always_inline)) {
            dec_g_k(iw, sw, hi, g, kPos, lo, hi_o);
        };
        auto issue9 = [&](const uint8_t *pay_base, const void *prim_base,
                          unsigned b, uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &c13) __attribute__((always_inline)) {
            const std::size_t e = static_cast<std::size_t>(b) * n + col;
            const auto *words = reinterpret_cast<const uint32_t *>(pay_base + e * 9u - (col & 3u));
            r0 = ldGlobalCsU32(words);
            r1 = ldGlobalCsU32(words + 1);
            r2 = ldGlobalCsU32(words + 2);
            if constexpr (CB == 13u)
                c13 = ldGlobalCsU8(reinterpret_cast<const uint8_t *>(prim_base) + e);
            else
                c13 = 0u;
        };

        g_out = 0.0f;
        u_out = 0.0f;
        if (kb == 0u)
            return;

        if (r_cnt <= 2 && bps <= 8u)
        {
            const unsigned sr0 = static_cast<unsigned>(__ldg(packed_rows + 0) >> 8);
            const unsigned sr1 = (r_cnt > 1) ? static_cast<unsigned>(__ldg(packed_rows + 1) >> 8) : 0u;

            // Interleaved 1-ahead dual Gate/Up with fast 0-ULP non-NaN scale decode & raw prmt (0 extra ptr regs!).
            auto eval_side2 = [&](uint32_t iw, uint32_t sw, uint32_t hwp, uint32_t kp,
                                  unsigned b, unsigned phase, unsigned sbf_s, uint32_t s01_s, uint32_t s2_s,
                                  float &ac0, float &ac1) __attribute__((always_inline)) {
                const uint32_t hlo = hwp & 0xffu;
                int32_t dl0, dl1 = 0;
                {
                    int32_t w0, w1, w2, w3;
                    dec_g_k(iw, sw, hlo, 0u, kp, w0, w1); dec_g_k(iw, sw, hlo, 1u, kp, w2, w3);
                    const int4 a0 = __ldg(reinterpret_cast<const int4 *>(act_codes + static_cast<std::size_t>(sr0) * K + b * 32u));
                    dl0 = __dp4a(w3, a0.w, __dp4a(w2, a0.z, __dp4a(w1, a0.y, __dp4a(w0, a0.x, 0))));
                    if (r_cnt > 1)
                    {
                        const int4 a1 = __ldg(reinterpret_cast<const int4 *>(act_codes + static_cast<std::size_t>(sr1) * K + b * 32u));
                        dl1 = __dp4a(w3, a1.w, __dp4a(w2, a1.z, __dp4a(w1, a1.y, __dp4a(w0, a1.x, 0))));
                    }
                }
                {
                    int32_t w4, w5, w6, w7;
                    dec_g_k(iw, sw, hlo, 2u, kp, w4, w5); dec_g_k(iw, sw, hlo, 3u, kp, w6, w7);
                    const unsigned sd = ((b + phase) >> 3u) - sbf_s;
                    const uint32_t sbr = (sd == 0u) ? (s01_s & 0xffffu) : ((sd == 1u) ? (s01_s >> 16u) : s2_s);
                    DecodedVerifierBlockScale ws{};
                    if constexpr (CB == 14u)
                    {
                        const uint32_t code = extractTopBits4(sw) | ((hlo >> 4u) << 4u);
                        const float df = __half2float(__ushort_as_half(static_cast<uint16_t>(sbr)));
                        ws.s_lo = verifierIq2SafeScaleF32(df, code & 15u);
                        ws.s_hi = verifierIq2SafeScaleF32(df, (code >> 4) & 15u);
                    }
                    else
                    {
                        const auto m = sb::decodeSuperblockMetadata<13>(hwp >> 8u, sbr);
                        ws = decodeBlockScaleOnce<13>(m.primary, m.secondary, m.emin, 0u);
                    }
                    const int4 a0 = __ldg(reinterpret_cast<const int4 *>(act_codes + static_cast<std::size_t>(sr0) * K + b * 32u) + 1);
                    const float s0 = __ldg(act_scales + static_cast<std::size_t>(sr0) * blocks + b);
                    const int32_t dh0 = __dp4a(w7, a0.w, __dp4a(w6, a0.z, __dp4a(w5, a0.y, __dp4a(w4, a0.x, 0))));
                    ac0 = __fadd_rn(ac0, evalReducedTermsPreDecoded<CB>(dl0, dh0, s0, ws, 0, 0, 0, 0));
                    if (r_cnt > 1)
                    {
                        const int4 a1 = __ldg(reinterpret_cast<const int4 *>(act_codes + static_cast<std::size_t>(sr1) * K + b * 32u) + 1);
                        const float s1 = __ldg(act_scales + static_cast<std::size_t>(sr1) * blocks + b);
                        const int32_t dh1 = __dp4a(w7, a1.w, __dp4a(w6, a1.z, __dp4a(w5, a1.y, __dp4a(w4, a1.x, 0))));
                        ac1 = __fadd_rn(ac1, evalReducedTermsPreDecoded<CB>(dl1, dh1, s1, ws, 0, 0, 0, 0));
                    }
                }
            };

#pragma unroll 1
            for (unsigned p_chunk = 0u; p_chunk < kb; p_chunk += 16u)
            {
                const unsigned chunk16 = min(16u, kb - p_chunk);
                const unsigned p_start = warp * 2u;
                if (p_start < chunk16)
                {
                    const unsigned p_cnt = min(2u, chunk16 - p_start);
                    const unsigned b_start = (p_chunk + p_start) * bps;
                    const unsigned b_end = min(blocks, b_start + p_cnt * bps);
                    if (valid_col && b_start < b_end)
                    {
                        uint32_t gr0 = 0u, gr1 = 0u, gr2 = 0u, gc = 0u;
                        uint32_t ur0 = 0u, ur1 = 0u, ur2 = 0u, uc = 0u;
                        issue9(wg.payload, mg.primary, b_start, gr0, gr1, gr2, gc);
                        issue9(wu.payload, mu.primary, b_start, ur0, ur1, ur2, uc);
                        // Preload all <= 3 16-bit FP16 superblocks spanning b_start..b_end-1 (bps <= 8 -> <= 16 blocks)
                        // ONCE via ld.global.cs.u16 alongside initial Gate/Up issue9!
                        const auto *g_sec16 = static_cast<const uint16_t *>(mg.secondary) + col;
                        const auto *u_sec16 = static_cast<const uint16_t *>(mu.secondary) + col;
                        const unsigned g_sbf = (b_start + mg.superblock_phase) >> 3u;
                        const unsigned g_sbl = (b_end - 1u + mg.superblock_phase) >> 3u;
                        const unsigned u_sbf = (b_start + mu.superblock_phase) >> 3u;
                        const unsigned u_sbl = (b_end - 1u + mu.superblock_phase) >> 3u;
                        const uint32_t sbf_pack = (g_sbf & 0xffffu) | ((u_sbf & 0xffffu) << 16u);
                        const uint32_t g_sr0 = ldGlobalCsU16(g_sec16 + static_cast<std::size_t>(g_sbf) * n);
                        const uint32_t g_sr1 = (g_sbl > g_sbf)
                            ? ldGlobalCsU16(g_sec16 + static_cast<std::size_t>(g_sbf + 1u) * n) : g_sr0;
                        const uint32_t g_s2 = (g_sbl > g_sbf + 1u)
                            ? ldGlobalCsU16(g_sec16 + static_cast<std::size_t>(g_sbf + 2u) * n) : g_sr1;
                        const uint32_t g_s01 = g_sr0 | (g_sr1 << 16u);
                        const uint32_t u_sr0 = ldGlobalCsU16(u_sec16 + static_cast<std::size_t>(u_sbf) * n);
                        const uint32_t u_sr1 = (u_sbl > u_sbf)
                            ? ldGlobalCsU16(u_sec16 + static_cast<std::size_t>(u_sbf + 1u) * n) : u_sr0;
                        const uint32_t u_s2 = (u_sbl > u_sbf + 1u)
                            ? ldGlobalCsU16(u_sec16 + static_cast<std::size_t>(u_sbf + 2u) * n) : u_sr1;
                        if constexpr (CB == 14u)
                        {
                            if (unsafe_saddr != 0xffffffffu &&
                                !(verifierIq2SbIsSafe(g_sr0) && verifierIq2SbIsSafe(g_sr1) && verifierIq2SbIsSafe(g_s2) &&
                                  verifierIq2SbIsSafe(u_sr0) && verifierIq2SbIsSafe(u_sr1) && verifierIq2SbIsSafe(u_s2)))
                            {
                                asm volatile("{ .reg .u32 _tmp; atom.shared.exch.b32 _tmp, [%0], 2; }" :: "r"(unsafe_saddr) : "memory");
                            }
                        }
                        const uint32_t u_s01 = u_sr0 | (u_sr1 << 16u);
#pragma unroll 1
                        for (unsigned pi = 0u; pi < p_cnt; ++pi)
                        {
                            const unsigned b0 = b_start + pi * bps;
                            const unsigned b1 = min(b_end, b0 + bps);
                            float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
                            if (b0 < b1)
                            {
#pragma unroll 1
                                for (unsigned b = b0; b < b1; ++b)
                                {
                                    const uint32_t kp = verifierLoadImmLocal<0x002b1908u>();
                                    {
                                        const uint32_t gi = __funnelshift_r(gr0, gr1, sh_b);
                                        const uint32_t gh = ((gr1 >> sh_b) & 0xffu) | ((CB == 13u) ? (gc << 8u) : 0u);
                                        const uint32_t gs = __funnelshift_rc(gr1, gr2, sh_b + 8u);
                                        if (b + 1u < b_end) issue9(wg.payload, mg.primary, b + 1u, gr0, gr1, gr2, gc);
                                        eval_side2(gi, gs, gh, kp, b, mg.superblock_phase, sbf_pack & 0xffffu, g_s01, g_s2, ga0, ga1);
                                    }
                                    {
                                        const uint32_t ui = __funnelshift_r(ur0, ur1, sh_b);
                                        const uint32_t uh = ((ur1 >> sh_b) & 0xffu) | ((CB == 13u) ? (uc << 8u) : 0u);
                                        const uint32_t us = __funnelshift_rc(ur1, ur2, sh_b + 8u);
                                        if (b + 1u < b_end) issue9(wu.payload, mu.primary, b + 1u, ur0, ur1, ur2, uc);
                                        eval_side2(ui, us, uh, kp, b, mu.superblock_phase, sbf_pack >> 16u, u_s01, u_s2, ua0, ua1);
                                    }
                                }
                            }
                            const unsigned p_loc = p_start + pi;
                            sh.ldm_iq2.dp_part[0][p_loc][0][lane] = ga0;
                            sh.ldm_iq2.dp_part[1][p_loc][0][lane] = ua0;
                            if (r_cnt > 1)
                            {
                                sh.ldm_iq2.dp_part[0][p_loc][1][lane] = ga1;
                                sh.ldm_iq2.dp_part[1][p_loc][1][lane] = ua1;
                            }
                        }
                    }
                    else
                    {
                        for (unsigned pi = 0u; pi < p_cnt; ++pi)
                        {
                            const unsigned p_loc = p_start + pi;
                            sh.ldm_iq2.dp_part[0][p_loc][0][lane] = 0.0f;
                            sh.ldm_iq2.dp_part[1][p_loc][0][lane] = 0.0f;
                            if (r_cnt > 1)
                            {
                                sh.ldm_iq2.dp_part[0][p_loc][1][lane] = 0.0f;
                                sh.ldm_iq2.dp_part[1][p_loc][1][lane] = 0.0f;
                            }
                        }
                    }
                }
                __syncthreads();
                if (static_cast<int>(warp) < r_cnt && valid_col)
                {
#pragma unroll
                    for (unsigned po = 0u; po < 16u; ++po)
                    {
                        if (po < chunk16)
                        {
                            g_out = __fadd_rn(g_out, sh.ldm_iq2.dp_part[0][po][warp][lane]);
                            u_out = __fadd_rn(u_out, sh.ldm_iq2.dp_part[1][po][warp][lane]);
                        }
                    }
                }
                if (p_chunk + 16u < kb)
                    __syncthreads();
            }
            return;
        }

        // Low-register r_cnt == 3, 4 (or bps > 8) path: sequential side 0 (Gate) then side 1 (Up)
        // with continuous 1-ahead issue9 (-18 peak regs vs dual live descriptors/payloads/accs; L1-hot acts!).
        uint32_t sr_pack = static_cast<unsigned>(__ldg(packed_rows + 0) >> 8) & 0xffu;
        if (r_cnt > 1) sr_pack |= (static_cast<unsigned>(__ldg(packed_rows + 1) >> 8) & 0xffu) << 8u;
        if (r_cnt > 2) sr_pack |= (static_cast<unsigned>(__ldg(packed_rows + 2) >> 8) & 0xffu) << 16u;
        if (r_cnt > 3) sr_pack |= (static_cast<unsigned>(__ldg(packed_rows + 3) >> 8) & 0xffu) << 24u;
        auto sr_of = [&](unsigned ri) __attribute__((always_inline)) -> unsigned { return (sr_pack >> (8u * ri)) & 0xffu; };
#pragma unroll 1
        for (unsigned p_chunk = 0u; p_chunk < kb; p_chunk += 16u)
        {
            const unsigned chunk16 = min(16u, kb - p_chunk);
            const unsigned p_start = warp * 2u;
            if (p_start < chunk16)
            {
                const unsigned p_cnt = min(2u, chunk16 - p_start);
                const unsigned b_start = (p_chunk + p_start) * bps;
                const unsigned b_end = min(blocks, b_start + p_cnt * bps);
                if (valid_col && b_start < b_end)
                {
#pragma unroll 1
                    for (unsigned side = 0u; side < 2u; ++side)
                    {
                        const uint8_t *pay_base = (side == 0u) ? wg.payload : wu.payload;
                        const void *prim_base = (side == 0u) ? mg.primary : mu.primary;
                        const auto *sec16 = static_cast<const uint16_t *>((side == 0u) ? mg.secondary : mu.secondary) + col;
                        const unsigned sb_phase = (side == 0u) ? mg.superblock_phase : mu.superblock_phase;
                        uint32_t r0 = 0u, r1 = 0u, r2 = 0u, c13 = 0u;
                        issue9(pay_base, prim_base, b_start, r0, r1, r2, c13);
                        const unsigned sbf = (b_start + sb_phase) >> 3u;
                        const unsigned sbl = (b_end - 1u + sb_phase) >> 3u;
                        const uint32_t sr0_w = ldGlobalCsU16(sec16 + static_cast<std::size_t>(sbf) * n);
                        const uint32_t sr1_w = (sbl > sbf) ? ldGlobalCsU16(sec16 + static_cast<std::size_t>(sbf + 1u) * n) : sr0_w;
                        const uint32_t s_r2 = (sbl > sbf + 1u) ? ldGlobalCsU16(sec16 + static_cast<std::size_t>(sbf + 2u) * n) : sr1_w;
                        const uint32_t s_01 = sr0_w | (sr1_w << 16u);
#pragma unroll 1
                        for (unsigned pi = 0u; pi < p_cnt; ++pi)
                        {
                            const unsigned b0 = b_start + pi * bps;
                            const unsigned b1 = min(b_end, b0 + bps);
                            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                            if (b0 < b1)
                            {
#pragma unroll 1
                                for (unsigned b = b0; b < b1; ++b)
                                {
                                    const uint32_t iw = __funnelshift_r(r0, r1, sh_b);
                                    const uint32_t hwp = ((r1 >> sh_b) & 0xffu) | ((CB == 13u) ? (c13 << 8u) : 0u);
                                    const uint32_t sw = __funnelshift_rc(r1, r2, sh_b + 8u);
                                    if (b + 1u < b_end) issue9(pay_base, prim_base, b + 1u, r0, r1, r2, c13);
                                    const uint32_t hlo = hwp & 0xffu;
                                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                                    {
                                        int32_t w0, w1, w2, w3;
                                        dec_g(iw, sw, hlo, 0u, w0, w1); dec_g(iw, sw, hlo, 1u, w2, w3);
                                        auto dl = [&](unsigned ri) __attribute__((always_inline)) -> int32_t {
                                            const int4 ax = __ldg(reinterpret_cast<const int4 *>(act_codes + static_cast<std::size_t>(sr_of(ri)) * K + b * 32u));
                                            return __dp4a(w3, ax.w, __dp4a(w2, ax.z, __dp4a(w1, ax.y, __dp4a(w0, ax.x, 0))));
                                        };
                                        d0 = dl(0u);
                                        if (r_cnt > 1) d1 = dl(1u);
                                        if (r_cnt > 2) d2 = dl(2u);
                                        if (r_cnt > 3) d3 = dl(3u);
                                    }
                                    {
                                        int32_t w4, w5, w6, w7;
                                        dec_g(iw, sw, hlo, 2u, w4, w5); dec_g(iw, sw, hlo, 3u, w6, w7);
                                        const unsigned csb = (b + sb_phase) >> 3u;
                                        const unsigned sd = csb - sbf;
                                        const uint32_t sbr = (sd == 0u) ? (s_01 & 0xffffu)
                                            : ((sd == 1u) ? (s_01 >> 16u)
                                            : ((sd == 2u) ? s_r2 : ldGlobalCsU16(sec16 + static_cast<std::size_t>(csb) * n)));
                                        const uint32_t code = (CB == 13u) ? (hwp >> 8u) : (extractTopBits4(sw) | ((hlo >> 4u) << 4u));
                                        const auto m = sb::decodeSuperblockMetadata<CB>(code, sbr);
                                        const auto ws = decodeBlockScaleOnce<CB>(m.primary, m.secondary, m.emin, 0u);
                                        auto fr = [&](unsigned ri, int32_t dl_v, float &ac) __attribute__((always_inline)) {
                                            const unsigned sr = sr_of(ri);
                                            const int4 ax = __ldg(reinterpret_cast<const int4 *>(act_codes + static_cast<std::size_t>(sr) * K + b * 32u) + 1);
                                            const int32_t dh = __dp4a(w7, ax.w, __dp4a(w6, ax.z, __dp4a(w5, ax.y, __dp4a(w4, ax.x, 0))));
                                            ac = __fadd_rn(ac, evalReducedTermsPreDecoded<CB>(dl_v, dh, __ldg(act_scales + static_cast<std::size_t>(sr) * blocks + b), ws, 0, 0, 0, 0));
                                        };
                                        fr(0u, d0, a0);
                                        if (r_cnt > 1) fr(1u, d1, a1);
                                        if (r_cnt > 2) fr(2u, d2, a2);
                                        if (r_cnt > 3) fr(3u, d3, a3);
                                    }
                                }
                            }
                            const unsigned p_loc = p_start + pi;
                            sh.ldm_iq2.dp_part[side][p_loc][0][lane] = a0;
                            if (r_cnt > 1) sh.ldm_iq2.dp_part[side][p_loc][1][lane] = a1;
                            if (r_cnt > 2) sh.ldm_iq2.dp_part[side][p_loc][2][lane] = a2;
                            if (r_cnt > 3) sh.ldm_iq2.dp_part[side][p_loc][3][lane] = a3;
                        }
                    }
                }
                else
                {
                    for (unsigned pi = 0u; pi < p_cnt; ++pi)
                    {
                        const unsigned p_loc = p_start + pi;
                        sh.ldm_iq2.dp_part[0][p_loc][0][lane] = 0.0f; sh.ldm_iq2.dp_part[1][p_loc][0][lane] = 0.0f;
                        if (r_cnt > 1) { sh.ldm_iq2.dp_part[0][p_loc][1][lane] = 0.0f; sh.ldm_iq2.dp_part[1][p_loc][1][lane] = 0.0f; }
                        if (r_cnt > 2) { sh.ldm_iq2.dp_part[0][p_loc][2][lane] = 0.0f; sh.ldm_iq2.dp_part[1][p_loc][2][lane] = 0.0f; }
                        if (r_cnt > 3) { sh.ldm_iq2.dp_part[0][p_loc][3][lane] = 0.0f; sh.ldm_iq2.dp_part[1][p_loc][3][lane] = 0.0f; }
                    }
                }
            }
            __syncthreads();
            if (static_cast<int>(warp) < r_cnt && valid_col)
            {
#pragma unroll
                for (unsigned po = 0u; po < 16u; ++po)
                {
                    if (po < chunk16)
                    {
                        g_out = __fadd_rn(g_out, sh.ldm_iq2.dp_part[0][po][warp][lane]);
                        u_out = __fadd_rn(u_out, sh.ldm_iq2.dp_part[1][po][warp][lane]);
                    }
                }
            }
            if (p_chunk + 16u < kb)
                __syncthreads();
        }
    }

    /**
     * @brief Col-owned 16-col/CTA fused Q2_0 (CB=26) Routed Down + SMEM deterministic RouteFold (0 `grid.sync()`!).
     *
     * Eliminates: (1) P3b->P4 `grid.sync()` (`syncs: 9 -> 8`), (2) `1.64 MB` global write + read of `route_partials`,
     * (3) per-task global `atomicAdd` & `10-18` CTA barriers, and (4) cross-CTA skew (every CTA processes the exact
     * same `n_act` experts over its own coalesced 16-col = 128 B payload / 32 B scale slice via 16 half-warps stealing
     * from a 1-cycle SMEM `atomicAdd`). Uses pure scalar accumulators (`0B` stack frame!) and exact ascending
     * `b = 0..blocks-1` and `slot = 0..top_k-1` `__fadd_rn` order (strict 0-ULP!).
     */
    template <typename GetDownDescFn>
    __device__ __forceinline__ void verifierColOwnedQ20DownSlice16(
        const volatile int *col_base_smem,
        const volatile int *n_act_smem,
        const volatile int *live_rows_smem,
        int top_k,
        int inter_dim,
        const std::int32_t *__restrict__ active_experts,
        const std::uint32_t *__restrict__ expert_counts,
        const std::uint32_t *__restrict__ expert_offsets,
        const std::int32_t *__restrict__ packed_src,
        GetDownDescFn get_down_desc,
        bool need_zero_partials,
        bool is_sorted_desc,
        const int8_t *__restrict__ rt_q8_c,
        const float *__restrict__ rt_q8_s,
        const std::int16_t *__restrict__ rt_q8_asum,
        VerifierProjectShared &sh)
    {
        const unsigned tid = verifierReadTidFresh();
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const unsigned hw_id = tid >> 4;   // 0..15 half-warps
        const unsigned c16 = tid & 15u;    // 0..15 (16*8B=128B exact line, 16*2B=32B exact sector!)
        const unsigned lane_b = lane >> 4; // 0 = even block b0, 1 = odd block b0+1 (32 lanes = K=64!)

        if (tid == 0u)
            sh.q20_fold.next_ae = 8u;
        if (need_zero_partials && static_cast<int>(hw_id) < *live_rows_smem)
        {
            for (int sl = 0; sl < top_k; ++sl)
                sh.q20_fold.partials[hw_id][sl][c16] = 0.0f;
        }
        __syncthreads();

        // Phase A (full 32-lane warp): 2-block-at-a-time (K=64) Q2_0 bias-shifted `m16n8k32.u8.s8` IMMA
        // (`w = q - 1`, transposed 4x4 inner Q8 acts + precomputed `rt_q8_asum`, 0 `__byte_perm`!).
        unsigned ae = warp;
        bool enter_hw = false;
#pragma unroll 1
        while (static_cast<int>(ae) < *n_act_smem)
        {
            const std::int32_t eid = __ldg(active_experts + ae);
            const int rc = static_cast<int>(__ldg(expert_counts + eid));
            if (is_sorted_desc && rc <= 2)
            {
                enter_hw = true;
                break;
            }
            const unsigned st = __ldg(expert_offsets + eid);
            const DeviceNativeQuantisedMatrixDesc &w = get_down_desc(eid);
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const unsigned col_base = static_cast<unsigned>(*col_base_smem);
            const unsigned col = col_base + c16;
            if (col_base < n)
            {
                const auto *wp = reinterpret_cast<const uint2 *>(w.payload) + col;
                const auto *sp = static_cast<const uint16_t *>(w.scales) + col;
                const bool v_col = (col < n);
                const unsigned lane_row = lane >> 2;
                const unsigned kword = lane & 3u;
                const unsigned r_c0 = kword * 2u;
                const unsigned sh2 = kword * 2u;
                const bool has_hi = (rc > 8);
                const unsigned inter_w32 = static_cast<unsigned>(inter_dim) >> 2;
                const auto *act_w = reinterpret_cast<const uint32_t *>(rt_q8_c);
                const std::size_t ab_lo = static_cast<std::size_t>(
                    st + static_cast<unsigned>(min(static_cast<int>(lane_row), rc - 1))) * inter_w32 + kword;
                const std::size_t ab_hi = static_cast<std::size_t>(
                    st + static_cast<unsigned>(min(static_cast<int>(lane_row) + 8, rc - 1))) * inter_w32 + kword;
                const unsigned sc_lo_row = st + static_cast<unsigned>(min(static_cast<int>(lane), rc - 1));
                const unsigned sc_hi_row = st + static_cast<unsigned>(min(static_cast<int>(lane) + 8, rc - 1));
                float al[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float ah[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint2 v_cur = make_uint2(0u, 0u);
                uint16_t s_cur = 0u;
                if (v_col && lane_b < blocks)
                {
                    const std::size_t off = static_cast<std::size_t>(lane_b) * n;
                    v_cur = ldGlobalCsU2(wp + off);
                    s_cur = ldGlobalCsU16(sp + off);
                }
#pragma unroll 1
                for (unsigned b0 = 0u; b0 < blocks; b0 += 2u)
                {
                    uint2 v_nxt = make_uint2(0u, 0u);
                    uint16_t s_nxt = 0u;
                    const unsigned bn = b0 + 2u + lane_b;
                    if (v_col && bn < blocks)
                    {
                        const std::size_t off = static_cast<std::size_t>(bn) * n;
                        v_nxt = ldGlobalCsU2(wp + off);
                        s_nxt = ldGlobalCsU16(sp + off);
                    }
                    const float my_ws = v_col ? __half2float(__ushort_as_half(s_cur)) : 0.0f;
                    auto run_blk = [&](unsigned off16, unsigned bk) __attribute__((always_inline)) {
                        const uint32_t vx0 = __shfl_sync(0xffffffffu, v_cur.x, off16 + lane_row);
                        const uint32_t vy0 = __shfl_sync(0xffffffffu, v_cur.y, off16 + lane_row);
                        const uint32_t vx1 = __shfl_sync(0xffffffffu, v_cur.x, off16 + lane_row + 8u);
                        const uint32_t vy1 = __shfl_sync(0xffffffffu, v_cur.y, off16 + lane_row + 8u);
                        const float ws0 = __shfl_sync(0xffffffffu, my_ws, off16 + lane_row);
                        const float ws1 = __shfl_sync(0xffffffffu, my_ws, off16 + lane_row + 8u);
                        const uint32_t wa[4] = {
                            (vx0 >> sh2) & 0x03030303u,
                            (vx1 >> sh2) & 0x03030303u,
                            (vy0 >> sh2) & 0x03030303u,
                            (vy1 >> sh2) & 0x03030303u
                        };
                        const uint32_t xbL[2] = {
                            __ldg(act_w + ab_lo + bk * 8u),
                            __ldg(act_w + ab_lo + bk * 8u + 4u)
                        };
                        const float my_scL = (lane < 8u)
                            ? __ldg(rt_q8_s + static_cast<std::size_t>(sc_lo_row) * blocks + bk) : 0.0f;
                        const int32_t my_smL = (lane < 8u)
                            ? -static_cast<int32_t>(__ldg(rt_q8_asum + static_cast<std::size_t>(sc_lo_row) * blocks + bk)) : 0;
                        const float sc0L = __shfl_sync(0xffffffffu, my_scL, r_c0);
                        const float sc1L = __shfl_sync(0xffffffffu, my_scL, r_c0 + 1u);
                        const int32_t sm0L = __shfl_sync(0xffffffffu, my_smL, r_c0);
                        const int32_t sm1L = __shfl_sync(0xffffffffu, my_smL, r_c0 + 1u);
                        int32_t dL[4] = {sm0L, sm1L, sm0L, sm1L};
                        mmaM16N8K32U8S8(dL, wa, xbL);
                        al[0] = __fadd_rn(al[0], device_native_quantised_contract::singleScaleBlock(dL[0], ws0, sc0L));
                        al[1] = __fadd_rn(al[1], device_native_quantised_contract::singleScaleBlock(dL[1], ws0, sc1L));
                        al[2] = __fadd_rn(al[2], device_native_quantised_contract::singleScaleBlock(dL[2], ws1, sc0L));
                        al[3] = __fadd_rn(al[3], device_native_quantised_contract::singleScaleBlock(dL[3], ws1, sc1L));
                        if (has_hi)
                        {
                            const uint32_t xbH[2] = {
                                __ldg(act_w + ab_hi + bk * 8u),
                                __ldg(act_w + ab_hi + bk * 8u + 4u)
                            };
                            const float my_scH = (lane < 8u)
                                ? __ldg(rt_q8_s + static_cast<std::size_t>(sc_hi_row) * blocks + bk) : 0.0f;
                            const int32_t my_smH = (lane < 8u)
                                ? -static_cast<int32_t>(__ldg(rt_q8_asum + static_cast<std::size_t>(sc_hi_row) * blocks + bk)) : 0;
                            const float sc0H = __shfl_sync(0xffffffffu, my_scH, r_c0);
                            const float sc1H = __shfl_sync(0xffffffffu, my_scH, r_c0 + 1u);
                            const int32_t sm0H = __shfl_sync(0xffffffffu, my_smH, r_c0);
                            const int32_t sm1H = __shfl_sync(0xffffffffu, my_smH, r_c0 + 1u);
                            int32_t dH[4] = {sm0H, sm1H, sm0H, sm1H};
                            mmaM16N8K32U8S8(dH, wa, xbH);
                            ah[0] = __fadd_rn(ah[0], device_native_quantised_contract::singleScaleBlock(dH[0], ws0, sc0H));
                            ah[1] = __fadd_rn(ah[1], device_native_quantised_contract::singleScaleBlock(dH[1], ws0, sc1H));
                            ah[2] = __fadd_rn(ah[2], device_native_quantised_contract::singleScaleBlock(dH[2], ws1, sc0H));
                            ah[3] = __fadd_rn(ah[3], device_native_quantised_contract::singleScaleBlock(dH[3], ws1, sc1H));
                        }
                    };
                    // Exact ascending block order (b0 then b0+1) for strict 0-ULP equivalence!
                    run_blk(0u, b0);
                    if (b0 + 1u < blocks)
                        run_blk(16u, b0 + 1u);
                    v_cur = v_nxt;
                    s_cur = s_nxt;
                }
                auto st_r = [&](unsigned ri, float v0, float v1) __attribute__((always_inline)) {
                    if (static_cast<int>(ri) < rc)
                    {
                        const std::int32_t pk = __ldg(packed_src + st + ri);
                        const int rr = pk >> 8;
                        const int sl = pk & 0xff;
                        if (col_base + lane_row < n)      sh.q20_fold.partials[rr][sl][lane_row]      = v0;
                        if (col_base + lane_row + 8u < n) sh.q20_fold.partials[rr][sl][lane_row + 8u] = v1;
                    }
                };
                st_r(r_c0,      al[0], al[2]);
                st_r(r_c0 + 1u, al[1], al[3]);
                if (has_hi)
                {
                    st_r(r_c0 + 8u, ah[0], ah[2]);
                    st_r(r_c0 + 9u, ah[1], ah[3]);
                }
            }
            unsigned na = 0u;
            if (lane == 0u) na = atomicAdd(&sh.q20_fold.next_ae, 1u);
            ae = __shfl_sync(0xffffffffu, na, 0);
        }

        // Phase B (independent 16 half-warps, ZERO barrier!): since is_sorted_desc guarantees every ae' > ae
        // has rc <= 2, half-warp 0 finishes `ae` and half-warp 1 immediately steals from the same counter!
        if (enter_hw)
        {
            const unsigned hmask = (lane < 16u) ? 0x0000ffffu : 0xffff0000u;
            const unsigned hroot = lane & 16u;
            unsigned ae_hw = ae;
            if (lane >= 16u)
            {
                unsigned na = 0u;
                if (c16 == 0u) na = atomicAdd(&sh.q20_fold.next_ae, 1u);
                ae_hw = __shfl_sync(0xffff0000u, na, 16);
            }
            const auto eval_us = [&](uint2 v, uint16_t s16, unsigned st_r, unsigned b, unsigned blocks_v,
                                     bool do2, float &a0, float &a1) __attribute__((always_inline)) {
                const uint32_t x0 = v.x & 0x03030303u;
                const uint32_t x1 = (v.x >> 2u) & 0x03030303u;
                const uint32_t x2 = (v.x >> 4u) & 0x03030303u;
                const uint32_t x3 = (v.x >> 6u) & 0x03030303u;
                const uint32_t y0 = v.y & 0x03030303u;
                const uint32_t y1 = (v.y >> 2u) & 0x03030303u;
                const uint32_t y2 = (v.y >> 4u) & 0x03030303u;
                const uint32_t y3 = (v.y >> 6u) & 0x03030303u;
                const float ws = __half2float(__ushort_as_half(s16));
                auto one = [&](unsigned ri, float acc) __attribute__((always_inline)) -> float {
                    const int4 *a4 = reinterpret_cast<const int4 *>(
                        rt_q8_c + static_cast<std::size_t>(ri) * static_cast<unsigned>(inter_dim) + b * 32u);
                    const int4 al_v = __ldg(a4);
                    const int4 ah_v = __ldg(a4 + 1);
                    const std::size_t bi = static_cast<std::size_t>(ri) * blocks_v + b;
                    int32_t d = -static_cast<int32_t>(__ldg(rt_q8_asum + bi));
                    d = verifierDp4aU8S8(x0, al_v.x, d);
                    d = verifierDp4aU8S8(x1, al_v.y, d);
                    d = verifierDp4aU8S8(x2, al_v.z, d);
                    d = verifierDp4aU8S8(x3, al_v.w, d);
                    d = verifierDp4aU8S8(y0, ah_v.x, d);
                    d = verifierDp4aU8S8(y1, ah_v.y, d);
                    d = verifierDp4aU8S8(y2, ah_v.z, d);
                    d = verifierDp4aU8S8(y3, ah_v.w, d);
                    return __fadd_rn(acc, device_native_quantised_contract::singleScaleBlock(d, ws, __ldg(rt_q8_s + bi)));
                };
                a0 = one(st_r, a0);
                if (do2) a1 = one(st_r + 1u, a1);
            };
#pragma unroll 1
            while (static_cast<int>(ae_hw) < *n_act_smem)
            {
                const std::int32_t eid = __ldg(active_experts + ae_hw);
                const int rc = static_cast<int>(__ldg(expert_counts + eid));
                const unsigned st = __ldg(expert_offsets + eid);
                const DeviceNativeQuantisedMatrixDesc &w = get_down_desc(eid);
                const unsigned n = static_cast<unsigned>(w.n);
                const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
                const unsigned col = static_cast<unsigned>(*col_base_smem) + c16;
                if (col < n)
                {
                    const auto *wp = reinterpret_cast<const uint2 *>(w.payload) + col;
                    const auto *sp = static_cast<const uint16_t *>(w.scales) + col;
                    float a0 = 0.0f, a1 = 0.0f;
                    if (blocks == 10u)
                    {
                        // 5-ahead rolling unrolled-10 burst + bias-shifted dp4a.u32.s32:
                        // saturates DRAM (~20 KB/SM in flight) while saving 15 GPRs vs v[10] (0B spills!).
                        uint2 v[5];
                        uint16_t sc[5];
#pragma unroll
                        for (unsigned b = 0u; b < 5u; ++b)
                        {
                            v[b] = ldGlobalCsU2(wp + static_cast<std::size_t>(b) * n);
                            sc[b] = ldGlobalCsU16(sp + static_cast<std::size_t>(b) * n);
                        }
                        const bool do2 = (rc > 1);
#pragma unroll
                        for (unsigned b = 0u; b < 5u; ++b)
                        {
                            eval_us(v[b], sc[b], st, b, 10u, do2, a0, a1);
                            v[b] = ldGlobalCsU2(wp + static_cast<std::size_t>(b + 5u) * n);
                            sc[b] = ldGlobalCsU16(sp + static_cast<std::size_t>(b + 5u) * n);
                        }
#pragma unroll
                        for (unsigned b = 0u; b < 5u; ++b)
                            eval_us(v[b], sc[b], st, b + 5u, 10u, do2, a0, a1);
                    }
                    else
                    {
                        uint2 v0 = make_uint2(0u, 0u), v1 = make_uint2(0u, 0u);
                        uint16_t s0 = 0u, s1 = 0u;
                        if (blocks > 0u) { v0 = ldGlobalCsU2(wp); s0 = ldGlobalCsU16(sp); }
                        if (blocks > 1u) { v1 = ldGlobalCsU2(wp + n); s1 = ldGlobalCsU16(sp + n); }
#pragma unroll 1
                        for (unsigned b = 0u; b < blocks; ++b)
                        {
                            uint2 vn = make_uint2(0u, 0u);
                            uint16_t sn = 0u;
                            if (b + 2u < blocks)
                            {
                                const std::size_t off = static_cast<std::size_t>(b + 2u) * n;
                                vn = ldGlobalCsU2(wp + off);
                                sn = ldGlobalCsU16(sp + off);
                            }
                            eval_us(v0, s0, st, b, blocks, rc > 1, a0, a1);
                            v0 = v1; s0 = s1; v1 = vn; s1 = sn;
                        }
                    }
                    const std::int32_t pk0 = __ldg(packed_src + st);
                    sh.q20_fold.partials[pk0 >> 8][pk0 & 0xff][c16] = a0;
                    if (rc > 1)
                    {
                        const std::int32_t pk1 = __ldg(packed_src + st + 1u);
                        sh.q20_fold.partials[pk1 >> 8][pk1 & 0xff][c16] = a1;
                    }
                }
                unsigned na = 0u;
                if (c16 == 0u) na = atomicAdd(&sh.q20_fold.next_ae, 1u);
                ae_hw = __shfl_sync(hmask, na, hroot);
            }
        }
        __syncthreads();
    }

    /**
     * @brief Compact single-copy all-32-lane coalesced `ldmatrix` + `mma.sync.m16n8k32.s8` 32-col IQ2 projection
     *        (`5 <= r_cnt <= 16`). Supports `IQ2_{XXS,XS,S}` (`AllowAll=true`) or `IQ2_S` (`AllowAll=false`) with
     *        warp-uniform `cb`, sequential low/high half decode (-4 live regs), and 1-ahead streaming payload pipe.
     */
    template <bool AllowAll>
    __device__ __forceinline__ void verifierIq2Tile32LdmTmmaDyn(
        const DeviceNativeQuantisedMatrixDesc &w,
        unsigned kb,
        unsigned bps,
        unsigned col_base32,
        int r_cnt,
        const std::int32_t *__restrict__ packed_rows,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        VerifierProjectShared &sh,
        float &o0,
        float &o1)
    {
        using namespace ::llaminar2::native_quantised_scale;
        const uint8_t cb = AllowAll ? w.codebook_id : 13u;

        const unsigned tf = verifierReadTidFresh();
        const unsigned warp = tf >> 5;
        const unsigned lane = tf & 31u;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned K = blocks * 32u;
        const unsigned col = col_base32 + lane;
        const bool valid_col = (col < n);
        const auto mp = metadataPlanes(w);
        const unsigned lane_row = lane >> 2;
        const unsigned r_c0 = (lane & 3u) * 2u;
        const bool has_hi = (r_cnt > 8);

        o0 = 0.0f;
        o1 = 0.0f;
#pragma unroll 1
        for (unsigned p_base = 0u; p_base < kb; p_base += 8u)
        {
            const unsigned chunk = min(8u, kb - p_base);
            const bool active_w = (warp < chunk);
            float alA[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float ahA[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float alB[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float ahB[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (active_w)
            {
                const unsigned b0 = (p_base + warp) * bps;
                const unsigned b1 = min(blocks, b0 + bps);
                const unsigned sb0 = (b0 + mp.superblock_phase) >> 3u;
                const uint32_t sbr0 = (valid_col && b0 < b1)
                    ? loadVerifierIq2SbDyn<AllowAll>(cb, mp.secondary, static_cast<std::size_t>(sb0) * n + col) : 0u;
                const uint32_t sbr1 = (valid_col && b0 < b1 && ((b1 - 1u + mp.superblock_phase) >> 3u) > sb0)
                    ? loadVerifierIq2SbDyn<AllowAll>(cb, mp.secondary, static_cast<std::size_t>(sb0 + 1u) * n + col) : sbr0;
                uint32_t rr0 = 0u, rr1 = 0u, rr2 = 0u, rc13 = 0u;
                if (valid_col && b0 < b1)
                    issueVerifierIq2RawCsDyn<AllowAll>(cb, w, mp, b0, col, n, rr0, rr1, rr2, rc13);
#pragma unroll 1
                for (unsigned b = b0; b < b1; ++b)
                {
                    if (static_cast<int>(lane) < r_cnt)
                    {
                        const unsigned sr = static_cast<unsigned>(__ldg(packed_rows + lane) >> 8);
                        const uint4 *a4 = reinterpret_cast<const uint4 *>(act_codes + static_cast<std::size_t>(sr) * K + b * 32u);
                        sh.ldm_iq2.s.a_u4[warp][lane][0u ^ (lane & 1u)] = __ldg(a4);
                        sh.ldm_iq2.s.a_u4[warp][lane][1u ^ (lane & 1u)] = __ldg(a4 + 1);
                        sh.ldm_iq2.s.a_sc[warp][lane] = __ldg(act_scales + static_cast<std::size_t>(sr) * blocks + b);
                    }
                    else if (lane < 16u)
                    {
                        sh.ldm_iq2.s.a_sc[warp][lane] = 0.0f;
                    }
                    if (valid_col)
                    {
                        uint32_t wi, ws_w, wh;
                        unpackVerifierIq2RawDyn<AllowAll>(cb, col, rr0, rr1, rr2, rc13, wi, ws_w, wh);
                        // Issue next block's raw streaming loads immediately (ZERO scoreboard stall!) so they
                        // overlap with BOTH decode + all tensor-core IMMA math for block `b`!
                        if (b + 1u < b1)
                            issueVerifierIq2RawCsDyn<AllowAll>(cb, w, mp, b + 1u, col, n, rr0, rr1, rr2, rc13);
                        const unsigned csb = (b + mp.superblock_phase) >> 3u;
                        const uint32_t sbr = (csb == sb0) ? sbr0
                            : (csb == sb0 + 1u ? sbr1 : loadVerifierIq2SbDyn<AllowAll>(cb, mp.secondary, static_cast<std::size_t>(csb) * n + col));
                        const auto ws = decodeVerifierIq2ScaleDyn<AllowAll>(cb, ws_w, wh, sbr);
                        {
                            int32_t w0, w1, w2, w3;
                            decodeVerifierIq2HalfDyn<AllowAll>(cb, 0u, wi, ws_w, wh & 0xffu, sh, w0, w1, w2, w3);
                            sh.ldm_iq2.s.w_u4[warp][lane][0u ^ (lane & 1u)] = make_uint4(w0, w1, w2, w3);
                        }
                        {
                            int32_t w4, w5, w6, w7;
                            decodeVerifierIq2HalfDyn<AllowAll>(cb, 2u, wi, ws_w, wh & 0xffu, sh, w4, w5, w6, w7);
                            sh.ldm_iq2.s.w_u4[warp][lane][1u ^ (lane & 1u)] = make_uint4(w4, w5, w6, w7);
                        }
                        sh.ldm_iq2.s.w_slo[warp][lane] = ws.s_lo;
                        if (!AllowAll || cb != 15u)
                            sh.ldm_iq2.s.w_shi[warp][lane] = ws.s_hi;
                    }
                    else
                    {
                        sh.ldm_iq2.s.w_slo[warp][lane] = 0.0f;
                        if (!AllowAll || cb != 15u)
                            sh.ldm_iq2.s.w_shi[warp][lane] = 0.0f;
                    }
                    __syncwarp(0xffffffffu);
                    const uint32_t aL_addr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&sh.ldm_iq2.s.a_u4[warp][lane & 7u][((lane >> 3) & 1u) ^ (lane & 1u)]));
                    const uint32_t wA_addr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&sh.ldm_iq2.s.w_u4[warp][lane & 15u][(lane >> 4) ^ (lane & 1u)]));
                    auto run_half = [&](uint32_t wa_a, unsigned co, float (&al)[4], float (&ah)[4]) __attribute__((always_inline)) {
                        uint32_t wa[4];
                        verifierLdmatrixX4(wa, wa_a);
                        DecodedVerifierBlockScale ws0{}, ws1{};
                        ws0.s_lo = sh.ldm_iq2.s.w_slo[warp][co + lane_row];
                        ws1.s_lo = sh.ldm_iq2.s.w_slo[warp][co + lane_row + 8u];
                        if (!AllowAll || cb != 15u)
                        {
                            ws0.s_hi = sh.ldm_iq2.s.w_shi[warp][co + lane_row];
                            ws1.s_hi = sh.ldm_iq2.s.w_shi[warp][co + lane_row + 8u];
                        }
                        auto dm = [&](uint32_t ab_addr, unsigned ro, float (&acc)[4]) __attribute__((always_inline)) {
                            uint32_t xb[2];
                            verifierLdmatrixX2(xb, ab_addr);
                            int32_t dl[4] = {0, 0, 0, 0}, dh[4] = {0, 0, 0, 0};
                            if (!AllowAll || cb != 15u)
                            {
                                const uint32_t x0[2] = {xb[0], 0u};
                                const uint32_t x1[2] = {0u, xb[1]};
                                mmaM16N8K32(dl, wa, x0);
                                mmaM16N8K32(dh, wa, x1);
                            }
                            else
                            {
                                mmaM16N8K32(dl, wa, xb);
                            }
                            const float sc0 = sh.ldm_iq2.s.a_sc[warp][ro + r_c0];
                            const float sc1 = sh.ldm_iq2.s.a_sc[warp][ro + r_c0 + 1u];
                            if (!AllowAll || cb != 15u)
                            {
                                acc[0] = __fadd_rn(acc[0], evalReducedTermsPreDecoded<13>(dl[0], dh[0], sc0, ws0, 0, 0, 0, 0));
                                acc[1] = __fadd_rn(acc[1], evalReducedTermsPreDecoded<13>(dl[1], dh[1], sc1, ws0, 0, 0, 0, 0));
                                acc[2] = __fadd_rn(acc[2], evalReducedTermsPreDecoded<13>(dl[2], dh[2], sc0, ws1, 0, 0, 0, 0));
                                acc[3] = __fadd_rn(acc[3], evalReducedTermsPreDecoded<13>(dl[3], dh[3], sc1, ws1, 0, 0, 0, 0));
                            }
                            else
                            {
                                acc[0] = __fadd_rn(acc[0], evalReducedTermsPreDecoded<15>(dl[0], 0, sc0, ws0, 0, 0, 0, 0));
                                acc[1] = __fadd_rn(acc[1], evalReducedTermsPreDecoded<15>(dl[1], 0, sc1, ws0, 0, 0, 0, 0));
                                acc[2] = __fadd_rn(acc[2], evalReducedTermsPreDecoded<15>(dl[2], 0, sc0, ws1, 0, 0, 0, 0));
                                acc[3] = __fadd_rn(acc[3], evalReducedTermsPreDecoded<15>(dl[3], 0, sc1, ws1, 0, 0, 0, 0));
                            }
                        };
                        dm(aL_addr, 0u, al);
                        if (has_hi)
                            dm(aL_addr + 256u, 8u, ah);
                    };
                    run_half(wA_addr, 0u, alA, ahA);
                    if (col_base32 + 16u < n)
                        run_half(wA_addr + 512u, 16u, alB, ahB);
                    __syncwarp(0xffffffffu);
                }
            }
            __syncthreads();
            if (active_w)
            {
                auto st = [&](unsigned co, const float (&al)[4], const float (&ah)[4]) __attribute__((always_inline)) {
                    sh.ldm_iq2.part[warp][r_c0][co + lane_row]           = al[0];
                    sh.ldm_iq2.part[warp][r_c0 + 1u][co + lane_row]      = al[1];
                    sh.ldm_iq2.part[warp][r_c0][co + lane_row + 8u]      = al[2];
                    sh.ldm_iq2.part[warp][r_c0 + 1u][co + lane_row + 8u] = al[3];
                    if (has_hi)
                    {
                        sh.ldm_iq2.part[warp][r_c0 + 8u][co + lane_row]      = ah[0];
                        sh.ldm_iq2.part[warp][r_c0 + 9u][co + lane_row]      = ah[1];
                        sh.ldm_iq2.part[warp][r_c0 + 8u][co + lane_row + 8u] = ah[2];
                        sh.ldm_iq2.part[warp][r_c0 + 9u][co + lane_row + 8u] = ah[3];
                    }
                };
                st(0u, alA, ahA);
                if (col_base32 + 16u < n)
                    st(16u, alB, ahB);
            }
            __syncthreads();
            if (valid_col)
            {
                if (static_cast<int>(warp) < r_cnt)
                {
#pragma unroll
                    for (unsigned po = 0u; po < 8u; ++po)
                        if (po < chunk)
                            o0 = __fadd_rn(o0, sh.ldm_iq2.part[po][warp][lane]);
                }
                if (static_cast<int>(warp + 8u) < r_cnt)
                {
#pragma unroll
                    for (unsigned po = 0u; po < 8u; ++po)
                        if (po < chunk)
                            o1 = __fadd_rn(o1, sh.ldm_iq2.part[po][warp + 8u][lane]);
                }
            }
            __syncthreads();
        }
    }
#endif
} // namespace llaminar2::cuda::grouped_verifier

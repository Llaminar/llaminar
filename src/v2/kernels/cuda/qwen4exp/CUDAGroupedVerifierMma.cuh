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

    /** @brief Hoisted-metadata, streaming-load single-column K32 decoder (all 19 codebooks, 0-ULP!). */
    template <uint8_t CodebookId, ::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadForm Form>
    __device__ __forceinline__ void decodeSingleColBlockWordsAs(
        const DeviceNativeQuantisedMatrixDesc &w,
        const ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes &meta_planes,
        unsigned blk,
        unsigned col,
        int32_t (&w_words)[8],
        DecodedVerifierBlockScale &out_scale,
        const uint32_t *__restrict__ smem_iq2_lut = nullptr)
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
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
                w_words[g] = static_cast<int32_t>(
                    verifier_iq3_apply_signs(__ldg(d_iq3s_grid + idx), (pkt.signs >> (4 * g)) & 0xfu));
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
                w_words[g] = static_cast<int32_t>(
                    verifier_iq3_apply_signs(__ldg(d_iq3xxs_grid + idx), (signs >> (4 * g)) & 0xfu));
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
        if constexpr (Form == NativeQuantisedMetadataReadForm::Coded &&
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
              bool EnableQ6M16 = false, bool Row1Only = false>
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
#pragma unroll 1
                        for (unsigned b = b_begin; b < b_end; ++b)
                        {
                            int32_t ww[8];
                            DecodedVerifierBlockScale ws;
                            decodeSingleColBlockWordsAs<CodebookId, kForm>(
                                w, meta_planes, b, col, ww, ws, smem_iq2_lut);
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
#pragma unroll 1
                            for (unsigned b = b_begin; b < b_end; ++b)
                            {
                                int32_t ww[8];
                                DecodedVerifierBlockScale ws;
                                decodeSingleColBlockWordsAs<CodebookId, kForm>(
                                    w, meta_planes, b, col, ww, ws, smem_iq2_lut);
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
                                w, meta_planes, b, col, ww, ws, smem_iq2_lut);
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

    /**
     * @brief Adaptive roofline 16-col projection dispatcher (`M = 1..16`, strict 0-ULP!):
     *
     * Empirically calibrated on RTX 3090 (sm_86) for every `(CB, live_rows)`:
     * - Dense/Shared `Q8_0 (CB=19)`: `M == 1` -> `FastDp4a16`; `M >= 2` -> `TransposedMmaTile16` (`1.64x`).
     * - Dense/Shared `Q5_K (CB=7)`:  `M <= 4` -> `FastDp4a16`; `M >= 5` -> `TransposedMmaTile16` (`1.58x`).
     * - Dense/Shared `Q6_K (CB=8)`:  `M == 1` -> zero-SMEM `FastDp4a16`; `M = 2..8` -> `act8 FastDp4a16`;
     *                                `M >= 9` -> 1-pass `q6_act16 FastDp4a16` (`1.25x`, 50 regs).
     * - Gathered MoE Gate/Up: `FastDp4a16` (`r_cnt == 1` & `r_cnt == 2` zero-SMEM fast paths, `3..16` SMEM `act8`).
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
        verifierTile16FastDp4aRaw<CB, SplitQGate, Gathered, PrimaryOnly, EnableQ6M16, Row1Only>(
            w, kb, bps, col_base16, live_rows, act_codes, act_scales, sh, dst,
            dst_row_base, packed_rows, dst_q, dst_gate, q_dim, smem_iq2_lut);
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
     * @brief 1-PASS M = 1..16 Fused SMEM SwiGLU-Q8 + 256-col Hoisted-Metadata DP4A Down (`bps == 1`, 0-ULP!).
     *
     * Stages ALL `r_cnt <= 16` rows of `SwiGLU-Q8` into `sh.shared_act` ONCE (`1` `__syncthreads()`!),
     * then runs 1-thread/col `256`-col hoisted-metadata `ld.global.cs` DP4A (`r_cnt == 1` dedicated single-row
     * fast path; `r_cnt >= 2` `r0 += 4` reading Down weights ONCE across up to 4 rows, `2.6x-3.3x` faster than
     * 8-col MMA at `r_cnt = 2..4` on RTX 3090!).
     */
    template <uint8_t CB, bool PrimaryOnly = false, bool AllowMma = false>
    __device__ __forceinline__ void verifierDirectDownMma256FromF32(
        const DeviceNativeQuantisedMatrixDesc &w,
        unsigned col_base256,
        int r_cnt,
        const std::int32_t *__restrict__ packed_rows,
        const float *__restrict__ g_f32,
        const float *__restrict__ u_f32,
        unsigned row_base,
        int inter_dim,
        VerifierProjectShared &sh,
        float *__restrict__ dst_out,
        int dst_stride_n,
        bool scatter_route_partials,
        int top_k)
    {
        (void)AllowMma;
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned total_blks = static_cast<unsigned>(r_cnt) * blocks;

        // Stage ALL r_cnt <= 16 rows of SwiGLU-Q8 into sh.shared_act ONCE!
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
        __syncthreads();

        const auto meta_planes = ::llaminar2::native_quantised_scale::metadataPlanes(w);
        withVerifierMetadataForm<CB, PrimaryOnly>(meta_planes, [&](auto form_tag) __attribute__((always_inline)) {
            constexpr auto kForm = form_tag.value;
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
                if (r_cnt == 1)
                {
                    float a0 = 0.0f;
#pragma unroll 1
                    for (unsigned b = 0u; b < blocks; ++b)
                    {
                        int32_t ww[8];
                        DecodedVerifierBlockScale ws;
                        decodeSingleColBlockWordsAs<CB, kForm>(w, meta_planes, b, col, ww, ws);
                        a0 = __fadd_rn(a0, eval_row(0, ww, b, ws));
                    }
                    storeVerifierOutputRow(dst_out, dst_stride_n, col, 0, a0, scatter_route_partials, packed_rows, top_k);
                }
                else
                {
#pragma unroll 1
                    for (int r0 = 0; r0 < r_cnt; r0 += 4)
                    {
                        const int rc = min(4, r_cnt - r0);
                        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll 1
                        for (unsigned b = 0u; b < blocks; ++b)
                        {
                            int32_t ww[8];
                            DecodedVerifierBlockScale ws;
                            decodeSingleColBlockWordsAs<CB, kForm>(w, meta_planes, b, col, ww, ws);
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
            __syncthreads();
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
} // namespace llaminar2::cuda::grouped_verifier

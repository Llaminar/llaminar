/**
 * @file ROCmGroupedVerifierFastCodebookExtra.cuh
 * @brief Complete 0-ULP 1024-thread codebook block evaluators extending
 *        `ROCmGroupedVerifierFastCodebook.cuh` with `IQ3_S (11)`, `IQ1_S (16)`,
 *        `IQ1_M (17)`, `Q3_K (9)`, `Q2_K (10)` plus runtime `{Q4_K, Q5_K, Q6_K, Q8_0}`
 *        single-term, TwoTermQ8, and persistent HC Prefix helpers for Qwen4-35B.
 */
#pragma once

#if defined(__HIPCC__)

#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierFastCodebook.cuh"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifier1024Prefix.cuh"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillUniversalCodebook.cuh"
#include "tensors/NativeQuantisedSuperblockMetadata.h"

namespace llaminar2::rocm::grouped_verifier::fast_cb_extra
{
    using namespace fast_cb;

    /**
     * @brief Compile-time codebook-specialized metadata resolver for universal codebooks (`9, 10, 11, 16, 17`).
     *
     * Avoids runtime 19-way branching in `resolveUniversalMetadata`, saving ~6 VGPRs and code size on gfx906.
     */
    template <int CB>
    __device__ __forceinline__ rocm::prefill_universal::UniversalResolvedMeta resolveUniversalMetadataCB(
        rocm_q8_residual::NativeDecoder &decoder,
        const DeviceNativeQuantisedMatrixDesc &desc,
        std::size_t linear,
        std::uint32_t block,
        std::uint32_t col,
        std::uint32_t u_n) noexcept
    {
        const std::uint8_t layout = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(desc.metadata_layout));
        const void *scales_ptr = rocm::prefill_universal::readfirstlanePtrUniversal(desc.scales);
        const void *mins_ptr = rocm::prefill_universal::readfirstlanePtrUniversal(desc.mins);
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
            const std::uint32_t code = sb::loadCode(static_cast<std::uint8_t>(CB), scales_ptr, linear, bit_shift);
            const std::uint32_t sb_word = (sb::superblockFieldBytes(static_cast<std::uint8_t>(CB)) == 4u)
                ? static_cast<const std::uint32_t *>(mins_ptr)[sb_idx]
                : static_cast<std::uint32_t>(static_cast<const std::uint16_t *>(mins_ptr)[sb_idx]);
            meta = sb::decodeSuperblockMetadata(static_cast<std::uint8_t>(CB), code, sb_word);
        }
        else
        {
            meta.primary = ::llaminar2::native_quantised_scale::loadStagedPrimary(
                static_cast<std::uint8_t>(CB), static_cast<const std::uint16_t *>(scales_ptr), linear);
            meta.secondary = mins_ptr ? static_cast<const std::uint16_t *>(mins_ptr)[linear] : std::uint16_t{0};
            if constexpr (CB == 10)
            {
                const void *emins_ptr = rocm::prefill_universal::readfirstlanePtrUniversal(desc.emins);
                if (emins_ptr) meta.emin = static_cast<const std::uint32_t *>(emins_ptr)[linear];
            }
        }

        rocm::prefill_universal::UniversalResolvedMeta out{};
        const float base = decoder.fp16_bits_to_float(meta.primary);
        if constexpr (CB == 10)
        {
            out.s_lo = base;
            out.s_hi = decoder.fp16_bits_to_float(meta.secondary);
            out.m_lo = decoder.fp16_bits_to_float(static_cast<std::uint16_t>(meta.emin));
            out.m_hi = decoder.fp16_bits_to_float(static_cast<std::uint16_t>(meta.emin >> 16u));
            out.flags_qh = rocm::prefill_universal::kKindDualAsym << 16u;
        }
        else if constexpr (CB == 17)
        {
            out.s_lo = base;
            out.s_hi = decoder.fp16_bits_to_float(meta.secondary);
            out.flags_qh = rocm::prefill_universal::kKindIQ1M << 16u;
        }
        else if constexpr (CB == 9)
        {
            out.s_lo = base;
            out.s_hi = decoder.fp16_bits_to_float(meta.secondary);
            out.flags_qh = rocm::prefill_universal::kKindDualSym << 16u;
        }
        else if constexpr (CB == 11)
        {
            out.s_lo = device_fp32_contract::multiply(
                base, static_cast<float>(native_quantised_iq3s_scale::coefficient(meta.secondary)));
            out.flags_qh = rocm::prefill_universal::kKindSingleSym << 16u;
        }
        else if constexpr (CB == 16)
        {
            out.s_lo = base;
            out.m_lo = decoder.fp16_bits_to_float(meta.secondary);
            out.flags_qh = rocm::prefill_universal::kKindSingleAsym << 16u;
        }
        else
        {
            out.s_lo = base;
            out.flags_qh = rocm::prefill_universal::kKindSingleSym << 16u;
        }
        return out;
    }

    /**
     * @brief Exact 0-ULP single-block (K=32) dot-product contribution for ALL 19 codebooks.
     *
     * Delegates the 14 core codebooks directly to `fast_cb::{prefetchFastBlock, decodeFastBlock,
     * fastBlockContributionSingleRow}` (with `SbMode = 0` supporting both PerBlock and
     * SuperblockCoded layouts) and delegates `{9, 10, 11, 16, 17}` to the canonical
     * `rocm::retained_prefill_universal` single-source-of-truth decoder.
     */
    template <int CB>
    __device__ __forceinline__ float evalFlexBlockSingleRow(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int blk,
        int col,
        std::uint32_t N,
        int4 a0,
        int4 a1,
        float2 meta,
        rocm_q8_residual::NativeDecoder &decoder) noexcept
    {
        if constexpr (fast_cb::kHasFastPath<CB>)
        {
            const auto up = fast_cb::hoistUniformPlanes(desc, N);
            const std::size_t lin =
                static_cast<std::size_t>(blk) * static_cast<std::size_t>(up.n) +
                static_cast<std::size_t>(col);
            const auto raw = fast_cb::prefetchFastBlock<CB, true, 0>(
                up, static_cast<std::uint32_t>(blk), static_cast<std::uint32_t>(col));
            std::int32_t w[8];
            float s_lo = 0.0f, s_hi_or_min = 0.0f;
            fast_cb::decodeFastBlock<CB, 0>(
                raw, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi_or_min,
                static_cast<std::uint32_t>(blk));
            return fast_cb::fastBlockContributionSingleRow<CB>(w, s_lo, s_hi_or_min, a0, a1, meta);
        }
        else
        {
            const std::uint32_t u_n = __builtin_amdgcn_readfirstlane(N);
            const std::size_t linear =
                static_cast<std::size_t>(blk) * static_cast<std::size_t>(u_n) +
                static_cast<std::size_t>(col);
            const auto rmeta = resolveUniversalMetadataCB<CB>(
                decoder, desc, linear, static_cast<std::uint32_t>(blk), static_cast<std::uint32_t>(col), u_n);
            const std::uint8_t *pay_base = rocm::prefill_universal::readfirstlanePtrUniversal(desc.payload);
            const auto ublk = rocm::prefill_universal::decodeUniversalPayload<CB, true>(
                decoder,
                pay_base + linear * static_cast<std::size_t>(
                    rocm_q8_residual::NativeDecoder::CodebookTraits<CB>::payload_bytes),
                rmeta);
            return rocm::prefill_universal::universalBlockContributionInlineSums(a0, a1, meta.x, ublk);
        }
    }

    /**
     * @brief Exact 0-ULP 2-row block evaluator decoding weight block `(blk, col)` ONCE for 1 or 2 rows.
     *
     * Loads row-0 and row-1 activations sequentially AFTER weight decode so `r0` and `r1` `int4`
     * activation vectors never overlap in VGPRs (`-10 VGPRs` peak pressure on gfx906 wave64!).
     */
    template <int CB>
    __device__ __forceinline__ void evalFlexBlockPairRows(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int blk,
        int col,
        std::uint32_t N,
        bool has_r1,
        const int4 *a_q8_i4,
        const float2 *a_meta,
        std::size_t m0,
        std::size_t m1,
        rocm_q8_residual::NativeDecoder &decoder,
        float &out0,
        float &out1) noexcept
    {
        if constexpr (fast_cb::kHasFastPath<CB>)
        {
            const auto up = fast_cb::hoistUniformPlanes(desc, N);
            const std::size_t lin =
                static_cast<std::size_t>(blk) * static_cast<std::size_t>(up.n) +
                static_cast<std::size_t>(col);
            const auto raw = fast_cb::prefetchFastBlock<CB, true, 0>(
                up, static_cast<std::uint32_t>(blk), static_cast<std::uint32_t>(col));
            std::int32_t w[8];
            float s_lo = 0.0f, s_hi_or_min = 0.0f;
            fast_cb::decodeFastBlock<CB, 0>(
                raw, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi_or_min,
                static_cast<std::uint32_t>(blk));
            out0 = fast_cb::fastBlockContributionSingleRow<CB>(
                w, s_lo, s_hi_or_min, a_q8_i4[m0 << 1], a_q8_i4[(m0 << 1) | 1], a_meta[m0]);
            if (has_r1)
            {
                out1 = fast_cb::fastBlockContributionSingleRow<CB>(
                    w, s_lo, s_hi_or_min, a_q8_i4[m1 << 1], a_q8_i4[(m1 << 1) | 1], a_meta[m1]);
            }
        }
        else
        {
            const std::uint32_t u_n = __builtin_amdgcn_readfirstlane(N);
            const std::size_t linear =
                static_cast<std::size_t>(blk) * static_cast<std::size_t>(u_n) +
                static_cast<std::size_t>(col);
            const auto rmeta = resolveUniversalMetadataCB<CB>(
                decoder, desc, linear, static_cast<std::uint32_t>(blk), static_cast<std::uint32_t>(col), u_n);
            const std::uint8_t *pay_base = rocm::prefill_universal::readfirstlanePtrUniversal(desc.payload);
            const auto ublk = rocm::prefill_universal::decodeUniversalPayload<CB, true>(
                decoder,
                pay_base + linear * static_cast<std::size_t>(
                    rocm_q8_residual::NativeDecoder::CodebookTraits<CB>::payload_bytes),
                rmeta);
            out0 = rocm::prefill_universal::universalBlockContributionInlineSums(
                a_q8_i4[m0 << 1], a_q8_i4[(m0 << 1) | 1], a_meta[m0].x, ublk);
            if (has_r1)
            {
                out1 = rocm::prefill_universal::universalBlockContributionInlineSums(
                    a_q8_i4[m1 << 1], a_q8_i4[(m1 << 1) | 1], a_meta[m1].x, ublk);
            }
        }
    }

    /** @brief Exact 0-ULP multi-block loop from LDS Q8 activations for M=1 Qwen4 Flex megakernels. */
    template <int CB, std::uint32_t N, int NumBlocks = 4, bool StoreTerms = false>
    __device__ __forceinline__ float evalFlexBlocksFromLds(
        const DeviceNativeQuantisedMatrixDesc &desc,
        std::uint32_t col_u,
        int b0,
        const int4 *lds_q8_i4,
        const float2 *lds_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        float init_acc = 0.0f,
        float *terms_out = nullptr,
        int term_stride = 0) noexcept
    {
        float acc = init_acc;
        const int col = static_cast<int>(col_u);
#pragma unroll 1
        for (int j = 0; j < NumBlocks; ++j)
        {
            const int bk = b0 + j;
            const float term = evalFlexBlockSingleRow<CB>(
                desc, bk, col, N, lds_q8_i4[bk << 1], lds_q8_i4[(bk << 1) | 1], lds_meta[bk], decoder);
            if constexpr (StoreTerms)
                terms_out[j * term_stride] = term;
            else
                acc = device_fp32_contract::add(acc, term);
        }
        return acc;
    }

    /** @brief Runtime `{Q4_K(5), Q5_K(7), Q6_K(8), Q8_0(19)}` single-block evaluator. */
    __device__ __forceinline__ float evalQ4568BlockRuntime(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int blk,
        int col,
        std::uint32_t N,
        int4 a0,
        int4 a1,
        float2 meta,
        rocm_q8_residual::NativeDecoder &decoder) noexcept
    {
        const int cb = __builtin_amdgcn_readfirstlane(static_cast<int>(desc.codebook_id));
        if (cb == 19) return evalFlexBlockSingleRow<19>(desc, blk, col, N, a0, a1, meta, decoder);
        if (cb == 8)  return evalFlexBlockSingleRow<8>(desc, blk, col, N, a0, a1, meta, decoder);
        if (cb == 7)  return evalFlexBlockSingleRow<7>(desc, blk, col, N, a0, a1, meta, decoder);
        return evalFlexBlockSingleRow<5>(desc, blk, col, N, a0, a1, meta, decoder);
    }

    /** @brief Runtime `{Q4_K(5), Q5_K(7), Q6_K(8), Q8_0(19)}` 2-row block evaluator (loads weight ONCE!). */
    __device__ __forceinline__ void evalQ4568BlockPairRuntime(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int blk,
        int col,
        std::uint32_t N,
        bool has_r1,
        const int4 *a_q8_i4,
        const float2 *a_meta,
        std::size_t m0,
        std::size_t m1,
        rocm_q8_residual::NativeDecoder &decoder,
        float &out0,
        float &out1) noexcept
    {
        const int cb = __builtin_amdgcn_readfirstlane(static_cast<int>(desc.codebook_id));
        if (cb == 19) evalFlexBlockPairRows<19>(desc, blk, col, N, has_r1, a_q8_i4, a_meta, m0, m1, decoder, out0, out1);
        else if (cb == 8) evalFlexBlockPairRows<8>(desc, blk, col, N, has_r1, a_q8_i4, a_meta, m0, m1, decoder, out0, out1);
        else if (cb == 7) evalFlexBlockPairRows<7>(desc, blk, col, N, has_r1, a_q8_i4, a_meta, m0, m1, decoder, out0, out1);
        else evalFlexBlockPairRows<5>(desc, blk, col, N, has_r1, a_q8_i4, a_meta, m0, m1, decoder, out0, out1);
    }

    /**
     * @brief Runtime `{Q4_K(5), Q5_K(7), Q6_K(8), Q8_0(19)}` TwoTermQ8 HC_Up evaluator (loads weight ONCE!).
     *
     * Loads primary and residual activations SEQUENTIALLY after weight decode so `p` and `r` `int4`
     * vectors never overlap in VGPRs (`-10 VGPRs` peak pressure on gfx906 wave64 -> 0B spills!).
     */
    __device__ __forceinline__ void evalQ4568TwoTermBlockRuntime(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int blk,
        int col,
        std::uint32_t N,
        const int4 *dp_i4,
        const float2 *dpm,
        const int4 *dr_i4,
        const float2 *drm,
        std::size_t moff,
        rocm_q8_residual::NativeDecoder &decoder,
        float &tp,
        float &tr) noexcept
    {
        const int cb = __builtin_amdgcn_readfirstlane(static_cast<int>(desc.codebook_id));
        auto evalOne = [&]<int CB>() __attribute__((always_inline)) {
            const auto up = fast_cb::hoistUniformPlanes(desc, N);
            const std::size_t lin =
                static_cast<std::size_t>(blk) * static_cast<std::size_t>(up.n) +
                static_cast<std::size_t>(col);
            const auto raw = fast_cb::prefetchFastBlock<CB, true, 0>(
                up, static_cast<std::uint32_t>(blk), static_cast<std::uint32_t>(col));
            std::int32_t w[8];
            float s_lo = 0.0f, s_hi_or_min = 0.0f;
            fast_cb::decodeFastBlock<CB, 0>(
                raw, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi_or_min,
                static_cast<std::uint32_t>(blk));
            tp = fast_cb::fastBlockContributionSingleRow<CB>(
                w, s_lo, s_hi_or_min, dp_i4[moff << 1], dp_i4[(moff << 1) | 1], dpm[moff]);
            tr = fast_cb::fastBlockContributionSingleRow<CB>(
                w, s_lo, s_hi_or_min, dr_i4[moff << 1], dr_i4[(moff << 1) | 1], drm[moff]);
        };
        if (cb == 19) evalOne.template operator()<19>();
        else if (cb == 8) evalOne.template operator()<8>();
        else if (cb == 7) evalOne.template operator()<7>();
        else evalOne.template operator()<5>();
    }

    /** @brief Exact TwoTermQ8 quantization into LDS with BOTH scale AND exact sum32 in float2 meta! */
    __device__ __forceinline__ void quantizeTwoTermBlock32ToLdsWithMeta(
        float val,
        std::int8_t *lds_p,
        float2 *lds_p_meta,
        std::int8_t *lds_r,
        float2 *lds_r_meta,
        int sg,
        int wl) noexcept
    {
        float p_max = fabsf(val);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            p_max = fmaxf(p_max, __shfl_xor(p_max, mask, 32));
        const float p_scale = fastCanonicalQ8Scale(p_max);
        const int p_q = rocm::decode_equivalent::quantizeQ8(val, 1.0f / p_scale);
        lds_p[(sg << 5) | wl] = static_cast<std::int8_t>(p_q);
        int p_sum = p_q;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            p_sum += __shfl_xor(p_sum, mask, 32);
        if (wl == 0)
            lds_p_meta[sg] = make_float2(p_scale, static_cast<float>(p_sum));

        const float residual = device_fp32_contract::add(
            val, -device_fp32_contract::multiply(p_scale, static_cast<float>(p_q)));
        if (__builtin_expect(!isfinite(residual), 0))
            __builtin_trap();
        float r_max = fabsf(residual);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            r_max = fmaxf(r_max, __shfl_xor(r_max, mask, 32));
        const float r_scale = fastCanonicalQ8Scale(r_max);
        const int r_q = rocm::decode_equivalent::quantizeQ8(residual, 1.0f / r_scale);
        lds_r[(sg << 5) | wl] = static_cast<std::int8_t>(r_q);
        int r_sum = r_q;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            r_sum += __shfl_xor(r_sum, mask, 32);
        if (wl == 0)
            lds_r_meta[sg] = make_float2(r_scale, static_cast<float>(r_sum));
    }

    /**
     * @brief Complete 0-ULP 1024-thread persistent HC Prefix supporting ANY combination of
     *        `hc_down`, `hc_up`, and `hc_injection` in `{Q4_K(5), Q5_K(7), Q6_K(8), Q8_0(19)}`
     *        (plus `Absent`/`FP32`/`FP16`/`BF16` injection), zero spills on gfx906 & gfx1100.
     */
    template <bool WriteGlobalMixedQ8 = false, bool MoEMixedReciprocal = false, bool EnableFastM1 = true>
    __device__ __forceinline__ void executeVerifierHCPrefix1024FlexQ4568(
        const VerifierHCPrefixArgs &hc,
        const VerifierHCScratch &sc,
        int live,
        rocm_q8_residual::NativeDecoder &decoder,
        float *lds_buf,
        unsigned &barrier_phase) noexcept
    {
        live = __builtin_amdgcn_readfirstlane(live);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x));
        const int gdim = __builtin_amdgcn_readfirstlane(static_cast<int>(gridDim.x));
        const unsigned grid_size = static_cast<unsigned>(gdim);
        const int H = __builtin_amdgcn_readfirstlane(hc.hidden);
        const int R = __builtin_amdgcn_readfirstlane(hc.low_rank);
        const int total_branches = live << 2;
        const int quads = H >> 2;
        std::int8_t *norm_q8 = sc.normQ8();
        float2 *norm_meta = sc.normMeta();

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        // Roofline 2-barrier M=1 fast path for Qwen4-35B (H=2048, R=256, 56 CTAs, Q8_0 HC_Down,
        // arbitrary {Q4_K, Q5_K, Q6_K, Q8_0} TwoTermQ8 HC_Up): collapses 4-5 grid barriers into 2!
        if constexpr (EnableFastM1)
        {
        const bool fast_m1_inj_ok =
            (hc.injection_out == nullptr || hc.injection.encoding == WeightEncoding::Absent ||
             (hc.injection.encoding == WeightEncoding::NativeQuantised &&
              hc.injection.quantised.codebook_id == 19 && hc.injection.k_partitions == 16 &&
              hc.injection.n == 4 && hc.injection.k == 8192) ||
             (hc.injection.encoding == WeightEncoding::FP32 && hc.injection.n == 4 && hc.injection.k == 8192));
        if (__builtin_expect(
                live == 1 && H == 2048 && R == 256 && gdim == 56 &&
                hc.hc_down.quantised.codebook_id == 19 && hc.hc_down.k_partitions == 16 &&
                fast_m1_inj_ok, 1))
        {
            const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
            const int lane = tid & 63;
            const int norm_br = __builtin_amdgcn_readfirstlane(bid / 14);
            const int br_loc = __builtin_amdgcn_readfirstlane(bid - norm_br * 14);
            const bool is_br_owner = (br_loc == 0);
            const std::size_t norm_base = static_cast<std::size_t>(norm_br) * 2048u;
            const bool inj_is_q8 = (hc.injection.encoding == WeightEncoding::NativeQuantised);
            float4 def_p4{};
            {
                constexpr int kDownStride = 76;
                auto *lds_raw = reinterpret_cast<std::uint8_t *>(lds_buf);
                auto *lds_q8_u32 = reinterpret_cast<unsigned *>(lds_raw);
                const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_raw);
                float *lds_sc = reinterpret_cast<float *>(lds_raw + 2048u);
                float *lds_red = reinterpret_cast<float *>(lds_raw + 2304u);
                float *lds_vals = reinterpret_cast<float *>(lds_raw + 4096u);
                auto *lds_vals4 = reinterpret_cast<float4 *>(lds_vals);

                float4 my_g4{};
                if (tid < 512)
                {
                    const uint4 gu = fast_cb::loadG4<false>(fast_cb::uniformPtr(hc.norm_gain + norm_base) + (tid << 2));
                    my_g4 = make_float4(__uint_as_float(gu.x), __uint_as_float(gu.y),
                                        __uint_as_float(gu.z), __uint_as_float(gu.w));
                    if (hc.has_previous_write)
                    {
                        const uint4 rvu = fast_cb::loadG4<false>(fast_cb::uniformPtr(hc.prev_write_residual + norm_base) + (tid << 2));
                        const uint4 bvu = fast_cb::loadG4<false>(fast_cb::uniformPtr(hc.prev_write_block) + (tid << 2));
                        const float gate = qwen4exp::branch_norm_native::residualGate(
                            __uint_as_float(__builtin_amdgcn_readfirstlane(
                                fast_cb::loadG32<false>(hc.prev_write_gates + norm_br))));
                        def_p4.x = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.x), gate, __uint_as_float(bvu.x));
                        def_p4.y = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.y), gate, __uint_as_float(bvu.y));
                        def_p4.z = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.z), gate, __uint_as_float(bvu.z));
                        def_p4.w = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.w), gate, __uint_as_float(bvu.w));
                    }
                    else
                    {
                        const uint4 svu = fast_cb::loadG4<false>(fast_cb::uniformPtr(hc.trunk_out + norm_base) + (tid << 2));
                        def_p4 = make_float4(__uint_as_float(svu.x), __uint_as_float(svu.y),
                                             __uint_as_float(svu.z), __uint_as_float(svu.w));
                    }
                    lds_vals4[tid] = def_p4;
                }
                const int pc0 = __builtin_amdgcn_readfirstlane((norm_br << 10) + (((br_loc * 512) / 14) << 1));
                const int pc1 = __builtin_amdgcn_readfirstlane((norm_br << 10) + ((((br_loc + 1) * 512) / 14) << 1));
                const int pc_cnt = pc1 - pc0;
                const int wg = __builtin_amdgcn_readfirstlane(wave >> 1);
                const int wc = __builtin_amdgcn_readfirstlane(wave & 1);
                const int half_pc = __builtin_amdgcn_readfirstlane((pc_cnt + 1) >> 1);
                const int pc_loc = wc * half_pc + lane;
                const bool dn_active = (lane < half_pc && pc_loc < pc_cnt);
                int dn_b_off = 0;
                bool dn_odd = false;
                uint4 dn_w0a{}, dn_w1a{}, dn_w0b{}, dn_w1b{};
                std::uint32_t dn_s32a = 0u, dn_s32b = 0u;
                if (dn_active)
                {
                    const int pc = pc0 + pc_loc;
                    const int part = pc >> 8;
                    const int col = pc & 255;
                    dn_b_off = ((part & 3) << 4) + (wg << 1);
                    const int g_blk0 = (part << 4) + (wg << 1);
                    const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_down.quantised.payload));
                    const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_down.quantised.scales));
                    dn_odd = (col & 1) != 0;
                    const std::uint32_t lin0 = static_cast<std::uint32_t>(g_blk0) * 256u + static_cast<std::uint32_t>(col);
                    const std::uint32_t lin1 = lin0 + 256u;
                    dn_w0a = fast_cb::loadBufSlc4(r_wp, lin0 << 5u);
                    dn_w1a = fast_cb::loadBufSlc4(r_wp, (lin0 << 5u) | 16u);
                    dn_s32a = fast_cb::loadBufL1D32(r_ws, (lin0 & ~1u) << 1u);
                    dn_w0b = fast_cb::loadBufSlc4(r_wp, lin1 << 5u);
                    dn_w1b = fast_cb::loadBufSlc4(r_wp, (lin1 << 5u) | 16u);
                    dn_s32b = fast_cb::loadBufL1D32(r_ws, (lin1 & ~1u) << 1u);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                float partial = 0.0f;
                if (tid < 256)
                {
                    for (int k = 0; k < 8; ++k)
                    {
                        const float vk = lds_vals[tid + k * 256];
                        partial = fmaf(vk, vk, partial);
                    }
                }
                (void)qwen4exp::branch_norm_native::squareSum<
                    qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                    partial, lds_red, static_cast<unsigned>(tid), tid < 256);
                if (tid < 512)
                {
                    const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(lds_red[0], 2048, hc.hc_eps);
                    float4 n4{
                        qwen4exp::branch_norm_native::normalizedElement(def_p4.x, inv_rms, my_g4.x),
                        qwen4exp::branch_norm_native::normalizedElement(def_p4.y, inv_rms, my_g4.y),
                        qwen4exp::branch_norm_native::normalizedElement(def_p4.z, inv_rms, my_g4.z),
                        qwen4exp::branch_norm_native::normalizedElement(def_p4.w, inv_rms, my_g4.w)};
                    if (is_br_owner)
                        reinterpret_cast<float4 *>(hc.normalized_out + norm_base)[tid] = n4;
                    float m = fmaxf(fmaxf(fabsf(n4.x), fabsf(n4.z)), fmaxf(fabsf(n4.y), fabsf(n4.w)));
                    m = fmaxf(m, __shfl_xor(m, 4, 8));
                    m = fmaxf(m, __shfl_xor(m, 2, 8));
                    m = fmaxf(m, __shfl_xor(m, 1, 8));
                    const float scale = fastCanonicalQ8Scale(m);
                    const float inv_s = 1.0f / scale;
                    const int q0 = rocm::decode_equivalent::quantizeQ8(n4.x, inv_s);
                    const int q1 = rocm::decode_equivalent::quantizeQ8(n4.y, inv_s);
                    const int q2 = rocm::decode_equivalent::quantizeQ8(n4.z, inv_s);
                    const int q3 = rocm::decode_equivalent::quantizeQ8(n4.w, inv_s);
                    const unsigned packed =
                        (static_cast<unsigned>(q0) & 0xFFu) | ((static_cast<unsigned>(q1) & 0xFFu) << 8u) |
                        ((static_cast<unsigned>(q2) & 0xFFu) << 16u) | ((static_cast<unsigned>(q3) & 0xFFu) << 24u);
                    lds_q8_u32[tid] = packed;
                    if ((tid & 7) == 0)
                        lds_sc[tid >> 3] = scale;
                    if (is_br_owner && inj_is_q8)
                    {
                        *reinterpret_cast<unsigned *>(norm_q8 + norm_base + static_cast<std::size_t>(tid << 2)) = packed;
                        int sum = (q0 + q1) + (q2 + q3);
                        sum += __shfl_xor(sum, 4, 8);
                        sum += __shfl_xor(sum, 2, 8);
                        sum += __shfl_xor(sum, 1, 8);
                        if ((tid & 7) == 0)
                            norm_meta[(norm_base >> 5) + static_cast<std::size_t>(tid >> 3)] =
                                make_float2(scale, static_cast<float>(sum));
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                float *lds_terms = reinterpret_cast<float *>(lds_raw + 2304u);
                if (dn_active)
                {
                    auto evalTerm = [&](int b_idx, const uint4 &w0, const uint4 &w1, std::uint32_t s32) __attribute__((always_inline)) -> float {
                        const int4 a0 = lds_q8_i4[b_idx << 1];
                        const int4 a1 = lds_q8_i4[(b_idx << 1) | 1];
                        int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
                        d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                        d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                        d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                        d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                        d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                        d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                        d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                        const std::uint16_t sv = dn_odd ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                        return device_native_quantised_contract::singleScaleBlock(
                            d, __half2float(__ushort_as_half(sv)), lds_sc[b_idx]);
                    };
                    const float t0 = evalTerm(dn_b_off, dn_w0a, dn_w1a, dn_s32a);
                    const float t1 = evalTerm(dn_b_off + 1, dn_w0b, dn_w1b, dn_s32b);
                    if (wg == 0)
                        lds_terms[pc_loc] = device_fp32_contract::add(t0, t1);
                    else
                    {
                        lds_terms[(wg * 2 - 1) * kDownStride + pc_loc] = t0;
                        lds_terms[(wg * 2) * kDownStride + pc_loc] = t1;
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < pc_cnt)
                {
                    const float *fp = lds_terms + tid;
                    float s = fp[0];
#pragma unroll
                    for (int k = 1; k < 15; ++k)
                        s = device_fp32_contract::add(s, fp[k * kDownStride]);
                    sc.hcDownPartials()[pc0 + tid] = s;
                }
            }
            unsigned bp_m1 = 0u;
            gridBarrier1024<true, true>(sc.bar, grid_size, bp_m1, true);
            if (is_br_owner && hc.has_previous_write && tid < 512)
                reinterpret_cast<float4 *>(hc.trunk_out + norm_base)[tid] = def_p4;

            // Phase 3: In-CTA TwoTermQ8 -> 16-Wave HC_Up ({5,7,8,19}, cb hoisted!) + ResidualRead + mixed_q8 + hidden Inj
            {
                auto *lds_raw = reinterpret_cast<std::uint8_t *>(lds_buf);
                auto *lds_p = reinterpret_cast<std::int8_t *>(lds_raw);
                auto *lds_r = reinterpret_cast<std::int8_t *>(lds_raw + 256u);
                const auto *lds_p_i4 = reinterpret_cast<const int4 *>(lds_raw);
                const auto *lds_r_i4 = reinterpret_cast<const int4 *>(lds_raw + 256u);
                auto *lds_pm = reinterpret_cast<float2 *>(lds_raw + 512u);
                auto *lds_rm = reinterpret_cast<float2 *>(lds_raw + 576u);
                constexpr int kUpColStride = 64;
                float *lds_tp = reinterpret_cast<float *>(lds_raw + 640u);
                float *lds_tr = lds_tp + 4 * 7 * kUpColStride;

                if (wave < 4)
                {
                    const int sg0 = tid >> 5;
                    const int wl0 = tid & 31;
                    const int col = (sg0 << 5) | wl0;
                    const float *dp = fast_cb::uniformPtr(sc.hcDownPartials()) + col;
                    float raw = 0.0f;
#pragma unroll 1
                    for (int pi = 0; pi < 16; ++pi)
                        raw = device_fp32_contract::add(raw, __uint_as_float(fast_cb::loadG32<false>(dp + pi * 256)));
                    if (bid == 0 && hc.raw_down_out) hc.raw_down_out[col] = raw;
                    const float scaled = raw * 0.25f;
                    const float val = scaled * (1.0f / (1.0f + expf(-scaled)));
                    if (__builtin_expect(!isfinite(val), 0)) __builtin_trap();
                    if (bid == 0 && hc.activated_down_out) hc.activated_down_out[col] = val;
                    quantizeTwoTermBlock32ToLdsWithMeta(val, lds_p, lds_pm, lds_r, lds_rm, sg0, wl0);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                const int ch0 = __builtin_amdgcn_readfirstlane((bid < 8) ? (bid << 6) : (512 + ((bid - 8) << 5)));
                const int n_ch = __builtin_amdgcn_readfirstlane((bid < 8) ? 64 : 32);
                const int up_br = __builtin_amdgcn_readfirstlane(wave >> 2);
                const int up_ks = __builtin_amdgcn_readfirstlane(wave & 3);
                const int up_bk0 = up_ks << 1;
                if (lane < n_ch)
                {
                    const int col = up_br * 2048 + ch0 + lane;
                    float tp0 = 0.0f, tr0 = 0.0f, tp1 = 0.0f, tr1 = 0.0f;
                    const int up_cb = __builtin_amdgcn_readfirstlane(static_cast<int>(hc.hc_up.quantised.codebook_id));
                    auto evalPair = [&]<int CB>() __attribute__((always_inline)) {
                        const auto up = fast_cb::hoistUniformPlanes(hc.hc_up.quantised, 8192u);
                        auto one = [&](int b, float &tp, float &tr) __attribute__((always_inline)) {
                            const std::size_t lin = static_cast<std::size_t>(b) * 8192u + static_cast<std::size_t>(col);
                            const auto raw = fast_cb::prefetchFastBlock<CB, true, 0>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi_or_min = 0.0f;
                            fast_cb::decodeFastBlock<CB, 0>(raw, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi_or_min, static_cast<std::uint32_t>(b));
                            tp = fast_cb::fastBlockContributionSingleRow<CB>(w, s_lo, s_hi_or_min, lds_p_i4[b << 1], lds_p_i4[(b << 1) | 1], lds_pm[b]);
                            tr = fast_cb::fastBlockContributionSingleRow<CB>(w, s_lo, s_hi_or_min, lds_r_i4[b << 1], lds_r_i4[(b << 1) | 1], lds_rm[b]);
                        };
                        one(up_bk0, tp0, tr0);
                        one(up_bk0 + 1, tp1, tr1);
                    };
                    if (up_cb == 19) evalPair.template operator()<19>();
                    else if (up_cb == 8) evalPair.template operator()<8>();
                    else if (up_cb == 7) evalPair.template operator()<7>();
                    else evalPair.template operator()<5>();
                    const int br_base = up_br * 7 * kUpColStride + lane;
                    if (up_ks == 0)
                    {
                        lds_tp[br_base] = device_fp32_contract::add(tp0, tp1);
                        lds_tr[br_base] = device_fp32_contract::add(tr0, tr1);
                    }
                    else
                    {
                        lds_tp[br_base + (up_ks * 2 - 1) * kUpColStride] = tp0;
                        lds_tp[br_base + (up_ks * 2) * kUpColStride] = tp1;
                        lds_tr[br_base + (up_ks * 2 - 1) * kUpColStride] = tr0;
                        lds_tr[br_base + (up_ks * 2) * kUpColStride] = tr1;
                    }
                }
                float ep_n0 = 0.0f, ep_n1 = 0.0f, ep_n2 = 0.0f, ep_n3 = 0.0f;
                if (tid < n_ch)
                {
                    const float *nr = fast_cb::uniformPtr(hc.normalized_out) + (ch0 + tid);
                    ep_n0 = __uint_as_float(fast_cb::loadG32<false>(nr));
                    ep_n1 = __uint_as_float(fast_cb::loadG32<false>(nr + 2048));
                    ep_n2 = __uint_as_float(fast_cb::loadG32<false>(nr + 4096));
                    ep_n3 = __uint_as_float(fast_cb::loadG32<false>(nr + 6144));
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < n_ch)
                {
                    const int ch = ch0 + tid;
                    float lg[4];
#pragma unroll
                    for (int br = 0; br < 4; ++br)
                    {
                        const int base = br * 7 * kUpColStride + tid;
                        float sp = lds_tp[base], sr = lds_tr[base];
#pragma unroll
                        for (int s = 1; s < 7; ++s)
                        {
                            sp = device_fp32_contract::add(sp, lds_tp[base + s * kUpColStride]);
                            sr = device_fp32_contract::add(sr, lds_tr[base + s * kUpColStride]);
                        }
                        lg[br] = device_fp32_contract::add(sp, sr);
                        if (hc.read_logits_out != nullptr)
                            hc.read_logits_out[br * 2048 + ch] = lg[br];
                    }
                    float m = 0.0f;
                    m = appendReadBranch0ULP(m, lg[0], ep_n0);
                    m = appendReadBranch0ULP(m, lg[1], ep_n1);
                    m = appendReadBranch0ULP(m, lg[2], ep_n2);
                    m = appendReadBranch0ULP(m, lg[3], ep_n3);
                    m *= 0.25f;
                    hc.mixed_out[ch] = m;
                    if constexpr (WriteGlobalMixedQ8)
                    {
                        quantizeBlock32Exact<MoEMixedReciprocal>(
                            m, sc.mixed_q8, sc.mixed_meta, static_cast<std::size_t>(ch), static_cast<std::size_t>(ch >> 5));
                    }
                }
                if (hc.injection.encoding != WeightEncoding::Absent && hc.injection_out != nullptr &&
                    bid >= 8 && bid < 12)
                {
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const int inj_col = bid - 8;
                    if (inj_is_q8)
                    {
                        if (tid < 256)
                        {
                            const auto up_i = fast_cb::hoistUniformPlanes(hc.injection.quantised, 4u);
                            const std::uint32_t lin = static_cast<std::uint32_t>(tid) * 4u + static_cast<std::uint32_t>(inj_col);
                            const uint4 w0 = fast_cb::loadG4<true>(up_i.payload + (static_cast<std::size_t>(lin) << 5u));
                            const uint4 w1 = fast_cb::loadG4<true>(up_i.payload + ((static_cast<std::size_t>(lin) << 5u) | 16u));
                            const std::uint16_t sv = fast_cb::loadG16<false>(static_cast<const std::uint16_t *>(up_i.scales) + lin);
                            const int4 a0 = fast_cb::loadActInt4(norm_q8 + static_cast<std::size_t>(tid) * 32u);
                            const int4 a1 = fast_cb::loadActInt4(norm_q8 + static_cast<std::size_t>(tid) * 32u + 16u);
                            int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
                            d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                            d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                            d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                            d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                            d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                            d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                            d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                            lds_buf[tid] = device_native_quantised_contract::singleScaleBlock(
                                d, __half2float(__ushort_as_half(sv)), norm_meta[tid].x);
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        if (tid < 16)
                        {
                            float psum = 0.0f;
                            const int b0 = tid << 4;
#pragma unroll
                            for (int j = 0; j < 16; ++j)
                                psum = device_fp32_contract::add(psum, lds_buf[b0 + j]);
                            lds_buf[tid] = psum;
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        if (tid == 0)
                        {
                            float acc = 0.0f;
#pragma unroll
                            for (int p = 0; p < 16; ++p)
                                acc = device_fp32_contract::add(acc, lds_buf[p]);
                            hc.injection_out[inj_col] = acc;
                        }
                    }
                    else
                    {
                        const float *x_g = fast_cb::uniformPtr(hc.normalized_out);
                        const float *w_g = fast_cb::uniformPtr(
                            static_cast<const float *>(hc.injection.floating_weights) +
                            static_cast<std::size_t>(inj_col) * 8192u);
                        float psum = 0.0f;
                        if (tid < 256)
                        {
                            for (int k = tid; k < 8192; k += 256)
                                psum += __uint_as_float(fast_cb::loadG32<false>(x_g + k)) *
                                        __uint_as_float(fast_cb::loadG32<false>(w_g + k));
                            lds_buf[tid] = psum;
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        if (tid < 128) lds_buf[tid] += lds_buf[tid + 128];
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        if (tid < 64) lds_buf[tid] += lds_buf[tid + 64];
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        if (tid < 64)
                        {
                            float v = lds_buf[tid];
#pragma unroll
                            for (int st = 32; st > 0; st >>= 1)
                            {
                                const float partner = __shfl_down(v, st, 64);
                                if (tid < st) v += partner;
                            }
                            if (tid == 0) hc.injection_out[inj_col] = v;
                        }
                    }
                }
            }
            gridBarrier1024<true, true>(sc.bar, grid_size, bp_m1, true);
            barrier_phase = WriteGlobalMixedQ8 ? 5u : 4u;
            return;
        }
        }
#endif

        // Phase 1: BranchRMSNorm + exact SingleQ8 (with sum32 in norm_meta.y for Q4_K/Q5_K!)
#pragma unroll 1
        for (int task = bid; task < total_branches; task += gdim)
        {
            const int row = task >> 2, branch = task & 3;
            const std::size_t base = static_cast<std::size_t>(task) * static_cast<std::size_t>(H);
            const float *branch_gain = fast_cb::uniformPtr(
                hc.norm_gain + static_cast<std::size_t>(branch) * static_cast<std::size_t>(H));
            if (hc.has_previous_write)
            {
                const float gate = qwen4exp::branch_norm_native::residualGate(
                    __uint_as_float(fast_cb::loadG32<false>(hc.prev_write_gates + task)));
                const float *res = hc.prev_write_residual + base;
                const float *blk = hc.prev_write_block + static_cast<std::size_t>(row) * static_cast<std::size_t>(H);
                float *dst = hc.trunk_out + base;
#pragma unroll 1
                for (int q = tid; q < quads; q += kThreads1024)
                {
                    const uint4 rvu = fast_cb::loadG4<false>(res + (q << 2));
                    const uint4 bvu = fast_cb::loadG4<false>(blk + (q << 2));
                    reinterpret_cast<float4 *>(dst)[q] = float4{
                        qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.x), gate, __uint_as_float(bvu.x)),
                        qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.y), gate, __uint_as_float(bvu.y)),
                        qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.z), gate, __uint_as_float(bvu.z)),
                        qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.w), gate, __uint_as_float(bvu.w))};
                }
                workgroupJoin<WorkgroupJoinMemory::GlobalAndLDS>();
            }
            float partial = 0.0f;
            if (tid < 256)
            {
                const float *src = hc.trunk_out + base;
#pragma unroll 1
                for (int ch = tid; ch < H; ch += 256)
                {
                    const float v = src[ch];
                    partial = fmaf(v, v, partial);
                }
            }
            (void)qwen4exp::branch_norm_native::squareSum<
                qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                partial, lds_buf, static_cast<unsigned>(tid), tid < 256);
            const float inv = qwen4exp::branch_norm_native::normalizationInverse(lds_buf[0], H, hc.hc_eps);
            const float *src = hc.trunk_out + base;
#pragma unroll 1
            for (int q = tid; q < quads; q += kThreads1024)
            {
                const uint4 svu = fast_cb::loadG4<false>(src + (q << 2));
                const uint4 gu = fast_cb::loadG4<false>(branch_gain + (q << 2));
                const float4 nv4{
                    qwen4exp::branch_norm_native::normalizedElement(__uint_as_float(svu.x), inv, __uint_as_float(gu.x)),
                    qwen4exp::branch_norm_native::normalizedElement(__uint_as_float(svu.y), inv, __uint_as_float(gu.y)),
                    qwen4exp::branch_norm_native::normalizedElement(__uint_as_float(svu.z), inv, __uint_as_float(gu.z)),
                    qwen4exp::branch_norm_native::normalizedElement(__uint_as_float(svu.w), inv, __uint_as_float(gu.w))};
                reinterpret_cast<float4 *>(hc.normalized_out + base)[q] = nv4;
                quantizeQuad8LaneExact(
                    nv4, norm_q8 + base + static_cast<std::size_t>(q << 2),
                    norm_meta, (base >> 5) + static_cast<std::size_t>(q >> 3), q & 7);
            }
            if (task + gdim < total_branches)
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
        gridBarrier1024<true, true>(sc.bar, grid_size, barrier_phase, bid < total_branches);

        // Phase 2a: All-CU Split-K HC_Down [R, 4*H] for any hc_down in {5, 7, 8, 19}
        const int blocks4h = __builtin_amdgcn_readfirstlane((4 * H) >> 5);
        const int blocks_r = __builtin_amdgcn_readfirstlane(R >> 5);
        const int down_kb = __builtin_amdgcn_readfirstlane(
            (hc.hc_down.k_partitions > 0)
                ? ((hc.hc_down.k_partitions > blocks4h) ? blocks4h : hc.hc_down.k_partitions)
                : 1);
        const int down_stride = __builtin_amdgcn_readfirstlane(ceilDivSmall1024(blocks4h, down_kb));
        const int actual_parts = __builtin_amdgcn_readfirstlane(ceilDivSmall1024(blocks4h, down_stride));
        const int parts_out = __builtin_amdgcn_readfirstlane(
            (actual_parts <= kMaxSplitKDown) ? actual_parts : 1);
        {
            float *partials_dst = sc.hcDownPartials();
            const int total_pc = parts_out * R;
            const auto *nq_i4 = reinterpret_cast<const int4 *>(fast_cb::uniformPtr(norm_q8));
            const float2 *nm_p = fast_cb::uniformPtr(norm_meta);
            const int pc0 = __builtin_amdgcn_readfirstlane((bid * total_pc) / gdim);
            const int pc1 = __builtin_amdgcn_readfirstlane(((bid + 1) * total_pc) / gdim);
            const int pc_cnt = pc1 - pc0;
            if (__builtin_expect(parts_out == actual_parts && down_stride == 16 && pc_cnt <= 128, 1))
            {
                // All 56 CUs active: 8 groups of 128 lanes evaluate 2 blocks each (16 blocks/part in parallel!).
                const int wg = tid >> 7;      // 0..7
                const int pc_loc = tid & 127; // 0..pc_cnt-1
                const bool active = (pc_loc < pc_cnt);
                const int pc = pc0 + (active ? pc_loc : 0);
                const int p_slot = pc / R;
                const int col = pc - p_slot * R;
                const int b_base = (p_slot << 4) + (wg << 1);
                const bool down_is_q8 =
                    (__builtin_amdgcn_readfirstlane(static_cast<int>(hc.hc_down.quantised.codebook_id)) == 19);
#pragma unroll 1
                for (int row = 0; row < live; row += 2)
                {
                    const bool has1 = (row + 1 < live);
                    const int row1 = has1 ? (row + 1) : row;
                    if (active)
                    {
#pragma unroll 1
                        for (int j = 0; j < 2; ++j)
                        {
                            const int b_cur = b_base + j;
                            const std::size_t m0 =
                                static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks4h) +
                                static_cast<std::size_t>(b_cur);
                            const std::size_t m1 =
                                static_cast<std::size_t>(row1) * static_cast<std::size_t>(blocks4h) +
                                static_cast<std::size_t>(b_cur);
                            float t0 = 0.0f, t1 = 0.0f;
                            if (down_is_q8)
                                evalFlexBlockPairRows<19>(
                                    hc.hc_down.quantised, b_cur, col, static_cast<std::uint32_t>(R), has1,
                                    nq_i4, nm_p, m0, m1, decoder, t0, t1);
                            else
                                evalQ4568BlockPairRuntime(
                                    hc.hc_down.quantised, b_cur, col, static_cast<std::uint32_t>(R), has1,
                                    nq_i4, nm_p, m0, m1, decoder, t0, t1);
                            lds_buf[((wg << 1) + j) * 128 + pc_loc] = t0;
                            if (has1)
                                lds_buf[(16 + (wg << 1) + j) * 128 + pc_loc] = t1;
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (tid < pc_cnt)
                    {
                        float part0 = 0.0f;
#pragma unroll 1
                        for (int bi = 0; bi < 16; ++bi)
                            part0 = device_fp32_contract::add(part0, lds_buf[bi * 128 + tid]);
                        const int pc_w = pc0 + tid;
                        const int p_w = pc_w / R;
                        const int c_w = pc_w - p_w * R;
                        partials_dst[(static_cast<std::size_t>(row) * static_cast<std::size_t>(parts_out) +
                                      static_cast<std::size_t>(p_w)) * static_cast<std::size_t>(R) +
                                     static_cast<std::size_t>(c_w)] = part0;
                        if (has1)
                        {
                            float part1 = 0.0f;
#pragma unroll 1
                            for (int bi = 0; bi < 16; ++bi)
                                part1 = device_fp32_contract::add(part1, lds_buf[(16 + bi) * 128 + tid]);
                            partials_dst[(static_cast<std::size_t>(row1) * static_cast<std::size_t>(parts_out) +
                                          static_cast<std::size_t>(p_w)) * static_cast<std::size_t>(R) +
                                         static_cast<std::size_t>(c_w)] = part1;
                        }
                    }
                    if (row + 2 < live)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
            else
            {
#pragma unroll 1
                for (int pc = bid * kThreads1024 + tid; pc < total_pc; pc += gdim * kThreads1024)
                {
                    const int p_slot = pc / R;
                    const int col = pc - p_slot * R;
                    const int p_begin = (parts_out == actual_parts) ? p_slot : 0;
                    const int p_end = (parts_out == actual_parts) ? (p_slot + 1) : actual_parts;
#pragma unroll 1
                    for (int row = 0; row < live; ++row)
                    {
                        float tot = 0.0f;
#pragma unroll 1
                        for (int p = p_begin; p < p_end; ++p)
                        {
                            const int b0 = p * down_stride;
                            const int b1 = (b0 + down_stride < blocks4h) ? (b0 + down_stride) : blocks4h;
                            float part = 0.0f;
#pragma unroll 1
                            for (int b = b0; b < b1; ++b)
                            {
                                const std::size_t m0 =
                                    static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks4h) +
                                    static_cast<std::size_t>(b);
                                const float term = evalQ4568BlockRuntime(
                                    hc.hc_down.quantised, b, col, static_cast<std::uint32_t>(R),
                                    nq_i4[m0 << 1], nq_i4[(m0 << 1) | 1], nm_p[m0], decoder);
                                part = device_fp32_contract::add(part, term);
                            }
                            tot = device_fp32_contract::add(tot, part);
                        }
                        partials_dst[(static_cast<std::size_t>(row) * static_cast<std::size_t>(parts_out) +
                                      static_cast<std::size_t>(p_slot)) * static_cast<std::size_t>(R) +
                                     static_cast<std::size_t>(col)] = tot;
                    }
                }
            }
        }

        // Phase 2b: Optional HC Injection [4, 4*H] for any NativeQuantised {5,7,8,19} OR FP32/FP16/BF16!
        if (hc.injection_out != nullptr && hc.injection.n > 0)
        {
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (hc.injection.encoding == WeightEncoding::NativeQuantised)
            {
                const int inj_n = __builtin_amdgcn_readfirstlane(hc.injection.n);
                const int inj_k = __builtin_amdgcn_readfirstlane(hc.injection.k);
                const int inj_blks = inj_k >> 5;
                const int inj_kb = __builtin_amdgcn_readfirstlane(
                    (hc.injection.k_partitions > 0)
                        ? ((hc.injection.k_partitions > inj_blks) ? inj_blks : hc.injection.k_partitions)
                        : 1);
                const int inj_stride = __builtin_amdgcn_readfirstlane(ceilDivSmall1024(inj_blks, inj_kb));
                const int inj_parts = __builtin_amdgcn_readfirstlane(ceilDivSmall1024(inj_blks, inj_stride));
                const int total_tasks = live * inj_n;
                const auto *nq_i4 = reinterpret_cast<const int4 *>(fast_cb::uniformPtr(norm_q8));
                const float2 *nm_p = fast_cb::uniformPtr(norm_meta);
#pragma unroll 1
                for (int task = bid; task < total_tasks; task += gdim)
                {
                    const int row = task / inj_n;
                    const int col = task - row * inj_n;
                    for (int p = tid; p < inj_parts; p += kThreads1024)
                    {
                        float psum = 0.0f;
                        const int b0 = p * inj_stride;
                        const int b1 = (b0 + inj_stride < inj_blks) ? (b0 + inj_stride) : inj_blks;
#pragma unroll 1
                        for (int b = b0; b < b1; ++b)
                        {
                            const std::size_t moff =
                                static_cast<std::size_t>(row) * static_cast<std::size_t>(inj_blks) +
                                static_cast<std::size_t>(b);
                            const float term = evalQ4568BlockRuntime(
                                hc.injection.quantised, b, col, static_cast<std::uint32_t>(inj_n),
                                nq_i4[moff << 1], nq_i4[(moff << 1) | 1], nm_p[moff], decoder);
                            psum = device_fp32_contract::add(psum, term);
                        }
                        lds_buf[p] = psum;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (tid == 0)
                    {
                        float tot = 0.0f;
                        for (int pi = 0; pi < inj_parts; ++pi)
                            tot = device_fp32_contract::add(tot, lds_buf[pi]);
                        hc.injection_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(inj_n) +
                                         static_cast<std::size_t>(col)] = tot;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
            else
            {
                fallbackInjectionPrefix1024(hc, sc, live, lds_buf, tid);
            }
        }
        gridBarrier1024<true, true>(sc.bar, grid_size, barrier_phase, true);

        // Phase 3a: Fold hcDownPartials + /4-SiLU + TwoTermQ8 (with exact sum32 in meta.y!)
        {
            const int sg = tid >> 5;
            const int wl = tid & 31;
            std::int8_t *down_p = sc.downP();
            float2 *down_p_meta = sc.downPMeta();
            std::int8_t *down_r = sc.downR();
            float2 *down_r_meta = sc.downRMeta();
#pragma unroll 1
            for (int row = 0; row < live; ++row)
            {
#pragma unroll 1
                for (int rb = bid + sg * gdim; rb < blocks_r; rb += gdim * 32)
                {
                    const int b = row * blocks_r + rb;
                    const int col = (rb << 5) + wl;
                    const std::size_t off = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                    const float *dp = fast_cb::uniformPtr(sc.hcDownPartials()) +
                        static_cast<std::size_t>(row) * static_cast<std::size_t>(parts_out) * static_cast<std::size_t>(R) + col;
                    float raw = 0.0f;
#pragma unroll 1
                    for (int p = 0; p < parts_out; ++p)
                        raw = device_fp32_contract::add(raw, __uint_as_float(fast_cb::loadG32<false>(
                            dp + static_cast<std::size_t>(p) * static_cast<std::size_t>(R))));
                    if (hc.raw_down_out) hc.raw_down_out[off] = raw;
                    const float scaled = raw * 0.25f;
                    const float value = scaled * (1.0f / (1.0f + expf(-scaled)));
                    if (hc.activated_down_out) hc.activated_down_out[off] = value;

                    if (!isfinite(value)) __builtin_trap();
                    const float ps = fastCanonicalQ8Scale(max32Prefix1024(fabsf(value)));
                    const int pq = rocm::decode_equivalent::quantizeQ8(value, 1.0f / ps);
                    down_p[off] = static_cast<std::int8_t>(pq);
                    int psum = pq;
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1) psum += __shfl_xor(psum, m, 32);
                    if (wl == 0) down_p_meta[b] = make_float2(ps, static_cast<float>(psum));

                    const float res = device_fp32_contract::add(
                        value, -device_fp32_contract::multiply(ps, static_cast<float>(pq)));
                    if (!isfinite(res)) __builtin_trap();
                    const float rs = fastCanonicalQ8Scale(max32Prefix1024(fabsf(res)));
                    const int rq = rocm::decode_equivalent::quantizeQ8(res, 1.0f / rs);
                    down_r[off] = static_cast<std::int8_t>(rq);
                    int rsum = rq;
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1) rsum += __shfl_xor(rsum, m, 32);
                    if (wl == 0) down_r_meta[b] = make_float2(rs, static_cast<float>(rsum));
                }
            }
        }
        gridBarrier1024<true, true>(sc.bar, grid_size, barrier_phase, true);

        // Phase 3b: All-CU TwoTermQ8 HC_Up [4*H, R] + exact ResidualRead -> mixed_out
        {
            const auto *dp_i4 = reinterpret_cast<const int4 *>(fast_cb::uniformPtr(sc.downP()));
            const auto *dr_i4 = reinterpret_cast<const int4 *>(fast_cb::uniformPtr(sc.downR()));
            const float2 *dpm = fast_cb::uniformPtr(sc.downPMeta());
            const float2 *drm = fast_cb::uniformPtr(sc.downRMeta());
            const float *norm_base = fast_cb::uniformPtr(hc.normalized_out);
            const int ch0 = __builtin_amdgcn_readfirstlane((bid * H) / gdim);
            const int ch1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / gdim);
            const int n_ch = ch1 - ch0;
            if (__builtin_expect(blocks_r == 8 && n_ch > 0 && n_ch <= 64, 1))
            {
                // All 56 CUs active: 16 groups of 64 lanes = 4 branches x 4 block-pairs (all 8 blocks in parallel!).
                constexpr int kUpStride = 64;
                float *lds_tp = lds_buf;                  // 4 * 8 * 64 = 2048 floats
                float *lds_tr = lds_buf + 4 * 8 * kUpStride; // 2048 floats
                const int up_grp = tid >> 6; // 0..15
                const int up_lane = tid & 63;
                const int up_br = up_grp >> 2;  // 0..3
                const int up_ks = up_grp & 3;   // 0..3
                const int up_bk0 = up_ks << 1;  // 0, 2, 4, 6
                const bool ch_ok = (up_lane < n_ch);
                const int col = up_br * H + ch0 + (ch_ok ? up_lane : 0);
#pragma unroll 1
                for (int row = 0; row < live; ++row)
                {
                    if (ch_ok)
                    {
#pragma unroll 1
                        for (int j = 0; j < 2; ++j)
                        {
                            const int b_cur = up_bk0 + j;
                            const std::size_t m_cur =
                                static_cast<std::size_t>(row) * 8u + static_cast<std::size_t>(b_cur);
                            float tp = 0.0f, tr = 0.0f;
                            evalQ4568TwoTermBlockRuntime(
                                hc.hc_up.quantised, b_cur, col, static_cast<std::uint32_t>(4 * H),
                                dp_i4, dpm, dr_i4, drm, m_cur, decoder, tp, tr);
                            const int off_lds = (up_br * 8 + b_cur) * kUpStride + up_lane;
                            lds_tp[off_lds] = tp;
                            lds_tr[off_lds] = tr;
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (tid < n_ch)
                    {
                        const int ch = ch0 + tid;
                        const std::size_t row4 = static_cast<std::size_t>(row) * static_cast<std::size_t>(4 * H);
                        float mixed = 0.0f;
#pragma unroll 1
                        for (int br = 0; br < 4; ++br)
                        {
                            const int bbase = br * 8 * kUpStride + tid;
                            float sp = 0.0f, sr = 0.0f;
#pragma unroll 1
                            for (int b = 0; b < 8; ++b)
                            {
                                sp = device_fp32_contract::add(sp, lds_tp[bbase + b * kUpStride]);
                                sr = device_fp32_contract::add(sr, lds_tr[bbase + b * kUpStride]);
                            }
                            const float v = device_fp32_contract::add(sp, sr);
                            const int c_out = br * H + ch;
                            if (hc.read_logits_out)
                                hc.read_logits_out[row4 + static_cast<std::size_t>(c_out)] = v;
                            const float nv = __uint_as_float(fast_cb::loadG32<false>(
                                norm_base + row4 + static_cast<std::size_t>(c_out)));
                            mixed = appendReadBranch0ULP(mixed, v, nv);
                        }
                        hc.mixed_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(H) +
                                     static_cast<std::size_t>(ch)] = mixed * 0.25f;
                    }
                    if (row + 1 < live)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
            else
            {
                const int total_ch = live * H;
#pragma unroll 1
                for (int idx = bid * kThreads1024 + tid; idx < total_ch; idx += gdim * kThreads1024)
                {
                    const int row = idx / H;
                    const int ch = idx - row * H;
                    const std::size_t row4 = static_cast<std::size_t>(row) * static_cast<std::size_t>(4 * H);
                    float mixed = 0.0f;
#pragma unroll 1
                    for (int br = 0; br < 4; ++br)
                    {
                        const int col = br * H + ch;
                        float sp = 0.0f, sr = 0.0f;
#pragma unroll 1
                        for (int b = 0; b < blocks_r; ++b)
                        {
                            const std::size_t moff =
                                static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks_r) +
                                static_cast<std::size_t>(b);
                            float tp = 0.0f, tr = 0.0f;
                            evalQ4568TwoTermBlockRuntime(
                                hc.hc_up.quantised, b, col, static_cast<std::uint32_t>(4 * H),
                                dp_i4, dpm, dr_i4, drm, moff,
                                decoder, tp, tr);
                            sp = device_fp32_contract::add(sp, tp);
                            sr = device_fp32_contract::add(sr, tr);
                        }
                        const float v = device_fp32_contract::add(sp, sr);
                        if (hc.read_logits_out)
                            hc.read_logits_out[row4 + static_cast<std::size_t>(col)] = v;
                        const float nv = __uint_as_float(fast_cb::loadG32<false>(norm_base + row4 + static_cast<std::size_t>(col)));
                        mixed = appendReadBranch0ULP(mixed, v, nv);
                    }
                    hc.mixed_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(H) +
                                 static_cast<std::size_t>(ch)] = mixed * 0.25f;
                }
            }
        }
        gridBarrier1024<true, true>(sc.bar, grid_size, barrier_phase, true);

        // Phase 3c: Optional Global mixed_q8 / mixed_meta Emission
        if constexpr (WriteGlobalMixedQ8)
        {
            const int total_h_blks = live * (H >> 5);
            const int sg = tid >> 5, wl = tid & 31;
#pragma unroll 1
            for (int base = 0; base < total_h_blks; base += gdim * 32)
            {
                const int b = base + sg * gdim + bid;
                if (b < total_h_blks)
                {
                    const std::size_t off = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                    const float m = __uint_as_float(fast_cb::loadG32<false>(hc.mixed_out + off));
                    quantizeBlock32Exact<MoEMixedReciprocal>(m, sc.mixed_q8, sc.mixed_meta, off, static_cast<std::size_t>(b));
                }
            }
            gridBarrier1024<true, true>(sc.bar, grid_size, barrier_phase, true);
        }
    }

} // namespace llaminar2::rocm::grouped_verifier::fast_cb_extra

#endif // defined(__HIPCC__)

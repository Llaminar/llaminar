/**
 * @file ROCmGroupedVerifierHCFFNCompact8.hip.inc
 * @brief L1I-compact, 0-spill, PRIV=0, RMax=8 persistent cooperative MI50
 *        megakernel for canonical QFN grouped MTP verification (`M <= 8`, `H = 2560`,
 *        `R = 320`, `E = 512`, `top_k = 10`, `gdim = 60`, `FP16` router, `direct_ok`).
 *
 * Key silicon advances (strictly preserving 0-ULP serial-M1 equivalence & 0B spills):
 *   - Prologue `NativeDecoder` guard (`kNeedsIQ`): omits `inv.iq_tables` loads when no
 *     IQ-grid codebook is instantiated, eliminating 16+ permanently-spilled SGPRs across
 *     all 7 phases (`-1.7 us` on `P1-3` alone).
 *   - Phases 1..3: `executeVerifierHCPrefix1024Compact8<false, true, true>` defers `FP32`
 *     Injection to Phase 7 idle `waves 4..7` (`0.00 us` critical path).
 *   - Phase 4a: 1-pass LDS-W broadcast FP16 router (`wave < nl`) overlapping `SharedGateDot`
 *     and `mixed_q8` on free `waves 12..15`.
 *   - Phase 4bc: Cached-`(bk,bi)` `selectExact512Wave1PerRow` + 0-LDS `orderedRouteKey32ToFloat`
 *     + 8-bucket descending LPT ActiveDir on CTA 0 || single-pass Shared GU on CTAs 1..59.
 *   - Phase 5 (`P5_RoutedGU`): Double-buffered 1-barrier/tile `lds_fold[2]` + `dyn_tile_pair[2]`
 *     (`3 -> 1` `s_barrier`s/tile for `cnt <= 4`), hoisted `r_p/r_s/d0/m0/d1/m1` `Q4_K` fast
 *     paths (`cnt == 1` 5-in-flight burst, `cnt == 2` `Pipe = 2`, `cnt >= 3` `NoD8 Pipe = 2`),
 *     and hoisted `SbMode = 2` across all 12 fast codebooks with a single cold `SbMode = -1`
 *     non-superblock path.
 *   - Phase 6 (`P6_Down`): Wave64 `Batch = 1` always-LDS Direct Down with `ShDn` first
 *     (zero heavy tail), hoisted `Q5_K` `cnt == 1` `Pipe = 3` + `cnt >= 2` `Pipe = 1`
 *     (`536 GB/s`, `0` spills), `Pipe = 2` on `Q5_0`/`Q8_0`/`IQ4_NL`/`Q2_0`/`IQ4_XS`/`Q4_K`,
 *     and compact `Pipe = 1` on `SharedDown`/`Q6_K`/`IQ3_XXS`/`IQ2_S`.
 *   - Phase 7 (`P7_Fold`): Single-pass `waves 8..15` 4-wide deterministic ascending RouteFold +
 *     SharedGateAdd || deferred FP32 Injection (`waves 4..7`) || shard validation (`waves 0..3`).
 */
#pragma once

#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFN1024Common.hip.inc"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifier1024Dense.cuh"
#include "kernels/rocm/common/ROCmKernargField.h"

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
    /** @brief Non-nested single-row GEMV helper for Shared Gate+Up (`SbMode` fixed at compile time). */
    template <int FixedCB, int kSb>
    __device__ __forceinline__ float runSharedGULoopCompact8(
        const fast_cb::UniformMatrixPlanes &up,
        int b0,
        int b1,
        int col,
        const int4 *__restrict__ rx_q8_i4,
        const float2 *__restrict__ rx_meta,
        const rocm_q8_residual::NativeDecoder &decoder) noexcept
    {
        float acc = 0.0f;
        fast_cb::HoistedSuperblock hsb{};
        if constexpr (kSb == 2)
        {
            hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(b1),
                static_cast<std::uint32_t>(col));
        }
        if constexpr (fast_cb::kHasSuperblockLayout<FixedCB>)
        {
#pragma unroll 1
            for (int b = b0; b < b1; ++b)
            {
                const auto raw = fast_cb::prefetchFastBlock<FixedCB, true, kSb>(
                    up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, kSb>(
                    acc, raw, up, lin, decoder, nullptr, nullptr,
                    [&]() __attribute__((always_inline)) { return rx_q8_i4[b * 2]; },
                    [&]() __attribute__((always_inline)) { return rx_q8_i4[b * 2 + 1]; },
                    [&]() __attribute__((always_inline)) { return rx_meta[b]; },
                    static_cast<std::uint32_t>(b), hsb);
            }
        }
        else
        {
            auto rA = fast_cb::prefetchFastBlock<FixedCB, true, kSb>(
                up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
#pragma unroll 1
            for (int b = b0; b + 1 < b1; ++b)
            {
                const auto rB = fast_cb::prefetchFastBlock<FixedCB, true, kSb>(
                    up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, kSb>(
                    acc, rA, up, lin, decoder, nullptr, nullptr,
                    [&]() __attribute__((always_inline)) { return rx_q8_i4[b * 2]; },
                    [&]() __attribute__((always_inline)) { return rx_q8_i4[b * 2 + 1]; },
                    [&]() __attribute__((always_inline)) { return rx_meta[b]; },
                    static_cast<std::uint32_t>(b), hsb);
                rA = rB;
            }
            const int blast = b1 - 1;
            const std::uint32_t lin = static_cast<std::uint32_t>(blast) * up.n + static_cast<std::uint32_t>(col);
            acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, kSb>(
                acc, rA, up, lin, decoder, nullptr, nullptr,
                [&]() __attribute__((always_inline)) { return rx_q8_i4[blast * 2]; },
                [&]() __attribute__((always_inline)) { return rx_q8_i4[blast * 2 + 1]; },
                [&]() __attribute__((always_inline)) { return rx_meta[blast]; },
                static_cast<std::uint32_t>(blast), hsb);
        }
        return acc;
    }

    /** @brief Lean single-pass 4-col Shared Gate+Up+SwiGLU for `M <= 8, H = 2560, actual_parts <= 16`. */
    template <int FixedCB>
    __device__ __forceinline__ void fusedSharedGateUp4ColCompact8(
        const DeviceNativeQuantisedMatrixDesc &gate_desc,
        const DeviceNativeQuantisedMatrixDesc &up_desc,
        int k_partitions,
        int col_base,
        int Fs,
        int r_count, // <= 8
        const std::int8_t *act_q8,
        const float2 *act_meta,
        const rocm_q8_residual::NativeDecoder &decoder,
        float *lds_fold,
        float *shared_raw_sw,
        float *shared_gate_scratch,
        float *shared_up_scratch) noexcept
    {
        constexpr int bpr = 80;
        const int tid = static_cast<int>(threadIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const bool is_up = __builtin_amdgcn_readfirstlane(wave >= 8) != 0;
        const int p_slot = __builtin_amdgcn_readfirstlane(wave & 7);
        const int lane = tid & 63;
        const int r_loc = lane >> 3;
        const int p_lane = (p_slot << 1) | ((lane >> 2) & 1);
        const int c_local = lane & 3;
        const int col = __builtin_amdgcn_readfirstlane(col_base) + c_local;
        const int kb = __builtin_amdgcn_readfirstlane(k_partitions);
        const int bpp = __builtin_amdgcn_readfirstlane((bpr + kb - 1) / kb);
        const int actual_parts = __builtin_amdgcn_readfirstlane((bpr + bpp - 1) / bpp);

        const bool r_act = (r_loc < r_count);
        const int src_row = r_act ? r_loc : 0;
        const auto up = fast_cb::hoistUniformPlanes(is_up ? up_desc : gate_desc, static_cast<std::uint32_t>(Fs));
        const auto *rx_q8_i4 = reinterpret_cast<const int4 *>(act_q8 + static_cast<std::size_t>(src_row) * 2560u);
        const float2 *rx_meta = act_meta + static_cast<std::size_t>(src_row) * 80u;

        const int b0 = p_lane * bpp;
        const int b1 = (b0 + bpp < bpr) ? (b0 + bpp) : bpr;
        float acc = 0.0f;

        if (r_act && p_lane < actual_parts && b0 < b1)
        {
            if constexpr (fast_cb::kHasSuperblockLayout<FixedCB>)
            {
                if (__builtin_expect(up.is_sb != 0u, 1))
                    acc = runSharedGULoopCompact8<FixedCB, 2>(up, b0, b1, col, rx_q8_i4, rx_meta, decoder);
                else
                    acc = runSharedGULoopCompact8<FixedCB, -1>(up, b0, b1, col, rx_q8_i4, rx_meta, decoder);
            }
            else
            {
                acc = runSharedGULoopCompact8<FixedCB, 0>(up, b0, b1, col, rx_q8_i4, rx_meta, decoder);
            }
        }
        if (r_act)
            lds_fold[(r_loc * 2 + (is_up ? 1 : 0)) * 64 + p_lane * 4 + c_local] = acc;
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

        if (tid < r_count * 4)
        {
            const int lr = tid >> 2;
            const int cl = tid & 3;
            const float *gp = lds_fold + (lr * 2 + 0) * 64 + cl;
            const float *up_p = lds_fold + (lr * 2 + 1) * 64 + cl;
            float run_g = 0.0f;
            float run_u = 0.0f;
            int pi = 0;
            for (; pi + 4 <= actual_parts; pi += 4)
            {
                float g0 = gp[(pi + 0) * 4], g1 = gp[(pi + 1) * 4], g2 = gp[(pi + 2) * 4], g3 = gp[(pi + 3) * 4];
                float u0 = up_p[(pi + 0) * 4], u1 = up_p[(pi + 1) * 4], u2 = up_p[(pi + 2) * 4], u3 = up_p[(pi + 3) * 4];
                asm volatile("" : "+v"(g0), "+v"(g1), "+v"(g2), "+v"(g3),
                                  "+v"(u0), "+v"(u1), "+v"(u2), "+v"(u3));
                run_g = rocm_native_quantised_accumulate_rn(run_g, g0);
                run_g = rocm_native_quantised_accumulate_rn(run_g, g1);
                run_g = rocm_native_quantised_accumulate_rn(run_g, g2);
                run_g = rocm_native_quantised_accumulate_rn(run_g, g3);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u0);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u1);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u2);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u3);
            }
            for (; pi < actual_parts; ++pi)
            {
                run_g = rocm_native_quantised_accumulate_rn(run_g, gp[pi * 4]);
                run_u = rocm_native_quantised_accumulate_rn(run_u, up_p[pi * 4]);
            }
            const std::size_t off = static_cast<std::size_t>(lr) * static_cast<std::size_t>(Fs) +
                                    static_cast<std::size_t>(col_base + cl);
            if (shared_gate_scratch) shared_gate_scratch[off] = run_g;
            if (shared_up_scratch) shared_up_scratch[off] = run_u;
            shared_raw_sw[off] = rocm::decode_equivalent::swigluValue(run_g, run_u);
        }
    }

    /**
     * @brief 40-CTA 8-wave (`4` row-pairs x `2` mats, `2` rows/wave) `Pipe = 3` L1D-shared (`aux=0`)
     *        `S32` Shared Gate+Up+SwiGLU from LDS-staged `p5_mixed_q8/meta` (0-ULP bit-identical).
     */
    __device__ __forceinline__ void fusedSharedGateUp4ColQ8Pipe3(
        const DeviceNativeQuantisedMatrixDesc &gate_desc,
        const DeviceNativeQuantisedMatrixDesc &up_desc,
        int col_base,
        int Fs,
        int live,
        const std::int8_t *act_q8,
        const float2 *act_meta,
        float *lds_fold,
        float *shared_raw_sw,
        float *shared_gate_scratch,
        float *shared_up_scratch) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        const int tid = static_cast<int>(threadIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;
        if (wave < 8)
        {
            const int rg = __builtin_amdgcn_readfirstlane(wave >> 1);    // 0..3 (row pair 2*rg, 2*rg+1)
            const bool is_up = __builtin_amdgcn_readfirstlane(wave & 1) != 0;
            const int p_lane = lane >> 2;                                // 0..15
            const int c_local = lane & 3;                                // 0..3
            const int col = __builtin_amdgcn_readfirstlane(col_base) + c_local;
            const int r0 = rg << 1;
            if (r0 < live)
            {
                const int rc = (live - r0 < 2) ? (live - r0) : 2;
                const auto up = fast_cb::hoistUniformPlanes(is_up ? up_desc : gate_desc, static_cast<std::uint32_t>(Fs));
                const auto *q8_i4 = reinterpret_cast<const int4 *>(act_q8 + static_cast<std::size_t>(r0) * 2560u);
                const float2 *rm = act_meta + static_cast<std::size_t>(r0) * 80u;
                const auto r_wp = fast_cb::makeSlcBufferRsrc(up.payload);
                const auto r_ws = fast_cb::makeSlcBufferRsrc(up.scales);
                const int b_base = p_lane * 5;
                float a0 = 0.0f, a1 = 0.0f;
                auto ld = [&](int bk, uint4 &w0, uint4 &w1, std::uint16_t &sv) __attribute__((always_inline)) {
                    const std::uint32_t lin = static_cast<std::uint32_t>(bk) * up.n + static_cast<std::uint32_t>(col);
                    w0 = fast_cb::loadBufL1D4(r_wp, lin << 5u);
                    w1 = fast_cb::loadBufL1D4(r_wp, (lin << 5u) | 16u);
                    const std::uint32_t sw = fast_cb::loadBufL1D32(r_ws, (lin & ~1u) << 1u);
                    sv = (lin & 1u) ? static_cast<std::uint16_t>(sw >> 16u) : static_cast<std::uint16_t>(sw & 0xFFFFu);
                };
                auto cs = [&](int bk, const uint4 &w0, const uint4 &w1, std::uint16_t sv) __attribute__((always_inline)) {
                    const float wsf = __half2float(__ushort_as_half(sv));
                    const int4 x00 = q8_i4[bk * 2], x01 = q8_i4[bk * 2 + 1];
                    int d0 = rocm_integer_contract::signedDot4(x00.x, static_cast<int>(w0.x), 0);
                    d0 = rocm_integer_contract::signedDot4(x00.y, static_cast<int>(w0.y), d0);
                    d0 = rocm_integer_contract::signedDot4(x00.z, static_cast<int>(w0.z), d0);
                    d0 = rocm_integer_contract::signedDot4(x00.w, static_cast<int>(w0.w), d0);
                    d0 = rocm_integer_contract::signedDot4(x01.x, static_cast<int>(w1.x), d0);
                    d0 = rocm_integer_contract::signedDot4(x01.y, static_cast<int>(w1.y), d0);
                    d0 = rocm_integer_contract::signedDot4(x01.z, static_cast<int>(w1.z), d0);
                    d0 = rocm_integer_contract::signedDot4(x01.w, static_cast<int>(w1.w), d0);
                    a0 = device_fp32_contract::add(a0, device_native_quantised_contract::singleScaleBlock(d0, wsf, rm[bk].x));
                    if (1 < rc)
                    {
                        const int4 x10 = q8_i4[160 + bk * 2], x11 = q8_i4[160 + bk * 2 + 1];
                        int d1 = rocm_integer_contract::signedDot4(x10.x, static_cast<int>(w0.x), 0);
                        d1 = rocm_integer_contract::signedDot4(x10.y, static_cast<int>(w0.y), d1);
                        d1 = rocm_integer_contract::signedDot4(x10.z, static_cast<int>(w0.z), d1);
                        d1 = rocm_integer_contract::signedDot4(x10.w, static_cast<int>(w0.w), d1);
                        d1 = rocm_integer_contract::signedDot4(x11.x, static_cast<int>(w1.x), d1);
                        d1 = rocm_integer_contract::signedDot4(x11.y, static_cast<int>(w1.y), d1);
                        d1 = rocm_integer_contract::signedDot4(x11.z, static_cast<int>(w1.z), d1);
                        d1 = rocm_integer_contract::signedDot4(x11.w, static_cast<int>(w1.w), d1);
                        a1 = device_fp32_contract::add(a1, device_native_quantised_contract::singleScaleBlock(d1, wsf, rm[80 + bk].x));
                    }
                };
                uint4 w0a{}, w0b{}, w1a{}, w1b{}, w2a{}, w2b{};
                std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u;
                ld(b_base + 0, w0a, w0b, s0);
                ld(b_base + 1, w1a, w1b, s1);
                ld(b_base + 2, w2a, w2b, s2);
                cs(b_base + 0, w0a, w0b, s0);
                ld(b_base + 3, w0a, w0b, s0);
                cs(b_base + 1, w1a, w1b, s1);
                ld(b_base + 4, w1a, w1b, s1);
                cs(b_base + 2, w2a, w2b, s2);
                cs(b_base + 3, w0a, w0b, s0);
                cs(b_base + 4, w1a, w1b, s1);
                float *dst = lds_fold + r0 * 128 + (is_up ? 64 : 0) + p_lane * 4 + c_local;
                dst[0] = a0;
                if (1 < rc)
                    dst[128] = a1;
            }
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (tid < live * 4)
        {
            const int lr = tid >> 2;
            const int cl = tid & 3;
            const float *gp = lds_fold + lr * 128 + cl;
            const float *up_p = lds_fold + lr * 128 + 64 + cl;
            float run_g = 0.0f, run_u = 0.0f;
#pragma unroll
            for (int pi = 0; pi < 16; pi += 4)
            {
                float g0 = gp[(pi + 0) * 4], g1 = gp[(pi + 1) * 4], g2 = gp[(pi + 2) * 4], g3 = gp[(pi + 3) * 4];
                float u0 = up_p[(pi + 0) * 4], u1 = up_p[(pi + 1) * 4], u2 = up_p[(pi + 2) * 4], u3 = up_p[(pi + 3) * 4];
                asm volatile("" : "+v"(g0), "+v"(g1), "+v"(g2), "+v"(g3),
                                  "+v"(u0), "+v"(u1), "+v"(u2), "+v"(u3));
                run_g = rocm_native_quantised_accumulate_rn(run_g, g0);
                run_g = rocm_native_quantised_accumulate_rn(run_g, g1);
                run_g = rocm_native_quantised_accumulate_rn(run_g, g2);
                run_g = rocm_native_quantised_accumulate_rn(run_g, g3);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u0);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u1);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u2);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u3);
            }
            const std::size_t off = static_cast<std::size_t>(lr) * static_cast<std::size_t>(Fs) +
                                    static_cast<std::size_t>(col_base + cl);
            if (shared_gate_scratch) shared_gate_scratch[off] = run_g;
            if (shared_up_scratch) shared_up_scratch[off] = run_u;
            shared_raw_sw[off] = rocm::decode_equivalent::swigluValue(run_g, run_u);
        }
#else
        (void)gate_desc; (void)up_desc; (void)col_base; (void)Fs; (void)live;
        (void)act_q8; (void)act_meta; (void)lds_fold; (void)shared_raw_sw;
        (void)shared_gate_scratch; (void)shared_up_scratch;
#endif
    }

    /**
     * @brief 40-CTA 10-wave (`5` blocks x `2` mats, ALL `live <= 8` rows/wave) single-load,
     *        single-decode `Q6_K` superblock Shared Gate+Up+SwiGLU overlapped behind
     *        `stageMixedAndIQToLds` (4x less `decodeQ6Word` VALU & L1D traffic, 0-ULP bit-identical).
     */
    template <typename StageWithAuxFn>
    __device__ __forceinline__ void fusedSharedGateUp4ColQ6K_10w(
        const DeviceNativeQuantisedMatrixDesc &gate_desc,
        const DeviceNativeQuantisedMatrixDesc &up_desc,
        int col_base,
        int Fs,
        int live,
        const std::int8_t *act_q8,
        const float2 *act_meta,
        float *lds_fold,
        float *shared_raw_sw,
        float *shared_gate_scratch,
        float *shared_up_scratch,
        StageWithAuxFn &&stage_with_aux) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int kRowStride = 644; // 2 mats * 320 + 4-float bank-conflict pad
        const int tid = static_cast<int>(threadIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;
        const int bi = __builtin_amdgcn_readfirstlane(wave >> 1);
        const bool is_up = __builtin_amdgcn_readfirstlane(wave & 1) != 0;
        const int p_lane = lane >> 2;
        const int c_local = lane & 3;
        const int bk = p_lane * 5 + bi;
        uint4 p0v{};
        uint2 p1v{};
        std::uint32_t sw = 0u;
        std::uint16_t df_h = 0u;
        std::uint32_t lin = 0u;
        stage_with_aux([&]() __attribute__((always_inline)) {
            if (wave < 10)
            {
                const auto up = fast_cb::hoistUniformPlanes(is_up ? up_desc : gate_desc, static_cast<std::uint32_t>(Fs));
                const std::uint32_t col_u = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(col_base) + c_local);
                const auto r_wp = fast_cb::makeSlcBufferRsrc(up.payload);
                const auto r_ws = fast_cb::makeSlcBufferRsrc(up.scales);
                const auto r_wm = fast_cb::makeSlcBufferRsrc(up.mins);
                const std::uint32_t sb = (static_cast<std::uint32_t>(bk) + up.sb_phase) >> 3u;
                lin = static_cast<std::uint32_t>(bk) * up.n + col_u;
                const std::uint32_t off = lin * 24u;
                p0v = fast_cb::loadBufL1D4(r_wp, off);
                p1v = fast_cb::loadBufL1D2(r_wp, off + 16u);
                sw = fast_cb::loadBufL1D32(r_ws, (lin & ~1u) << 1u);
                df_h = fast_cb::loadBufL1D16(r_wm, (sb * up.n + col_u) << 1u);
            }
        });
        if (wave < 10)
        {
            const std::uint16_t cw = (lin & 1u)
                ? static_cast<std::uint16_t>(sw >> 16u)
                : static_cast<std::uint16_t>(sw & 0xFFFFu);
            const float df = __half2float(__ushort_as_half(df_h));
            const float s_lo = device_fp32_contract::multiply(
                df, static_cast<float>(::llaminar2::native_quantised_q6_scale::low(cw)));
            const float s_hi = device_fp32_contract::multiply(
                df, static_cast<float>(::llaminar2::native_quantised_q6_scale::high(cw)));
            const std::int32_t w0 = fast_cb::decodeQ6Word(p0v.x, p1v.x & 0xFFu);
            const std::int32_t w1 = fast_cb::decodeQ6Word(p0v.y, (p1v.x >> 8u) & 0xFFu);
            const std::int32_t w2 = fast_cb::decodeQ6Word(p0v.z, (p1v.x >> 16u) & 0xFFu);
            const std::int32_t w3 = fast_cb::decodeQ6Word(p0v.w, (p1v.x >> 24u) & 0xFFu);
            const std::int32_t w4 = fast_cb::decodeQ6Word(p0v.x >> 4u, p1v.y & 0xFFu);
            const std::int32_t w5 = fast_cb::decodeQ6Word(p0v.y >> 4u, (p1v.y >> 8u) & 0xFFu);
            const std::int32_t w6 = fast_cb::decodeQ6Word(p0v.z >> 4u, (p1v.y >> 16u) & 0xFFu);
            const std::int32_t w7 = fast_cb::decodeQ6Word(p0v.w >> 4u, (p1v.y >> 24u) & 0xFFu);
            const auto *q8_i4 = reinterpret_cast<const int4 *>(act_q8);
            float *dst = lds_fold + (is_up ? 320 : 0) + p_lane * 20 + bi * 4 + c_local;
#pragma clang loop unroll(disable)
            for (int r = 0; r < live; ++r)
            {
                const int4 x00 = q8_i4[r * 160 + bk * 2];
                const int4 x01 = q8_i4[r * 160 + bk * 2 + 1];
                int dlo = rocm_integer_contract::signedDot4(x00.x, w0, 0);
                dlo = rocm_integer_contract::signedDot4(x00.y, w1, dlo);
                dlo = rocm_integer_contract::signedDot4(x00.z, w2, dlo);
                dlo = rocm_integer_contract::signedDot4(x00.w, w3, dlo);
                int dhi = rocm_integer_contract::signedDot4(x01.x, w4, 0);
                dhi = rocm_integer_contract::signedDot4(x01.y, w5, dhi);
                dhi = rocm_integer_contract::signedDot4(x01.z, w6, dhi);
                dhi = rocm_integer_contract::signedDot4(x01.w, w7, dhi);
                dst[r * kRowStride] = device_native_quantised_contract::dualScaleBlock(
                    dlo, dhi, s_lo, s_hi, act_meta[r * 80 + bk].x);
            }
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (tid < live * 4)
        {
            const int lr = tid >> 2;
            const int cl = tid & 3;
            const float *gp = lds_fold + lr * kRowStride + cl;
            const float *up_p = gp + 320;
            float run_g = 0.0f, run_u = 0.0f;
#pragma clang loop unroll(disable)
            for (int pi = 0; pi < 16; ++pi)
            {
                const int po = pi * 20;
                float g0 = gp[po + 0], g1 = gp[po + 4], g2 = gp[po + 8], g3 = gp[po + 12], g4 = gp[po + 16];
                float u0 = up_p[po + 0], u1 = up_p[po + 4], u2 = up_p[po + 8], u3 = up_p[po + 12], u4 = up_p[po + 16];
                asm volatile("" : "+v"(g0), "+v"(g1), "+v"(g2), "+v"(g3), "+v"(g4),
                                  "+v"(u0), "+v"(u1), "+v"(u2), "+v"(u3), "+v"(u4));
                float pg = device_fp32_contract::add(0.0f, g0);
                pg = device_fp32_contract::add(pg, g1);
                pg = device_fp32_contract::add(pg, g2);
                pg = device_fp32_contract::add(pg, g3);
                pg = device_fp32_contract::add(pg, g4);
                float pu = device_fp32_contract::add(0.0f, u0);
                pu = device_fp32_contract::add(pu, u1);
                pu = device_fp32_contract::add(pu, u2);
                pu = device_fp32_contract::add(pu, u3);
                pu = device_fp32_contract::add(pu, u4);
                run_g = rocm_native_quantised_accumulate_rn(run_g, pg);
                run_u = rocm_native_quantised_accumulate_rn(run_u, pu);
            }
            const std::size_t off = static_cast<std::size_t>(lr) * static_cast<std::size_t>(Fs) +
                                    static_cast<std::size_t>(col_base + cl);
            if (shared_gate_scratch) shared_gate_scratch[off] = run_g;
            if (shared_up_scratch) shared_up_scratch[off] = run_u;
            shared_raw_sw[off] = rocm::decode_equivalent::swigluValue(run_g, run_u);
        }
#else
        stage_with_aux([]() {});
        (void)gate_desc; (void)up_desc; (void)col_base; (void)Fs; (void)live;
        (void)act_q8; (void)act_meta; (void)lds_fold; (void)shared_raw_sw;
        (void)shared_gate_scratch; (void)shared_up_scratch;
#endif
    }

    /** @brief Exact Q4_K row dot+accumulate helper using pre-masked low/high nibbles (`0` redundant mask ops). */
    __device__ __forceinline__ float accumQ4KRowPre(
        const int4 *__restrict__ q8_i4,
        const float2 *__restrict__ act_meta,
        int sr,
        int b,
        int l0, int l1, int l2, int l3,
        int h0, int h1, int h2, int h3,
        float s_lo,
        float s_mn,
        float acc) noexcept
    {
        const int4 a0 = q8_i4[sr * 160 + b * 2];
        int dv = rocm_integer_contract::signedDot4(a0.x, l0, 0);
        dv = rocm_integer_contract::signedDot4(a0.y, l1, dv);
        dv = rocm_integer_contract::signedDot4(a0.z, l2, dv);
        dv = rocm_integer_contract::signedDot4(a0.w, l3, dv);
        const int4 a1 = q8_i4[sr * 160 + b * 2 + 1];
        dv = rocm_integer_contract::signedDot4(a1.x, h0, dv);
        dv = rocm_integer_contract::signedDot4(a1.y, h1, dv);
        dv = rocm_integer_contract::signedDot4(a1.z, h2, dv);
        dv = rocm_integer_contract::signedDot4(a1.w, h3, dv);
        const float2 mt = act_meta[sr * 80 + b];
        return device_fp32_contract::add(
            acc, device_native_quantised_contract::accumulate(
                     device_native_quantised_contract::singleScaleBlock(dv, s_lo, mt.x),
                     device_native_quantised_contract::singleScaleCorrection(static_cast<int>(mt.y), s_mn, mt.x)));
    }

    /** @brief Non-nested `count == 1` Routed GU inner loop (hoisted Q4_K 5-in-flight burst / Pipe=3 / Pipe=1). */
    template <int FixedCB, int kSb>
    __device__ __forceinline__ float runP5Count1LoopCompact8(
        const fast_cb::UniformMatrixPlanes &up,
        int b0,
        int b1,
        int col,
        const int4 *__restrict__ r0_i4,
        const float2 *__restrict__ r0_mt,
        const rocm_q8_residual::NativeDecoder &decoder,
        const std::uint32_t *iq3_lds_grid,
        const std::uint64_t *iq2_lds_grid) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        if constexpr (FixedCB == 5 && kSb == 2)
        {
            const auto r_p = fast_cb::makeSlcBufferRsrc(up.payload);
            const auto r_s = fast_cb::makeSlcBufferRsrc(up.scales);
            const auto r_m = fast_cb::makeSlcBufferRsrc(up.mins);
            const std::uint32_t n = up.n;
            const std::uint32_t idx0 = (static_cast<std::uint32_t>(b0) + up.sb_phase) >> 3u;
            const std::uint32_t idx1 = (static_cast<std::uint32_t>(b1 - 1) + up.sb_phase) >> 3u;
            const std::uint32_t w0 = fast_cb::loadBufL1D32(r_m, (idx0 * n + static_cast<std::uint32_t>(col)) * 4u);
            const std::uint32_t w1 = (idx1 != idx0)
                ? fast_cb::loadBufL1D32(r_m, (idx1 * n + static_cast<std::uint32_t>(col)) * 4u)
                : w0;
            const float d0 = __half2float(__ushort_as_half(static_cast<std::uint16_t>(w0 & 0xFFFFu)));
            const float m0 = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(w0 >> 16u)));
            const float d1 = __half2float(__ushort_as_half(static_cast<std::uint16_t>(w1 & 0xFFFFu)));
            const float m1 = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(w1 >> 16u)));
            const int b_t1 = static_cast<int>((idx0 + 1u) << 3u) - static_cast<int>(up.sb_phase);
            // `n` is a multiple of 32 (always even!), so `(lin & 1u) == (col & 1u)` is loop-invariant!
            const std::uint32_t sc_shift = (up.code_shift + ((static_cast<std::uint32_t>(col) & 1u) << 2u)) & 7u;
            const std::uint32_t lin0 = static_cast<std::uint32_t>(b0) * n + static_cast<std::uint32_t>(col);
            std::uint32_t p_off = lin0 * 16u;
            std::uint32_t s_bit = up.code_shift + lin0 * 12u;
            const std::uint32_t p_step = n * 16u;
            const std::uint32_t s_step = n * 12u;
            float acc = 0.0f;
            if (__builtin_expect(b1 - b0 == 5, 1))
            {
                const uint4 p0 = fast_cb::loadBufSlc4(r_p, p_off + 0u * p_step);
                const std::uint32_t s0 = fast_cb::loadBufL1D32(r_s, (s_bit + 0u * s_step) >> 3u);
                const uint4 p1 = fast_cb::loadBufSlc4(r_p, p_off + 1u * p_step);
                const std::uint32_t s1 = fast_cb::loadBufL1D32(r_s, (s_bit + 1u * s_step) >> 3u);
                const uint4 p2 = fast_cb::loadBufSlc4(r_p, p_off + 2u * p_step);
                const std::uint32_t s2 = fast_cb::loadBufL1D32(r_s, (s_bit + 2u * s_step) >> 3u);
                const uint4 p3 = fast_cb::loadBufSlc4(r_p, p_off + 3u * p_step);
                const std::uint32_t s3 = fast_cb::loadBufL1D32(r_s, (s_bit + 3u * s_step) >> 3u);
                const uint4 p4 = fast_cb::loadBufSlc4(r_p, p_off + 4u * p_step);
                const std::uint32_t s4 = fast_cb::loadBufL1D32(r_s, (s_bit + 4u * s_step) >> 3u);
                const uint4 parr[5] = {p0, p1, p2, p3, p4};
                const std::uint32_t sarr[5] = {s0, s1, s2, s3, s4};
#pragma unroll
                for (int k = 0; k < 5; ++k)
                {
                    const int b = b0 + k;
                    const std::uint32_t code = (sarr[k] >> sc_shift) & 0xFFFu;
                    const float dv_s = (b < b_t1) ? d0 : d1;
                    const float mv_s = (b < b_t1) ? m0 : m1;
                    const float s_lo = __fadd_rn(__half2float(__float2half_rn(dv_s * static_cast<float>(code & 63u))), 0.0f);
                    const float s_mn = __fadd_rn(__half2float(__float2half_rn(mv_s * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                    const uint4 &pv = parr[k];
                    acc = accumQ4KRowPre(
                        r0_i4, r0_mt, 0, b,
                        static_cast<int>(pv.x & 0x0F0F0F0Fu), static_cast<int>(pv.y & 0x0F0F0F0Fu),
                        static_cast<int>(pv.z & 0x0F0F0F0Fu), static_cast<int>(pv.w & 0x0F0F0F0Fu),
                        static_cast<int>((pv.x >> 4u) & 0x0F0F0F0Fu), static_cast<int>((pv.y >> 4u) & 0x0F0F0F0Fu),
                        static_cast<int>((pv.z >> 4u) & 0x0F0F0F0Fu), static_cast<int>((pv.w >> 4u) & 0x0F0F0F0Fu),
                        s_lo, s_mn, acc);
                }
                return acc;
            }
            uint4 pA = fast_cb::loadBufSlc4(r_p, p_off);
            std::uint32_t sA = fast_cb::loadBufL1D32(r_s, s_bit >> 3u);
            uint4 pB{};
            std::uint32_t sB = 0u;
#pragma unroll 1
            for (int b = b0; b < b1; ++b)
            {
                if (b + 1 < b1)
                {
                    p_off += p_step;
                    s_bit += s_step;
                    pB = fast_cb::loadBufSlc4(r_p, p_off);
                    sB = fast_cb::loadBufL1D32(r_s, s_bit >> 3u);
                }
                const std::uint32_t code = (sA >> sc_shift) & 0xFFFu;
                const float dv_s = (b < b_t1) ? d0 : d1;
                const float mv_s = (b < b_t1) ? m0 : m1;
                const float s_lo = __fadd_rn(__half2float(__float2half_rn(dv_s * static_cast<float>(code & 63u))), 0.0f);
                const float s_mn = __fadd_rn(__half2float(__float2half_rn(mv_s * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                acc = accumQ4KRowPre(
                    r0_i4, r0_mt, 0, b,
                    static_cast<int>(pA.x & 0x0F0F0F0Fu), static_cast<int>(pA.y & 0x0F0F0F0Fu),
                    static_cast<int>(pA.z & 0x0F0F0F0Fu), static_cast<int>(pA.w & 0x0F0F0F0Fu),
                    static_cast<int>((pA.x >> 4u) & 0x0F0F0F0Fu), static_cast<int>((pA.y >> 4u) & 0x0F0F0F0Fu),
                    static_cast<int>((pA.z >> 4u) & 0x0F0F0F0Fu), static_cast<int>((pA.w >> 4u) & 0x0F0F0F0Fu),
                    s_lo, s_mn, acc);
                pA = pB;
                sA = sB;
            }
            return acc;
        }
#endif
        constexpr bool kCanPipe5 =
            (kSb >= 0) && (FixedCB == 24 || FixedCB == 12 || FixedCB == 15 || FixedCB == 4 ||
                           FixedCB == 0 || FixedCB == 25 || FixedCB == 26);
        constexpr bool kCanPipe3 =
            (kSb >= 0) && (kCanPipe5 || FixedCB == 7 || FixedCB == 6 || FixedCB == 19);

        fast_cb::HoistedSuperblock hsb{};
        if constexpr (kSb == 2)
        {
            hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(b1),
                static_cast<std::uint32_t>(col));
        }
        float acc = 0.0f;
        if constexpr (kCanPipe5)
        {
            if (__builtin_expect(b1 - b0 == 5, 1))
            {
                const auto r0 = fast_cb::prefetchFastBlock<FixedCB, true, kSb>(up, static_cast<std::uint32_t>(b0 + 0), static_cast<std::uint32_t>(col));
                const auto r1 = fast_cb::prefetchFastBlock<FixedCB, true, kSb>(up, static_cast<std::uint32_t>(b0 + 1), static_cast<std::uint32_t>(col));
                const auto r2 = fast_cb::prefetchFastBlock<FixedCB, true, kSb>(up, static_cast<std::uint32_t>(b0 + 2), static_cast<std::uint32_t>(col));
                const auto r3 = fast_cb::prefetchFastBlock<FixedCB, true, kSb>(up, static_cast<std::uint32_t>(b0 + 3), static_cast<std::uint32_t>(col));
                const auto r4 = fast_cb::prefetchFastBlock<FixedCB, true, kSb>(up, static_cast<std::uint32_t>(b0 + 4), static_cast<std::uint32_t>(col));
                const fast_cb::FastBlockRaw<FixedCB> rarr[5] = {r0, r1, r2, r3, r4};
#pragma unroll
                for (int k = 0; k < 5; ++k)
                {
                    const int bk = b0 + k;
                    const std::uint32_t lin = static_cast<std::uint32_t>(bk) * up.n + static_cast<std::uint32_t>(col);
                    acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, kSb>(
                        acc, rarr[k], up, lin, decoder, iq3_lds_grid, iq2_lds_grid,
                        [&]() __attribute__((always_inline)) { return r0_i4[bk * 2]; },
                        [&]() __attribute__((always_inline)) { return r0_i4[bk * 2 + 1]; },
                        [&]() __attribute__((always_inline)) { return r0_mt[bk]; },
                        static_cast<std::uint32_t>(bk), hsb);
                }
                return acc;
            }
        }
        if constexpr (kCanPipe3)
        {
            if (__builtin_expect(b1 - b0 >= 3, 1))
            {
                auto r0 = fast_cb::prefetchFastBlock<FixedCB, true, kSb>(up, static_cast<std::uint32_t>(b0 + 0), static_cast<std::uint32_t>(col));
                auto r1 = fast_cb::prefetchFastBlock<FixedCB, true, kSb>(up, static_cast<std::uint32_t>(b0 + 1), static_cast<std::uint32_t>(col));
                auto r2 = fast_cb::prefetchFastBlock<FixedCB, true, kSb>(up, static_cast<std::uint32_t>(b0 + 2), static_cast<std::uint32_t>(col));
#pragma unroll 1
                for (int b = b0; b < b1; ++b)
                {
                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                    acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, kSb>(
                        acc, r0, up, lin, decoder, iq3_lds_grid, iq2_lds_grid,
                        [&]() __attribute__((always_inline)) { return r0_i4[b * 2]; },
                        [&]() __attribute__((always_inline)) { return r0_i4[b * 2 + 1]; },
                        [&]() __attribute__((always_inline)) { return r0_mt[b]; },
                        static_cast<std::uint32_t>(b), hsb);
                    r0 = r1;
                    r1 = r2;
                    if (b + 3 < b1)
                    {
                        r2 = fast_cb::prefetchFastBlock<FixedCB, true, kSb>(
                            up, static_cast<std::uint32_t>(b + 3), static_cast<std::uint32_t>(col));
                    }
                }
                return acc;
            }
        }
#pragma unroll 1
        for (int b = b0; b < b1; ++b)
        {
            const auto raw = fast_cb::prefetchFastBlock<FixedCB, true, kSb>(
                up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
            const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
            acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, kSb>(
                acc, raw, up, lin, decoder, iq3_lds_grid, iq2_lds_grid,
                [&]() __attribute__((always_inline)) { return r0_i4[b * 2]; },
                [&]() __attribute__((always_inline)) { return r0_i4[b * 2 + 1]; },
                [&]() __attribute__((always_inline)) { return r0_mt[b]; },
                static_cast<std::uint32_t>(b), hsb);
        }
        return acc;
    }

    /** @brief Non-nested `count == 2` Routed GU inner loop (compact hoisted `Q4_K` Pipe=3 / generic Pipe=2). */
    template <int FixedCB, int kSb>
    __device__ __forceinline__ void runP5Count2LoopCompact8(
        float (&acc2)[2],
        const fast_cb::UniformMatrixPlanes &up,
        int b0,
        int b1,
        int col,
        int sr0,
        int sr1,
        const int4 *__restrict__ q8_i4,
        const float2 *__restrict__ act_meta,
        const rocm_q8_residual::NativeDecoder &decoder,
        const std::uint32_t *iq3_lds_grid,
        const std::uint64_t *iq2_lds_grid) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        if constexpr (FixedCB == 5 && kSb == 2)
        {
            const auto r_p = fast_cb::makeSlcBufferRsrc(up.payload);
            const auto r_s = fast_cb::makeSlcBufferRsrc(up.scales);
            const auto r_m = fast_cb::makeSlcBufferRsrc(up.mins);
            const std::uint32_t n = up.n;
            const std::uint32_t idx0 = (static_cast<std::uint32_t>(b0) + up.sb_phase) >> 3u;
            const std::uint32_t idx1 = (static_cast<std::uint32_t>(b1 - 1) + up.sb_phase) >> 3u;
            const std::uint32_t w0 = fast_cb::loadBufL1D32(r_m, (idx0 * n + static_cast<std::uint32_t>(col)) * 4u);
            const std::uint32_t w1 = (idx1 != idx0)
                ? fast_cb::loadBufL1D32(r_m, (idx1 * n + static_cast<std::uint32_t>(col)) * 4u)
                : w0;
            const float d0 = __half2float(__ushort_as_half(static_cast<std::uint16_t>(w0 & 0xFFFFu)));
            const float m0 = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(w0 >> 16u)));
            const float d1 = __half2float(__ushort_as_half(static_cast<std::uint16_t>(w1 & 0xFFFFu)));
            const float m1 = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(w1 >> 16u)));
            const int b_t1 = static_cast<int>((idx0 + 1u) << 3u) - static_cast<int>(up.sb_phase);
            const std::uint32_t sc_shift = (up.code_shift + ((static_cast<std::uint32_t>(col) & 1u) << 2u)) & 7u;
            const std::uint32_t lin0 = static_cast<std::uint32_t>(b0) * n + static_cast<std::uint32_t>(col);
            std::uint32_t p_off = lin0 * 16u;
            std::uint32_t s_bit = up.code_shift + lin0 * 12u;
            const std::uint32_t p_step = n * 16u;
            const std::uint32_t s_step = n * 12u;
            uint4 pA = fast_cb::loadBufSlc4(r_p, p_off);
            std::uint32_t sA = fast_cb::loadBufL1D32(r_s, s_bit >> 3u);
            uint4 pB{};
            std::uint32_t sB = 0u;
            float a0 = 0.0f, a1 = 0.0f;
#pragma unroll 1
            for (int b = b0; b < b1; ++b)
            {
                if (b + 1 < b1)
                {
                    p_off += p_step;
                    s_bit += s_step;
                    pB = fast_cb::loadBufSlc4(r_p, p_off);
                    sB = fast_cb::loadBufL1D32(r_s, s_bit >> 3u);
                }
                const std::uint32_t code = (sA >> sc_shift) & 0xFFFu;
                const float dv_s = (b < b_t1) ? d0 : d1;
                const float mv_s = (b < b_t1) ? m0 : m1;
                const float s_lo = __fadd_rn(__half2float(__float2half_rn(dv_s * static_cast<float>(code & 63u))), 0.0f);
                const float s_mn = __fadd_rn(__half2float(__float2half_rn(mv_s * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                const int l0 = static_cast<int>(pA.x & 0x0F0F0F0Fu), l1 = static_cast<int>(pA.y & 0x0F0F0F0Fu);
                const int l2 = static_cast<int>(pA.z & 0x0F0F0F0Fu), l3 = static_cast<int>(pA.w & 0x0F0F0F0Fu);
                const int h0 = static_cast<int>((pA.x >> 4u) & 0x0F0F0F0Fu), h1 = static_cast<int>((pA.y >> 4u) & 0x0F0F0F0Fu);
                const int h2 = static_cast<int>((pA.z >> 4u) & 0x0F0F0F0Fu), h3 = static_cast<int>((pA.w >> 4u) & 0x0F0F0F0Fu);
                a0 = accumQ4KRowPre(q8_i4, act_meta, sr0, b, l0, l1, l2, l3, h0, h1, h2, h3, s_lo, s_mn, a0);
                a1 = accumQ4KRowPre(q8_i4, act_meta, sr1, b, l0, l1, l2, l3, h0, h1, h2, h3, s_lo, s_mn, a1);
                pA = pB;
                sA = sB;
            }
            acc2[0] = a0;
            acc2[1] = a1;
            return;
        }
#endif
        constexpr int bpr = 80;
        constexpr int i4_stride = 160;
        fast_cb::HoistedSuperblock hsb{};
        if constexpr (kSb == 2)
        {
            hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(b1),
                static_cast<std::uint32_t>(col));
        }
        auto rA = fast_cb::prefetchFastBlock<FixedCB, true, kSb>(up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
#pragma unroll 1
        for (int b = b0; b + 1 < b1; ++b)
        {
            const auto rB = fast_cb::prefetchFastBlock<FixedCB, true, kSb>(
                up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
            const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
            fast_cb::accumulateFastBlockRawMultiRowNoD8<FixedCB, kSb, 2>(
                acc2, 2, rA, up, lin, decoder, iq3_lds_grid, iq2_lds_grid,
                [&](int r) __attribute__((always_inline)) { return q8_i4[((r == 0) ? sr0 : sr1) * i4_stride + b * 2]; },
                [&](int r) __attribute__((always_inline)) { return q8_i4[((r == 0) ? sr0 : sr1) * i4_stride + b * 2 + 1]; },
                [&](int r) __attribute__((always_inline)) { return act_meta[((r == 0) ? sr0 : sr1) * bpr + b]; },
                static_cast<std::uint32_t>(b), hsb);
            rA = rB;
        }
        const int blast = b1 - 1;
        const std::uint32_t lin = static_cast<std::uint32_t>(blast) * up.n + static_cast<std::uint32_t>(col);
        fast_cb::accumulateFastBlockRawMultiRowNoD8<FixedCB, kSb, 2>(
            acc2, 2, rA, up, lin, decoder, iq3_lds_grid, iq2_lds_grid,
            [&](int r) __attribute__((always_inline)) { return q8_i4[((r == 0) ? sr0 : sr1) * i4_stride + blast * 2]; },
            [&](int r) __attribute__((always_inline)) { return q8_i4[((r == 0) ? sr0 : sr1) * i4_stride + blast * 2 + 1]; },
            [&](int r) __attribute__((always_inline)) { return act_meta[((r == 0) ? sr0 : sr1) * bpr + blast]; },
            static_cast<std::uint32_t>(blast), hsb);
    }

    /** @brief Non-nested `count >= 3` (and cold `SbMode = -1`) Routed GU inner loop (`NoD8 Pipe = 2`). */
    template <int FixedCB, int RMax, int kSb>
    __device__ __forceinline__ void runP5MultiRowLoopCompact8(
        float (&acc)[RMax],
        int r_count,
        const int (&src_rows)[RMax],
        const fast_cb::UniformMatrixPlanes &up,
        int b0,
        int b1,
        int col,
        const int4 *__restrict__ q8_i4,
        const float2 *__restrict__ act_meta,
        const rocm_q8_residual::NativeDecoder &decoder,
        const std::uint32_t *iq3_lds_grid,
        const std::uint64_t *iq2_lds_grid) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        if constexpr (FixedCB == 5 && kSb == 2)
        {
            const auto r_p = fast_cb::makeSlcBufferRsrc(up.payload);
            const auto r_s = fast_cb::makeSlcBufferRsrc(up.scales);
            const auto r_m = fast_cb::makeSlcBufferRsrc(up.mins);
            const std::uint32_t n = up.n;
            const std::uint32_t idx0 = (static_cast<std::uint32_t>(b0) + up.sb_phase) >> 3u;
            const std::uint32_t idx1 = (static_cast<std::uint32_t>(b1 - 1) + up.sb_phase) >> 3u;
            const std::uint32_t w0 = fast_cb::loadBufL1D32(r_m, (idx0 * n + static_cast<std::uint32_t>(col)) * 4u);
            const std::uint32_t w1 = (idx1 != idx0)
                ? fast_cb::loadBufL1D32(r_m, (idx1 * n + static_cast<std::uint32_t>(col)) * 4u)
                : w0;
            const float d0 = __half2float(__ushort_as_half(static_cast<std::uint16_t>(w0 & 0xFFFFu)));
            const float m0 = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(w0 >> 16u)));
            const float d1 = __half2float(__ushort_as_half(static_cast<std::uint16_t>(w1 & 0xFFFFu)));
            const float m1 = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(w1 >> 16u)));
            const int b_t1 = static_cast<int>((idx0 + 1u) << 3u) - static_cast<int>(up.sb_phase);
            const std::uint32_t sc_shift = (up.code_shift + ((static_cast<std::uint32_t>(col) & 1u) << 2u)) & 7u;
            const std::uint32_t lin0 = static_cast<std::uint32_t>(b0) * n + static_cast<std::uint32_t>(col);
            std::uint32_t p_off = lin0 * 16u;
            std::uint32_t s_bit = up.code_shift + lin0 * 12u;
            const std::uint32_t p_step = n * 16u;
            const std::uint32_t s_step = n * 12u;
            uint4 pA = fast_cb::loadBufSlc4(r_p, p_off);
            std::uint32_t sA = fast_cb::loadBufL1D32(r_s, s_bit >> 3u);
            uint4 pB{};
            std::uint32_t sB = 0u;
#pragma unroll 1
            for (int b = b0; b < b1; ++b)
            {
                if (b + 1 < b1)
                {
                    p_off += p_step;
                    s_bit += s_step;
                    pB = fast_cb::loadBufSlc4(r_p, p_off);
                    sB = fast_cb::loadBufL1D32(r_s, s_bit >> 3u);
                }
                const std::uint32_t code = (sA >> sc_shift) & 0xFFFu;
                const float dv_s = (b < b_t1) ? d0 : d1;
                const float mv_s = (b < b_t1) ? m0 : m1;
                const float s_lo = __fadd_rn(__half2float(__float2half_rn(dv_s * static_cast<float>(code & 63u))), 0.0f);
                const float s_mn = __fadd_rn(__half2float(__float2half_rn(mv_s * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                const int l0 = static_cast<int>(pA.x & 0x0F0F0F0Fu), l1 = static_cast<int>(pA.y & 0x0F0F0F0Fu);
                const int l2 = static_cast<int>(pA.z & 0x0F0F0F0Fu), l3 = static_cast<int>(pA.w & 0x0F0F0F0Fu);
                const int h0 = static_cast<int>((pA.x >> 4u) & 0x0F0F0F0Fu), h1 = static_cast<int>((pA.y >> 4u) & 0x0F0F0F0Fu);
                const int h2 = static_cast<int>((pA.z >> 4u) & 0x0F0F0F0Fu), h3 = static_cast<int>((pA.w >> 4u) & 0x0F0F0F0Fu);
#pragma unroll
                for (int r = 0; r < RMax; ++r)
                {
                    if (r < r_count)
                        acc[r] = accumQ4KRowPre(q8_i4, act_meta, src_rows[r], b, l0, l1, l2, l3, h0, h1, h2, h3, s_lo, s_mn, acc[r]);
                }
                pA = pB;
                sA = sB;
            }
            return;
        }
#endif
        constexpr int bpr = 80;
        constexpr int i4_stride = 160;
        constexpr bool kP5Pipe2 = (kSb >= 0) && (FixedCB != 8);

        fast_cb::HoistedSuperblock hsb{};
        if constexpr (kSb == 2)
        {
            hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(b1),
                static_cast<std::uint32_t>(col));
        }
        if constexpr (kP5Pipe2)
        {
            auto rA = fast_cb::prefetchFastBlock<FixedCB, true, kSb>(
                up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
#pragma unroll 1
            for (int b = b0; b + 1 < b1; ++b)
            {
                const auto rB = fast_cb::prefetchFastBlock<FixedCB, true, kSb>(
                    up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                fast_cb::accumulateFastBlockRawMultiRowNoD8<FixedCB, kSb, RMax>(
                    acc, r_count, rA, up, lin, decoder, iq3_lds_grid, iq2_lds_grid,
                    [&](int r) __attribute__((always_inline)) { return q8_i4[src_rows[r] * i4_stride + b * 2]; },
                    [&](int r) __attribute__((always_inline)) { return q8_i4[src_rows[r] * i4_stride + b * 2 + 1]; },
                    [&](int r) __attribute__((always_inline)) { return act_meta[src_rows[r] * bpr + b]; },
                    static_cast<std::uint32_t>(b), hsb);
                rA = rB;
            }
            const int blast = b1 - 1;
            const std::uint32_t lin = static_cast<std::uint32_t>(blast) * up.n + static_cast<std::uint32_t>(col);
            fast_cb::accumulateFastBlockRawMultiRowNoD8<FixedCB, kSb, RMax>(
                acc, r_count, rA, up, lin, decoder, iq3_lds_grid, iq2_lds_grid,
                [&](int r) __attribute__((always_inline)) { return q8_i4[src_rows[r] * i4_stride + blast * 2]; },
                [&](int r) __attribute__((always_inline)) { return q8_i4[src_rows[r] * i4_stride + blast * 2 + 1]; },
                [&](int r) __attribute__((always_inline)) { return act_meta[src_rows[r] * bpr + blast]; },
                static_cast<std::uint32_t>(blast), hsb);
        }
        else
        {
#pragma unroll 1
            for (int b = b0; b < b1; ++b)
            {
                const auto raw = fast_cb::prefetchFastBlock<FixedCB, true, kSb>(
                    up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                fast_cb::accumulateFastBlockRawMultiRowNoD8<FixedCB, kSb, RMax>(
                    acc, r_count, raw, up, lin, decoder, iq3_lds_grid, iq2_lds_grid,
                    [&](int r) __attribute__((always_inline)) { return q8_i4[src_rows[r] * i4_stride + b * 2]; },
                    [&](int r) __attribute__((always_inline)) { return q8_i4[src_rows[r] * i4_stride + b * 2 + 1]; },
                    [&](int r) __attribute__((always_inline)) { return act_meta[src_rows[r] * bpr + b]; },
                    static_cast<std::uint32_t>(b), hsb);
            }
        }
    }

    /**
     * @brief High-throughput 1-barrier double-buffered Routed Gate+Up GEMV + Fold + Epilogue.
     */
    template <int FixedCB, int RMax, typename PreBarrierFn, typename EpilogueFn>
    __device__ __forceinline__ void fusedGateUpCompact8OneBar(
        const DeviceNativeQuantisedMatrixDesc &gate_desc,
        const DeviceNativeQuantisedMatrixDesc &up_desc,
        int k_partitions,
        int col_base,
        int N,
        int r_count,
        const int (&src_rows)[RMax],
        const std::int8_t *act_q8,
        const float2 *act_meta,
        const rocm_q8_residual::NativeDecoder &decoder,
        const std::uint32_t *iq3_lds_grid,
        const std::uint64_t *iq2_lds_grid,
        float *cur_fold,
        bool need_pre_write_barrier,
        PreBarrierFn &&pre_barrier_fn,
        EpilogueFn &&epilogue_fn) noexcept
    {
        constexpr int bpr = 80;
        constexpr int i4_stride = 160;
        const int tid = static_cast<int>(threadIdx.x);
        const bool is_up = __builtin_amdgcn_readfirstlane(tid >= 512) != 0;
        const int lt = tid & 511;
        const int p_lane = lt >> 5;
        const int c_local = lt & 31;
        const int col = __builtin_amdgcn_readfirstlane(col_base) + c_local;
        const int kb = __builtin_amdgcn_readfirstlane(k_partitions);
        const int bpp = __builtin_amdgcn_readfirstlane((bpr + kb - 1) / kb);
        const int actual_parts = __builtin_amdgcn_readfirstlane((bpr + bpp - 1) / bpp);

        const auto up = fast_cb::hoistUniformPlanes(is_up ? up_desc : gate_desc, static_cast<std::uint32_t>(N));
        const auto *q8_i4 = reinterpret_cast<const int4 *>(act_q8);

        const int b0 = p_lane * bpp;
        const int b1 = (b0 + bpp < bpr) ? (b0 + bpp) : bpr;
        constexpr bool kCanSpecC1 = (FixedCB != 5);
        constexpr bool kCanSpecC2 =
            (RMax >= 2) && (FixedCB == 24 || FixedCB == 12 || FixedCB == 15 || FixedCB == 7 || FixedCB == 6 ||
                            FixedCB == 19 || FixedCB == 4 || FixedCB == 0 || FixedCB == 25 || FixedCB == 26);
        constexpr int kHotSb = fast_cb::kHasSuperblockLayout<FixedCB> ? 2 : 0;
        const bool hot_sb = (!fast_cb::kHasSuperblockLayout<FixedCB>) || (up.is_sb != 0u);

        if (kCanSpecC1 && __builtin_expect(hot_sb && r_count == 1, 1))
        {
            const int sr0 = src_rows[0];
            const int4 *__restrict__ r0_i4 = q8_i4 + sr0 * i4_stride;
            const float2 *__restrict__ r0_mt = act_meta + sr0 * bpr;
            float acc0 = 0.0f;
            if (p_lane < actual_parts && b0 < b1)
                acc0 = runP5Count1LoopCompact8<FixedCB, kHotSb>(up, b0, b1, col, r0_i4, r0_mt, decoder, iq3_lds_grid, iq2_lds_grid);
            if (need_pre_write_barrier)
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            cur_fold[tid] = acc0;
        }
        else if (kCanSpecC2 && hot_sb && r_count == 2)
        {
            float acc2[2]{};
            if (p_lane < actual_parts && b0 < b1)
                runP5Count2LoopCompact8<FixedCB, kHotSb>(acc2, up, b0, b1, col, src_rows[0], src_rows[1], q8_i4, act_meta, decoder, iq3_lds_grid, iq2_lds_grid);
            if (need_pre_write_barrier)
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            cur_fold[tid] = acc2[0];
            cur_fold[1024 + tid] = acc2[1];
        }
        else
        {
            float acc[RMax]{};
            if (p_lane < actual_parts && b0 < b1)
            {
                if constexpr (fast_cb::kHasSuperblockLayout<FixedCB>)
                {
                    if (__builtin_expect(up.is_sb != 0u, 1))
                        runP5MultiRowLoopCompact8<FixedCB, RMax, 2>(acc, r_count, src_rows, up, b0, b1, col, q8_i4, act_meta, decoder, iq3_lds_grid, iq2_lds_grid);
                    else
                        runP5MultiRowLoopCompact8<FixedCB, RMax, -1>(acc, r_count, src_rows, up, b0, b1, col, q8_i4, act_meta, decoder, iq3_lds_grid, iq2_lds_grid);
                }
                else
                {
                    runP5MultiRowLoopCompact8<FixedCB, RMax, 0>(acc, r_count, src_rows, up, b0, b1, col, q8_i4, act_meta, decoder, iq3_lds_grid, iq2_lds_grid);
                }
            }
            if (need_pre_write_barrier)
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            int t_fold = static_cast<int>(threadIdx.x);
            asm volatile("" : "+v"(t_fold));
#pragma unroll
            for (int r = 0; r < RMax; ++r)
            {
                if (r < r_count)
                    cur_fold[r * 1024 + t_fold] = acc[r];
            }
        }

        pre_barrier_fn();
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (tid < r_count * 32)
        {
            int t_r = static_cast<int>(threadIdx.x);
            asm volatile("" : "+v"(t_r));
            const int lr = t_r >> 5;
            const int cl = t_r & 31;
            const float *gp = cur_fold + (lr * 2 + 0) * 512 + cl;
            const float *up_p = cur_fold + (lr * 2 + 1) * 512 + cl;
            float run_g = 0.0f;
            float run_u = 0.0f;
            int pi = 0;
            for (; pi + 4 <= actual_parts; pi += 4)
            {
                float g0 = gp[(pi + 0) * 32], g1 = gp[(pi + 1) * 32], g2 = gp[(pi + 2) * 32], g3 = gp[(pi + 3) * 32];
                float u0 = up_p[(pi + 0) * 32], u1 = up_p[(pi + 1) * 32], u2 = up_p[(pi + 2) * 32], u3 = up_p[(pi + 3) * 32];
                asm volatile("" : "+v"(g0), "+v"(g1), "+v"(g2), "+v"(g3),
                                  "+v"(u0), "+v"(u1), "+v"(u2), "+v"(u3));
                run_g = rocm_native_quantised_accumulate_rn(run_g, g0);
                run_g = rocm_native_quantised_accumulate_rn(run_g, g1);
                run_g = rocm_native_quantised_accumulate_rn(run_g, g2);
                run_g = rocm_native_quantised_accumulate_rn(run_g, g3);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u0);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u1);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u2);
                run_u = rocm_native_quantised_accumulate_rn(run_u, u3);
            }
            for (; pi < actual_parts; ++pi)
            {
                run_g = rocm_native_quantised_accumulate_rn(run_g, gp[pi * 32]);
                run_u = rocm_native_quantised_accumulate_rn(run_u, up_p[pi * 32]);
            }
            epilogue_fn(lr, cl, run_g, run_u);
        }
    }

    /**
     * @brief Symmetric 1-barrier Compact8 Phase-5 Gate+Up helper for mixed `{IQ2_S (13), IQ2_XXS (15)}`.
     *
     * Expects `iq2_lds_both[0..1023]` = `iq2s_grid` (8 KB) and `iq2_lds_both[1024..1279]` = `iq2xxs_grid` (2 KB).
     */
    template <int RMax, typename EpilogueFn>
    __device__ __forceinline__ void fusedGateUpMixedIQ2Compact8OneBar(
        const DeviceNativeQuantisedMatrixDesc &gate_desc,
        const DeviceNativeQuantisedMatrixDesc &up_desc,
        int k_partitions,
        int col_base,
        int N,
        int r_count,
        const int (&src_rows)[RMax],
        const std::int8_t *act_q8,
        const float2 *act_meta,
        const rocm_q8_residual::NativeDecoder &decoder,
        const std::uint64_t *iq2_lds_both,
        float *cur_fold,
        EpilogueFn &&epilogue_fn) noexcept
    {
        constexpr int bpr = 80;
        const int tid = static_cast<int>(threadIdx.x);
        const bool is_up = __builtin_amdgcn_readfirstlane(tid >= 512) != 0;
        const int lt = tid & 511;
        const int p_lane = lt >> 5;
        const int c_local = lt & 31;
        const int col = __builtin_amdgcn_readfirstlane(col_base) + c_local;
        const int kb = __builtin_amdgcn_readfirstlane(k_partitions);
        const int bpp = __builtin_amdgcn_readfirstlane((bpr + kb - 1) / kb);
        const int actual_parts = __builtin_amdgcn_readfirstlane((bpr + bpp - 1) / bpp);

        const auto &mat_desc = is_up ? up_desc : gate_desc;
        const int mat_cb = __builtin_amdgcn_readfirstlane(static_cast<int>(mat_desc.codebook_id));
        const auto up = fast_cb::hoistUniformPlanes(mat_desc, static_cast<std::uint32_t>(N));
        const auto *q8_i4 = reinterpret_cast<const int4 *>(act_q8);
        const int b0 = p_lane * bpp;
        const int b1 = (b0 + bpp < bpr) ? (b0 + bpp) : bpr;

        float acc[RMax]{};
        if (p_lane < actual_parts && b0 < b1)
        {
            auto evalCB = [&](auto cb_tag, const std::uint64_t *grid_lds) __attribute__((always_inline)) {
                constexpr int CB = decltype(cb_tag)::value;
                if (__builtin_expect(up.is_sb != 0u, 1))
                {
                    runP5MultiRowLoopCompact8<CB, RMax, 2>(
                        acc, r_count, src_rows, up, b0, b1, col, q8_i4, act_meta, decoder, nullptr, grid_lds);
                }
                else
                {
                    runP5MultiRowLoopCompact8<CB, RMax, -1>(
                        acc, r_count, src_rows, up, b0, b1, col, q8_i4, act_meta, decoder, nullptr, grid_lds);
                }
            };
            if (mat_cb == 13)
                evalCB(std::integral_constant<int, 13>{}, iq2_lds_both);
            else if (mat_cb == 15)
                evalCB(std::integral_constant<int, 15>{}, iq2_lds_both + 1024u);
            else
                __builtin_trap();
        }
        int t_fold = static_cast<int>(threadIdx.x);
        asm volatile("" : "+v"(t_fold));
#pragma unroll
        for (int r = 0; r < RMax; ++r)
        {
            if (r < r_count)
                cur_fold[r * 1024 + t_fold] = acc[r];
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (tid < r_count * 32)
        {
            const int lr = tid >> 5;
            const int cl = tid & 31;
            const float *gp = cur_fold + (lr * 2 + 0) * 512 + cl;
            const float *up_p = cur_fold + (lr * 2 + 1) * 512 + cl;
            float run_g = 0.0f;
            float run_u = 0.0f;
            for (int pi = 0; pi < actual_parts; ++pi)
            {
                run_g = rocm_native_quantised_accumulate_rn(run_g, gp[pi * 32]);
                run_u = rocm_native_quantised_accumulate_rn(run_u, up_p[pi * 32]);
            }
            epilogue_fn(lr, cl, run_g, run_u);
        }
    }

    /**
     * @brief 64-col full-wave contiguous (`1024 B` DRAM bursts) `Q4_K` (`CB=5`), `IQ4_XS` (`CB=24`),
     *        `IQ4_NL` (`CB=4`), `IQ3_XXS` (`CB=12`), and `IQ2_XXS` (`CB=15`) half-K loop.
     *
     * Upgrades `02f37817e` `64c4w` with:
     *   - SGPR `soff` raw buffer offsets + exact byte scale strides + loop-invariant `sc_shift`
     *     (eliminates per-block `v_mul`/`v_add`/`>>3`/`&7` ALU and frees VGPRs).
     *   - Branchless streaming `SLC` (`aux=2`) payload loads preserving MI50's 4 MB L2 for
     *     Q8 activations, scales, and `route_partials` without inner-loop CFG diamonds.
     *   - Unconditional AS(3) `iq3_lds_grid` (`0` `flat_load`) + 3-insn `IQ3_XXS` `code` gather.
     *   - Stores `p=0..7` folded scalar into slot 0 for `!is_hi` and `p=8..15` into slots `1..8`
     *     for `is_hi`, enabling exact 1-barrier 2-wave parallel row fold (2 -> 1 barrier!).
     */
    template <int CB, int RMax, int Pipe>
    __device__ __forceinline__ void runRoutedGU64ColHalfKCompact8(
        const fast_cb::UniformMatrixPlanes &up,
        int col,
        int p_beg,
        int p_end,
        bool is_hi,
        int sr0,
        int sr1,
        const int4 *__restrict__ q8_i4,
        const float2 *__restrict__ lds_meta,
        const std::uint32_t *iq3_lds_grid,
        const std::uint64_t *iq2_lds_grid,
        float *lds_mat_base,
        int row_stride,
        int nc,
        int wlane,
        const float *__restrict__ lds_meta_x = nullptr,
        bool is_split_exp = false) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        (void)iq3_lds_grid;
        (void)iq2_lds_grid;
        (void)lds_meta_x;
        const auto r_p = fast_cb::makeSlcBufferRsrc(up.payload);
        const auto r_s = fast_cb::makeSlcBufferRsrc(up.scales);
        const auto r_m = fast_cb::makeSlcBufferRsrc(up.mins);
        const std::uint32_t n = up.n;
        const std::uint32_t col_u = static_cast<std::uint32_t>(col);
        const int b_start = __builtin_amdgcn_readfirstlane(p_beg * 5);
        const int b_end = __builtin_amdgcn_readfirstlane(p_end * 5);
        const bool is_hi_u = __builtin_amdgcn_readfirstlane(is_hi ? 1 : 0) != 0;
        const int row_st_u = __builtin_amdgcn_readfirstlane(row_stride);
        const int nc_u = __builtin_amdgcn_readfirstlane(nc);
        const int sb_phase_i = __builtin_amdgcn_readfirstlane(static_cast<int>(up.sb_phase));
        const int sb_u0 = __builtin_amdgcn_readfirstlane((b_start + sb_phase_i) >> 3);
        const std::uint32_t lin_base = static_cast<std::uint32_t>(b_start) * n + col_u;

        auto ldSlc4Soff = [](__amdgpu_buffer_rsrc_t r, std::uint32_t voff, std::uint32_t soff) __attribute__((always_inline)) -> uint4 {
            return fast_cb::loadBufSlc4(r, voff, soff);
        };
        auto ldSlc3Soff = [](__amdgpu_buffer_rsrc_t r, std::uint32_t voff, std::uint32_t soff) __attribute__((always_inline)) -> uint4 {
            const fast_cb::i32x3 v = __builtin_amdgcn_raw_buffer_load_b96(r, voff, static_cast<int>(soff), 2);
            return make_uint4(static_cast<std::uint32_t>(v[0]), static_cast<std::uint32_t>(v[1]),
                              static_cast<std::uint32_t>(v[2]), 0u);
        };
        auto ldSlc2Soff = [](__amdgpu_buffer_rsrc_t r, std::uint32_t voff, std::uint32_t soff) __attribute__((always_inline)) -> uint2 {
            const fast_cb::i32x2 v = __builtin_amdgcn_raw_buffer_load_b64(r, voff, static_cast<int>(soff), 2);
            return make_uint2(static_cast<std::uint32_t>(v[0]), static_cast<std::uint32_t>(v[1]));
        };
        auto ldSlc16Soff = [](__amdgpu_buffer_rsrc_t r, std::uint32_t voff, std::uint32_t soff) __attribute__((always_inline)) -> std::uint16_t {
            return static_cast<std::uint16_t>(__builtin_amdgcn_raw_buffer_load_b16(r, voff, static_cast<int>(soff), 2));
        };
        auto ldSlc8Soff = [](__amdgpu_buffer_rsrc_t r, std::uint32_t voff, std::uint32_t soff) __attribute__((always_inline)) -> std::uint32_t {
            return static_cast<std::uint32_t>(
                static_cast<std::uint8_t>(__builtin_amdgcn_raw_buffer_load_b8(r, voff, static_cast<int>(soff), 2)));
        };
        auto ldL132Soff = [](__amdgpu_buffer_rsrc_t r, std::uint32_t voff, std::uint32_t soff) __attribute__((always_inline)) -> std::uint32_t {
            return static_cast<std::uint32_t>(__builtin_amdgcn_raw_buffer_load_b32(r, voff, static_cast<int>(soff), 0));
        };
        auto ldL116Soff = [](__amdgpu_buffer_rsrc_t r, std::uint32_t voff, std::uint32_t soff) __attribute__((always_inline)) -> std::uint16_t {
            return static_cast<std::uint16_t>(__builtin_amdgcn_raw_buffer_load_b16(r, voff, static_cast<int>(soff), 0));
        };
        (void)ldSlc16Soff;
        (void)ldSlc8Soff;

        float lo0 = 0.0f, lo1 = 0.0f;
        auto storePart = [&](int pi, const float (&pacc)[RMax]) __attribute__((always_inline)) {
            if (is_hi_u)
            {
                const int po = (1 + pi) * nc_u + wlane;
                lds_mat_base[po] = pacc[0];
                if constexpr (RMax == 2)
                    lds_mat_base[row_st_u + po] = pacc[1];
            }
            else
            {
                lo0 = rocm_native_quantised_accumulate_rn(lo0, pacc[0]);
                if constexpr (RMax == 2)
                    lo1 = rocm_native_quantised_accumulate_rn(lo1, pacc[1]);
            }
        };

        if constexpr (CB == 5)
        {
            const std::uint32_t p_base = lin_base * 16u;
            const std::uint32_t s_bit = up.code_shift + lin_base * 12u;
            const std::uint32_t s_base_bytes = s_bit >> 3u;
            const std::uint32_t sc_shift = s_bit & 7u;
            const std::uint32_t p_step = n * 16u;
            const std::uint32_t s_step_bytes = (n * 12u) >> 3u;
            const std::uint32_t m_base = (static_cast<std::uint32_t>(sb_u0) * n + col_u) * 4u;
            const std::uint32_t m_step = n * 4u;
            auto ldB = [&](int bo, uint4 &pv, std::uint32_t &sv) __attribute__((always_inline)) {
                const std::uint32_t uo = static_cast<std::uint32_t>(bo);
                pv = is_split_exp ? fast_cb::loadBufL1D4(r_p, p_base + uo * p_step) : ldSlc4Soff(r_p, p_base, uo * p_step);
                sv = ldL132Soff(r_s, s_base_bytes, uo * s_step_bytes);
            };
            const int n_blk = b_end - b_start;
            const int sb_max = (b_end - 1 + sb_phase_i) >> 3;
            auto clampSb = [&](int sb) __attribute__((always_inline)) -> std::uint32_t {
                return static_cast<std::uint32_t>((sb <= sb_max ? sb : sb_max) - sb_u0);
            };
            std::uint32_t w_sb0 = ldL132Soff(r_m, m_base, 0u);
            std::uint32_t w_sb1 = ldL132Soff(r_m, m_base, clampSb(sb_u0 + 1) * m_step);
            uint4 p0{}, p1{}, p2{};
            std::uint32_t s0 = 0u, s1 = 0u, s2 = 0u;
            ldB(0, p0, s0);
            if constexpr (Pipe == 3)
            {
                ldB(1, p1, s1);
                ldB(2, p2, s2);
            }
            float d0 = 0.0f, m0 = 0.0f, d1 = 0.0f, m1 = 0.0f;
            int pi_sb0 = sb_u0;
            auto doB = [&](int bo, const uint4 &pv, std::uint32_t sv, float (&pacc)[RMax]) __attribute__((always_inline)) {
                const int b = b_start + bo;
                const bool is0 = (((b + sb_phase_i) >> 3) == pi_sb0);
                const float cur_d = is0 ? d0 : d1;
                const float cur_m = is0 ? m0 : m1;
                const std::uint32_t code = (sv >> sc_shift) & 0xFFFu;
                const float s_lo = __fadd_rn(__half2float(__float2half_rn(cur_d * static_cast<float>(code & 63u))), 0.0f);
                const float s_mn = __fadd_rn(__half2float(__float2half_rn(cur_m * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                if constexpr (RMax == 1)
                {
                    const int4 a0 = q8_i4[sr0 * 160 + b * 2];
                    int dv = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(pv.x & 0x0F0F0F0Fu), 0);
                    dv = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(pv.y & 0x0F0F0F0Fu), dv);
                    dv = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(pv.z & 0x0F0F0F0Fu), dv);
                    dv = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(pv.w & 0x0F0F0F0Fu), dv);
                    const int4 a1 = q8_i4[sr0 * 160 + b * 2 + 1];
                    dv = rocm_integer_contract::signedDot4(a1.x, static_cast<int>((pv.x >> 4u) & 0x0F0F0F0Fu), dv);
                    dv = rocm_integer_contract::signedDot4(a1.y, static_cast<int>((pv.y >> 4u) & 0x0F0F0F0Fu), dv);
                    dv = rocm_integer_contract::signedDot4(a1.z, static_cast<int>((pv.z >> 4u) & 0x0F0F0F0Fu), dv);
                    dv = rocm_integer_contract::signedDot4(a1.w, static_cast<int>((pv.w >> 4u) & 0x0F0F0F0Fu), dv);
                    const float2 mt = lds_meta[sr0 * 80 + b];
                    pacc[0] = device_fp32_contract::add(
                        pacc[0], device_native_quantised_contract::accumulate(
                                     device_native_quantised_contract::singleScaleBlock(dv, s_lo, mt.x),
                                     device_native_quantised_contract::singleScaleCorrection(static_cast<int>(mt.y), s_mn, mt.x)));
                }
                else
                {
                    const int w0 = static_cast<int>(pv.x & 0x0F0F0F0Fu);
                    const int w1 = static_cast<int>(pv.y & 0x0F0F0F0Fu);
                    const int w2 = static_cast<int>(pv.z & 0x0F0F0F0Fu);
                    const int w3 = static_cast<int>(pv.w & 0x0F0F0F0Fu);
                    const int w4 = static_cast<int>((pv.x >> 4u) & 0x0F0F0F0Fu);
                    const int w5 = static_cast<int>((pv.y >> 4u) & 0x0F0F0F0Fu);
                    const int w6 = static_cast<int>((pv.z >> 4u) & 0x0F0F0F0Fu);
                    const int w7 = static_cast<int>((pv.w >> 4u) & 0x0F0F0F0Fu);
                    pacc[0] = accumQ4KRowPre(q8_i4, lds_meta, sr0, b, w0, w1, w2, w3, w4, w5, w6, w7, s_lo, s_mn, pacc[0]);
                    pacc[1] = accumQ4KRowPre(q8_i4, lds_meta, sr1, b, w0, w1, w2, w3, w4, w5, w6, w7, s_lo, s_mn, pacc[1]);
                }
            };
#pragma unroll 1
            for (int pi = 0; pi < (p_end - p_beg); ++pi)
            {
                const int bo0 = pi * 5;
                pi_sb0 = (b_start + bo0 + sb_phase_i) >> 3;
                d0 = __half2float(__ushort_as_half(static_cast<std::uint16_t>(w_sb0 & 0xFFFFu)));
                m0 = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(w_sb0 >> 16u)));
                d1 = __half2float(__ushort_as_half(static_cast<std::uint16_t>(w_sb1 & 0xFFFFu)));
                m1 = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(w_sb1 >> 16u)));
                const int nxt_sb0 = (b_start + bo0 + 5 + sb_phase_i) >> 3;
                w_sb0 = ldL132Soff(r_m, m_base, clampSb(nxt_sb0) * m_step);
                w_sb1 = ldL132Soff(r_m, m_base, clampSb(nxt_sb0 + 1) * m_step);
                const int b5 = (bo0 + 5 < n_blk) ? (bo0 + 5) : (n_blk - 1);
                const int b6 = (bo0 + 6 < n_blk) ? (bo0 + 6) : (n_blk - 1);
                const int b7 = (bo0 + 7 < n_blk) ? (bo0 + 7) : (n_blk - 1);
                float pacc[RMax]{};
                if constexpr (Pipe == 3)
                {
                    doB(bo0 + 0, p0, s0, pacc); ldB(bo0 + 3, p0, s0);
                    doB(bo0 + 1, p1, s1, pacc); ldB(bo0 + 4, p1, s1);
                    doB(bo0 + 2, p2, s2, pacc); ldB(b5, p2, s2);
                    doB(bo0 + 3, p0, s0, pacc); ldB(b6, p0, s0);
                    doB(bo0 + 4, p1, s1, pacc); ldB(b7, p1, s1);
                    const uint4 tp = p2; const std::uint32_t ts = s2;
                    p2 = p1; s2 = s1; p1 = p0; s1 = s0; p0 = tp; s0 = ts;
                }
                else
                {
                    ldB(bo0 + 1, p1, s1); doB(bo0 + 0, p0, s0, pacc);
                    ldB(bo0 + 2, p0, s0); doB(bo0 + 1, p1, s1, pacc);
                    ldB(bo0 + 3, p1, s1); doB(bo0 + 2, p0, s0, pacc);
                    ldB(bo0 + 4, p0, s0); doB(bo0 + 3, p1, s1, pacc);
                    if (bo0 + 5 < n_blk) ldB(bo0 + 5, p1, s1);
                    doB(bo0 + 4, p0, s0, pacc);
                    p0 = p1; s0 = s1;
                }
                storePart(pi, pacc);
            }
        }
        else if constexpr (CB == 24)
        {
            const std::uint32_t p_base = lin_base * 16u;
            const std::uint32_t s_bit = up.code_shift + lin_base * 6u;
            const std::uint32_t s_base_bytes = s_bit >> 3u;
            const std::uint32_t sc_shift = s_bit & 7u;
            const std::uint32_t p_step = n * 16u;
            const std::uint32_t s_step_bytes = (n * 6u) >> 3u;
            const std::uint32_t m_base = (static_cast<std::uint32_t>(sb_u0) * n + col_u) * 2u;
            const std::uint32_t m_step = n * 2u;
            auto ldB = [&](int bo, uint4 &pv, std::uint32_t &sv) __attribute__((always_inline)) {
                const std::uint32_t uo = static_cast<std::uint32_t>(bo);
                pv = ldSlc4Soff(r_p, p_base, uo * p_step);
                sv = ldL132Soff(r_s, s_base_bytes, uo * s_step_bytes);
            };
            const int n_blk = b_end - b_start;
            const int sb_max = (b_end - 1 + sb_phase_i) >> 3;
            auto clampSb = [&](int sb) __attribute__((always_inline)) -> std::uint32_t {
                return static_cast<std::uint32_t>((sb <= sb_max ? sb : sb_max) - sb_u0);
            };
            std::uint16_t db_sb0 = ldL116Soff(r_m, m_base, 0u);
            std::uint16_t db_sb1 = ldL116Soff(r_m, m_base, clampSb(sb_u0 + 1) * m_step);
            uint4 p0{}, p1{}, p2{};
            std::uint32_t s0 = 0u, s1 = 0u, s2 = 0u;
            ldB(0, p0, s0);
            if constexpr (Pipe == 3)
            {
                ldB(1, p1, s1);
                ldB(2, p2, s2);
            }
            float d0 = 0.0f, d1 = 0.0f;
            int pi_sb0 = sb_u0;
            auto doB = [&](int bo, const uint4 &pv, std::uint32_t sv, float (&pacc)[RMax]) __attribute__((always_inline)) {
                const int b = b_start + bo;
                const float cur_d = (((b + sb_phase_i) >> 3) == pi_sb0) ? d0 : d1;
                const std::uint32_t ls = (sv >> sc_shift) & 63u;
                const float s_lo = device_fp32_contract::multiply(cur_d, static_cast<float>(static_cast<int>(ls) - 32));
                // Fast GFX9 `v_bfi_b32` + `v_perm_b32` IQ4_XS nibble-LUT decode (-8 VALU/blk vs generic).
                std::uint32_t c03020100 = 0x03020100u;
                asm("" : "+v"(c03020100));
                auto decIQ4 = [&](std::uint32_t w, std::uint32_t &olo, std::uint32_t &ohi) __attribute__((always_inline)) {
                    constexpr std::uint32_t kL0 = 0xbfad9881u, kL1 = 0xf6eaddcfu;
                    constexpr std::uint32_t kL2 = 0x26190d01u, kL3 = 0x71594535u;
                    const std::uint32_t li = w & 0x07070707u;
                    const std::uint32_t lp0 = __builtin_amdgcn_perm(kL1, kL0, li);
                    const std::uint32_t lp1 = __builtin_amdgcn_perm(kL3, kL2, li);
                    std::uint32_t lsel;
                    __asm__("v_bfi_b32 %0, %1, %2, %3" : "=v"(lsel) : "s"(0x04040404u), "v"(w >> 1u), "v"(c03020100));
                    olo = __builtin_amdgcn_perm(lp1, lp0, lsel);
                    const std::uint32_t hw = w >> 4u;
                    const std::uint32_t hi = hw & 0x07070707u;
                    const std::uint32_t hp0 = __builtin_amdgcn_perm(kL1, kL0, hi);
                    const std::uint32_t hp1 = __builtin_amdgcn_perm(kL3, kL2, hi);
                    std::uint32_t hsel;
                    __asm__("v_bfi_b32 %0, %1, %2, %3" : "=v"(hsel) : "s"(0x04040404u), "v"(hw >> 1u), "v"(c03020100));
                    ohi = __builtin_amdgcn_perm(hp1, hp0, hsel);
                };
                std::uint32_t u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u, u4 = 0u, u5 = 0u, u6 = 0u, u7 = 0u;
                decIQ4(pv.x, u0, u4);
                decIQ4(pv.y, u1, u5);
                decIQ4(pv.z, u2, u6);
                decIQ4(pv.w, u3, u7);
                const int w0 = static_cast<int>(u0), w1 = static_cast<int>(u1);
                const int w2 = static_cast<int>(u2), w3 = static_cast<int>(u3);
                const int w4 = static_cast<int>(u4), w5 = static_cast<int>(u5);
                const int w6 = static_cast<int>(u6), w7 = static_cast<int>(u7);
                auto dotRow = [&](int sr, float acc) __attribute__((always_inline)) -> float {
                    const int4 a0 = q8_i4[sr * 160 + b * 2];
                    int dv = rocm_integer_contract::signedDot4(a0.x, w0, 0);
                    dv = rocm_integer_contract::signedDot4(a0.y, w1, dv);
                    dv = rocm_integer_contract::signedDot4(a0.z, w2, dv);
                    dv = rocm_integer_contract::signedDot4(a0.w, w3, dv);
                    const int4 a1 = q8_i4[sr * 160 + b * 2 + 1];
                    dv = rocm_integer_contract::signedDot4(a1.x, w4, dv);
                    dv = rocm_integer_contract::signedDot4(a1.y, w5, dv);
                    dv = rocm_integer_contract::signedDot4(a1.z, w6, dv);
                    dv = rocm_integer_contract::signedDot4(a1.w, w7, dv);
                    return device_fp32_contract::add(
                        acc, device_native_quantised_contract::singleScaleBlock(dv, s_lo, lds_meta[sr * 80 + b].x));
                };
                pacc[0] = dotRow(sr0, pacc[0]);
                if constexpr (RMax == 2)
                    pacc[1] = dotRow(sr1, pacc[1]);
            };
#pragma unroll 1
            for (int pi = 0; pi < (p_end - p_beg); ++pi)
            {
                const int bo0 = pi * 5;
                pi_sb0 = (b_start + bo0 + sb_phase_i) >> 3;
                d0 = __half2float(__ushort_as_half(db_sb0));
                d1 = __half2float(__ushort_as_half(db_sb1));
                const int nxt_sb0 = (b_start + bo0 + 5 + sb_phase_i) >> 3;
                db_sb0 = ldL116Soff(r_m, m_base, clampSb(nxt_sb0) * m_step);
                db_sb1 = ldL116Soff(r_m, m_base, clampSb(nxt_sb0 + 1) * m_step);
                const int b5 = (bo0 + 5 < n_blk) ? (bo0 + 5) : (n_blk - 1);
                const int b6 = (bo0 + 6 < n_blk) ? (bo0 + 6) : (n_blk - 1);
                const int b7 = (bo0 + 7 < n_blk) ? (bo0 + 7) : (n_blk - 1);
                float pacc[RMax]{};
                if constexpr (Pipe == 3)
                {
                    doB(bo0 + 0, p0, s0, pacc); ldB(bo0 + 3, p0, s0);
                    doB(bo0 + 1, p1, s1, pacc); ldB(bo0 + 4, p1, s1);
                    doB(bo0 + 2, p2, s2, pacc); ldB(b5, p2, s2);
                    doB(bo0 + 3, p0, s0, pacc); ldB(b6, p0, s0);
                    doB(bo0 + 4, p1, s1, pacc); ldB(b7, p1, s1);
                    const uint4 tp = p2; const std::uint32_t ts = s2;
                    p2 = p1; s2 = s1; p1 = p0; s1 = s0; p0 = tp; s0 = ts;
                }
                else
                {
                    ldB(bo0 + 1, p1, s1); doB(bo0 + 0, p0, s0, pacc);
                    ldB(bo0 + 2, p0, s0); doB(bo0 + 1, p1, s1, pacc);
                    ldB(bo0 + 3, p1, s1); doB(bo0 + 2, p0, s0, pacc);
                    ldB(bo0 + 4, p0, s0); doB(bo0 + 3, p1, s1, pacc);
                    if (bo0 + 5 < n_blk) ldB(bo0 + 5, p1, s1);
                    doB(bo0 + 4, p0, s0, pacc);
                    p0 = p1; s0 = s1;
                }
                storePart(pi, pacc);
            }
        }
        else if constexpr (CB == 12)
        {
            const std::uint32_t p_base = lin_base * 12u;
            const std::uint32_t p_step = n * 12u;
            const std::uint32_t m_base = (static_cast<std::uint32_t>(sb_u0) * n + col_u) * 2u;
            const std::uint32_t m_step = n * 2u;
            auto ldB = [&](int bo, uint4 &pv) __attribute__((always_inline)) {
                pv = ldSlc3Soff(r_p, p_base, static_cast<std::uint32_t>(bo) * p_step);
            };
            int cur_sb = sb_u0;
            float cur_d = __half2float(__ushort_as_half(ldL116Soff(r_m, m_base, 0u)));
            uint4 p0{}, p1{}, p2{};
            ldB(0, p0);
            if constexpr (Pipe == 3)
            {
                ldB(1, p1);
                ldB(2, p2);
            }
            auto doB = [&](int bo, const uint4 &pv, float (&pacc)[RMax]) __attribute__((always_inline)) {
                const int b = b_start + bo;
                const int sb = (b + sb_phase_i) >> 3;
                if (sb != cur_sb)
                {
                    cur_sb = sb;
                    cur_d = __half2float(__ushort_as_half(
                        ldL116Soff(r_m, m_base, static_cast<std::uint32_t>(sb - sb_u0) * m_step)));
                }
                const std::uint32_t idx0 = pv.x, idx1 = pv.y, raw_signs = pv.z;
                const std::uint32_t signs32 = ::llaminar2::rocm_native_metadata::restoreSignParityWord<12u>(raw_signs);
                const std::uint32_t code = ((raw_signs & 0x80808080u) * 0x00204081u) >> 28u;
                const float raw_sc = device_fp32_contract::multiply(
                    device_fp32_contract::multiply(cur_d, 0.5f + static_cast<float>(code)), 0.5f);
                const float s_lo = __fadd_rn(__half2float(__float2half_rn(raw_sc)), 0.0f);
                const int w0 = static_cast<int>(fast_cb::applySigns4NonZero(iq3_lds_grid[idx0 & 0xFFu], signs32 & 0x0Fu));
                const int w1 = static_cast<int>(fast_cb::applySigns4NonZero(iq3_lds_grid[(idx0 >> 8u) & 0xFFu], (signs32 >> 4u) & 0x0Fu));
                const int w2 = static_cast<int>(fast_cb::applySigns4NonZero(iq3_lds_grid[(idx0 >> 16u) & 0xFFu], (signs32 >> 8u) & 0x0Fu));
                const int w3 = static_cast<int>(fast_cb::applySigns4NonZero(iq3_lds_grid[(idx0 >> 24u) & 0xFFu], (signs32 >> 12u) & 0x0Fu));
                int dv0 = 0, dv1 = 0;
                {
                    const int4 a0 = q8_i4[sr0 * 160 + b * 2];
                    dv0 = rocm_integer_contract::signedDot4(a0.x, w0, 0);
                    dv0 = rocm_integer_contract::signedDot4(a0.y, w1, dv0);
                    dv0 = rocm_integer_contract::signedDot4(a0.z, w2, dv0);
                    dv0 = rocm_integer_contract::signedDot4(a0.w, w3, dv0);
                }
                if constexpr (RMax == 2)
                {
                    const int4 a0 = q8_i4[sr1 * 160 + b * 2];
                    dv1 = rocm_integer_contract::signedDot4(a0.x, w0, 0);
                    dv1 = rocm_integer_contract::signedDot4(a0.y, w1, dv1);
                    dv1 = rocm_integer_contract::signedDot4(a0.z, w2, dv1);
                    dv1 = rocm_integer_contract::signedDot4(a0.w, w3, dv1);
                }
                const int w4 = static_cast<int>(fast_cb::applySigns4NonZero(iq3_lds_grid[idx1 & 0xFFu], (signs32 >> 16u) & 0x0Fu));
                const int w5 = static_cast<int>(fast_cb::applySigns4NonZero(iq3_lds_grid[(idx1 >> 8u) & 0xFFu], (signs32 >> 20u) & 0x0Fu));
                const int w6 = static_cast<int>(fast_cb::applySigns4NonZero(iq3_lds_grid[(idx1 >> 16u) & 0xFFu], (signs32 >> 24u) & 0x0Fu));
                const int w7 = static_cast<int>(fast_cb::applySigns4NonZero(iq3_lds_grid[(idx1 >> 24u) & 0xFFu], (signs32 >> 28u) & 0x0Fu));
                {
                    const int4 a1 = q8_i4[sr0 * 160 + b * 2 + 1];
                    dv0 = rocm_integer_contract::signedDot4(a1.x, w4, dv0);
                    dv0 = rocm_integer_contract::signedDot4(a1.y, w5, dv0);
                    dv0 = rocm_integer_contract::signedDot4(a1.z, w6, dv0);
                    dv0 = rocm_integer_contract::signedDot4(a1.w, w7, dv0);
                    pacc[0] = device_fp32_contract::add(
                        pacc[0], device_native_quantised_contract::singleScaleBlock(dv0, s_lo, lds_meta[sr0 * 80 + b].x));
                }
                if constexpr (RMax == 2)
                {
                    const int4 a1 = q8_i4[sr1 * 160 + b * 2 + 1];
                    dv1 = rocm_integer_contract::signedDot4(a1.x, w4, dv1);
                    dv1 = rocm_integer_contract::signedDot4(a1.y, w5, dv1);
                    dv1 = rocm_integer_contract::signedDot4(a1.z, w6, dv1);
                    dv1 = rocm_integer_contract::signedDot4(a1.w, w7, dv1);
                    pacc[1] = device_fp32_contract::add(
                        pacc[1], device_native_quantised_contract::singleScaleBlock(dv1, s_lo, lds_meta[sr1 * 80 + b].x));
                }
            };
            const int n_blk = b_end - b_start;
#pragma unroll 1
            for (int pi = 0; pi < (p_end - p_beg); ++pi)
            {
                const int bo0 = pi * 5;
                float pacc[RMax]{};
                if constexpr (Pipe == 3)
                {
                    doB(bo0 + 0, p0, pacc); ldB(bo0 + 3, p0);
                    doB(bo0 + 1, p1, pacc); ldB(bo0 + 4, p1);
                    doB(bo0 + 2, p2, pacc); if (bo0 + 5 < n_blk) ldB(bo0 + 5, p2);
                    doB(bo0 + 3, p0, pacc); if (bo0 + 6 < n_blk) ldB(bo0 + 6, p0);
                    doB(bo0 + 4, p1, pacc); if (bo0 + 7 < n_blk) ldB(bo0 + 7, p1);
                    const uint4 tp = p2;
                    p2 = p1; p1 = p0; p0 = tp;
                }
                else
                {
                    ldB(bo0 + 1, p1); doB(bo0 + 0, p0, pacc);
                    ldB(bo0 + 2, p0); doB(bo0 + 1, p1, pacc);
                    ldB(bo0 + 3, p1); doB(bo0 + 2, p0, pacc);
                    ldB(bo0 + 4, p0); doB(bo0 + 3, p1, pacc);
                    if (bo0 + 5 < n_blk) ldB(bo0 + 5, p1);
                    doB(bo0 + 4, p0, pacc);
                    p0 = p1;
                }
                storePart(pi, pacc);
            }
        }
        else if constexpr (CB == 4)
        {
            const std::uint32_t p_base = lin_base * 16u;
            const std::uint32_t p_step = n * 16u;
            const std::uint32_t s_base = lin_base * 2u;
            const std::uint32_t s_step = n * 2u;
            auto ldB = [&](int bo, uint4 &pv, std::uint16_t &sv) __attribute__((always_inline)) {
                const std::uint32_t uo = static_cast<std::uint32_t>(bo);
                pv = ldSlc4Soff(r_p, p_base, uo * p_step);
                sv = ldL116Soff(r_s, s_base, uo * s_step);
            };
            uint4 p0{}, p1{}, p2{};
            std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u;
            ldB(0, p0, s0);
            if constexpr (Pipe == 3)
            {
                ldB(1, p1, s1);
                ldB(2, p2, s2);
            }
            auto doB = [&](int bo, const uint4 &pv, std::uint16_t sv, float (&pacc)[RMax]) __attribute__((always_inline)) {
                const int b = b_start + bo;
                const float s_lo = __half2float(__ushort_as_half(sv));
                std::uint32_t c03020100 = 0x03020100u;
                asm("" : "+v"(c03020100));
                auto decIQ4 = [&](std::uint32_t w, std::uint32_t &olo, std::uint32_t &ohi) __attribute__((always_inline)) {
                    constexpr std::uint32_t kL0 = 0xbfad9881u, kL1 = 0xf6eaddcfu;
                    constexpr std::uint32_t kL2 = 0x26190d01u, kL3 = 0x71594535u;
                    const std::uint32_t li = w & 0x07070707u;
                    const std::uint32_t lp0 = __builtin_amdgcn_perm(kL1, kL0, li);
                    const std::uint32_t lp1 = __builtin_amdgcn_perm(kL3, kL2, li);
                    std::uint32_t lsel;
                    __asm__("v_bfi_b32 %0, %1, %2, %3" : "=v"(lsel) : "s"(0x04040404u), "v"(w >> 1u), "v"(c03020100));
                    olo = __builtin_amdgcn_perm(lp1, lp0, lsel);
                    const std::uint32_t hw = w >> 4u;
                    const std::uint32_t hi = hw & 0x07070707u;
                    const std::uint32_t hp0 = __builtin_amdgcn_perm(kL1, kL0, hi);
                    const std::uint32_t hp1 = __builtin_amdgcn_perm(kL3, kL2, hi);
                    std::uint32_t hsel;
                    __asm__("v_bfi_b32 %0, %1, %2, %3" : "=v"(hsel) : "s"(0x04040404u), "v"(hw >> 1u), "v"(c03020100));
                    ohi = __builtin_amdgcn_perm(hp1, hp0, hsel);
                };
                std::uint32_t u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u, u4 = 0u, u5 = 0u, u6 = 0u, u7 = 0u;
                decIQ4(pv.x, u0, u4);
                decIQ4(pv.y, u1, u5);
                decIQ4(pv.z, u2, u6);
                decIQ4(pv.w, u3, u7);
                const int w0 = static_cast<int>(u0), w1 = static_cast<int>(u1);
                const int w2 = static_cast<int>(u2), w3 = static_cast<int>(u3);
                const int w4 = static_cast<int>(u4), w5 = static_cast<int>(u5);
                const int w6 = static_cast<int>(u6), w7 = static_cast<int>(u7);
                auto dotRow = [&](int sr, float acc) __attribute__((always_inline)) -> float {
                    const int4 a0 = q8_i4[sr * 160 + b * 2];
                    int dv = rocm_integer_contract::signedDot4(a0.x, w0, 0);
                    dv = rocm_integer_contract::signedDot4(a0.y, w1, dv);
                    dv = rocm_integer_contract::signedDot4(a0.z, w2, dv);
                    dv = rocm_integer_contract::signedDot4(a0.w, w3, dv);
                    const int4 a1 = q8_i4[sr * 160 + b * 2 + 1];
                    dv = rocm_integer_contract::signedDot4(a1.x, w4, dv);
                    dv = rocm_integer_contract::signedDot4(a1.y, w5, dv);
                    dv = rocm_integer_contract::signedDot4(a1.z, w6, dv);
                    dv = rocm_integer_contract::signedDot4(a1.w, w7, dv);
                    return device_fp32_contract::add(
                        acc, device_native_quantised_contract::singleScaleBlock(dv, s_lo, lds_meta[sr * 80 + b].x));
                };
                pacc[0] = dotRow(sr0, pacc[0]);
                if constexpr (RMax == 2)
                    pacc[1] = dotRow(sr1, pacc[1]);
            };
            const int n_blk = b_end - b_start;
#pragma unroll 1
            for (int pi = 0; pi < (p_end - p_beg); ++pi)
            {
                const int bo0 = pi * 5;
                float pacc[RMax]{};
                if constexpr (Pipe == 3)
                {
                    doB(bo0 + 0, p0, s0, pacc); ldB(bo0 + 3, p0, s0);
                    doB(bo0 + 1, p1, s1, pacc); ldB(bo0 + 4, p1, s1);
                    doB(bo0 + 2, p2, s2, pacc); if (bo0 + 5 < n_blk) ldB(bo0 + 5, p2, s2);
                    doB(bo0 + 3, p0, s0, pacc); if (bo0 + 6 < n_blk) ldB(bo0 + 6, p0, s0);
                    doB(bo0 + 4, p1, s1, pacc); if (bo0 + 7 < n_blk) ldB(bo0 + 7, p1, s1);
                    const uint4 tp = p2; const std::uint16_t ts = s2;
                    p2 = p1; s2 = s1; p1 = p0; s1 = s0; p0 = tp; s0 = ts;
                }
                else
                {
                    ldB(bo0 + 1, p1, s1); doB(bo0 + 0, p0, s0, pacc);
                    ldB(bo0 + 2, p0, s0); doB(bo0 + 1, p1, s1, pacc);
                    ldB(bo0 + 3, p1, s1); doB(bo0 + 2, p0, s0, pacc);
                    ldB(bo0 + 4, p0, s0); doB(bo0 + 3, p1, s1, pacc);
                    if (bo0 + 5 < n_blk) ldB(bo0 + 5, p1, s1);
                    doB(bo0 + 4, p0, s0, pacc);
                    p0 = p1; s0 = s1;
                }
                storePart(pi, pacc);
            }
        }
        else if constexpr (CB == 13)
        {
            const std::uint32_t p_base = lin_base * 9u;
            const std::uint32_t p_step = n * 9u;
            const std::uint32_t s_base = lin_base;
            const std::uint32_t s_step = n;
            const std::uint32_t m_base = (static_cast<std::uint32_t>(sb_u0) * n + col_u) * 2u;
            const std::uint32_t m_step = n * 2u;
            auto ldB = [&](int bo, uint2 &pv, std::uint32_t &b8, std::uint32_t &sc) __attribute__((always_inline)) {
                const std::uint32_t poff = static_cast<std::uint32_t>(bo) * p_step;
                pv = ldSlc2Soff(r_p, p_base, poff);
                b8 = ldSlc8Soff(r_p, p_base + 8u, poff);
                sc = ldSlc8Soff(r_s, s_base, static_cast<std::uint32_t>(bo) * s_step);
            };
            int cur_sb = sb_u0;
            float cur_d = __half2float(__ushort_as_half(ldSlc16Soff(r_m, m_base, 0u)));
            uint2 p0{}, p1{};
            std::uint32_t b8_0 = 0u, b8_1 = 0u, sc0 = 0u, sc1 = 0u;
            ldB(0, p0, b8_0, sc0);
            auto doB = [&](int bo, const uint2 &pv, std::uint32_t b8, std::uint32_t sc, float (&pacc)[RMax]) __attribute__((always_inline)) {
                const int b = b_start + bo;
                const int sb = (b + sb_phase_i) >> 3;
                if (sb != cur_sb)
                {
                    cur_sb = sb;
                    cur_d = __half2float(__ushort_as_half(
                        ldSlc16Soff(r_m, m_base, static_cast<std::uint32_t>(sb - sb_u0) * m_step)));
                }
                const std::uint32_t idx_w = pv.x;
                const std::uint32_t qh_byte = pv.y & 0xFFu;
                const std::uint32_t signs32 = (pv.y >> 8u) | (b8 << 24u);
                const std::uint64_t g0 = iq2_lds_grid[(idx_w & 0xFFu) | ((qh_byte & 0x3u) << 8u)];
                const std::uint64_t g1 = iq2_lds_grid[((idx_w >> 8u) & 0xFFu) | (((qh_byte >> 2u) & 0x3u) << 8u)];
                const int w0 = static_cast<int>(fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g0), signs32 & 0x0Fu));
                const int w1 = static_cast<int>(fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g0 >> 32u), (signs32 >> 4u) & 0x0Fu));
                const int w2 = static_cast<int>(fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g1), (signs32 >> 8u) & 0x0Fu));
                const int w3 = static_cast<int>(fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g1 >> 32u), (signs32 >> 12u) & 0x0Fu));
                int dlo0 = 0, dlo1 = 0;
                {
                    const int4 a0 = q8_i4[sr0 * 160 + b * 2];
                    dlo0 = rocm_integer_contract::signedDot4(a0.x, w0, 0);
                    dlo0 = rocm_integer_contract::signedDot4(a0.y, w1, dlo0);
                    dlo0 = rocm_integer_contract::signedDot4(a0.z, w2, dlo0);
                    dlo0 = rocm_integer_contract::signedDot4(a0.w, w3, dlo0);
                }
                if constexpr (RMax == 2)
                {
                    const int4 a0 = q8_i4[sr1 * 160 + b * 2];
                    dlo1 = rocm_integer_contract::signedDot4(a0.x, w0, 0);
                    dlo1 = rocm_integer_contract::signedDot4(a0.y, w1, dlo1);
                    dlo1 = rocm_integer_contract::signedDot4(a0.z, w2, dlo1);
                    dlo1 = rocm_integer_contract::signedDot4(a0.w, w3, dlo1);
                }
                const std::uint64_t g2 = iq2_lds_grid[((idx_w >> 16u) & 0xFFu) | (((qh_byte >> 4u) & 0x3u) << 8u)];
                const std::uint64_t g3 = iq2_lds_grid[((idx_w >> 24u) & 0xFFu) | (((qh_byte >> 6u) & 0x3u) << 8u)];
                const int w4 = static_cast<int>(fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g2), (signs32 >> 16u) & 0x0Fu));
                const int w5 = static_cast<int>(fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g2 >> 32u), (signs32 >> 20u) & 0x0Fu));
                const int w6 = static_cast<int>(fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g3), (signs32 >> 24u) & 0x0Fu));
                const int w7 = static_cast<int>(fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g3 >> 32u), (signs32 >> 28u) & 0x0Fu));
                const float s_lo = device_fp32_contract::multiply(
                    device_fp32_contract::multiply(cur_d, 0.5f + static_cast<float>(sc & 15u)), 0.25f);
                const float s_hi = device_fp32_contract::multiply(
                    device_fp32_contract::multiply(cur_d, 0.5f + static_cast<float>((sc >> 4u) & 15u)), 0.25f);
                {
                    const int4 a1 = q8_i4[sr0 * 160 + b * 2 + 1];
                    int dhi0 = rocm_integer_contract::signedDot4(a1.x, w4, 0);
                    dhi0 = rocm_integer_contract::signedDot4(a1.y, w5, dhi0);
                    dhi0 = rocm_integer_contract::signedDot4(a1.z, w6, dhi0);
                    dhi0 = rocm_integer_contract::signedDot4(a1.w, w7, dhi0);
                    pacc[0] = device_fp32_contract::add(
                        pacc[0], device_native_quantised_contract::dualScaleBlock(
                                     dlo0, dhi0, s_lo, s_hi, lds_meta_x[sr0 * 80 + b]));
                }
                if constexpr (RMax == 2)
                {
                    const int4 a1 = q8_i4[sr1 * 160 + b * 2 + 1];
                    int dhi1 = rocm_integer_contract::signedDot4(a1.x, w4, 0);
                    dhi1 = rocm_integer_contract::signedDot4(a1.y, w5, dhi1);
                    dhi1 = rocm_integer_contract::signedDot4(a1.z, w6, dhi1);
                    dhi1 = rocm_integer_contract::signedDot4(a1.w, w7, dhi1);
                    pacc[1] = device_fp32_contract::add(
                        pacc[1], device_native_quantised_contract::dualScaleBlock(
                                     dlo1, dhi1, s_lo, s_hi, lds_meta_x[sr1 * 80 + b]));
                }
            };
            const int n_blk = b_end - b_start;
#pragma unroll 1
            for (int pi = 0; pi < (p_end - p_beg); ++pi)
            {
                const int bo0 = pi * 5;
                float pacc[RMax]{};
                ldB(bo0 + 1, p1, b8_1, sc1); doB(bo0 + 0, p0, b8_0, sc0, pacc);
                ldB(bo0 + 2, p0, b8_0, sc0); doB(bo0 + 1, p1, b8_1, sc1, pacc);
                ldB(bo0 + 3, p1, b8_1, sc1); doB(bo0 + 2, p0, b8_0, sc0, pacc);
                ldB(bo0 + 4, p0, b8_0, sc0); doB(bo0 + 3, p1, b8_1, sc1, pacc);
                if (bo0 + 5 < n_blk) ldB(bo0 + 5, p1, b8_1, sc1);
                doB(bo0 + 4, p0, b8_0, sc0, pacc);
                p0 = p1; b8_0 = b8_1; sc0 = sc1;
                storePart(pi, pacc);
            }
        }
        else if constexpr (CB == 14)
        {
            const std::uint32_t p_base = lin_base * 9u;
            const std::uint32_t p_step = n * 9u;
            const std::uint32_t m_base = (static_cast<std::uint32_t>(sb_u0) * n + col_u) * 2u;
            const std::uint32_t m_step = n * 2u;
            auto ldB = [&](int bo, uint2 &pv, std::uint32_t &b8) __attribute__((always_inline)) {
                const std::uint32_t poff = static_cast<std::uint32_t>(bo) * p_step;
                pv = ldSlc2Soff(r_p, p_base, poff);
                b8 = ldSlc8Soff(r_p, p_base + 8u, poff);
            };
            int cur_sb = sb_u0;
            std::uint16_t cur_db = ldSlc16Soff(r_m, m_base, 0u);
            bool cur_d_non_nan = (__ballot((cur_db & 0x7FFFu) > 0x7C00u) == 0ull);
            float cur_d = __half2float(__ushort_as_half(cur_db));
            uint2 p0{}, p1{};
            std::uint32_t b8_0 = 0u, b8_1 = 0u;
            ldB(0, p0, b8_0);
            auto doB = [&](int bo, const uint2 &pv, std::uint32_t b8, float (&pacc)[RMax]) __attribute__((always_inline)) {
                const int b = b_start + bo;
                const int sb = (b + sb_phase_i) >> 3;
                if (sb != cur_sb)
                {
                    cur_sb = sb;
                    cur_db = ldSlc16Soff(r_m, m_base, static_cast<std::uint32_t>(sb - sb_u0) * m_step);
                    cur_d_non_nan = (__ballot((cur_db & 0x7FFFu) > 0x7C00u) == 0ull);
                    cur_d = __half2float(__ushort_as_half(cur_db));
                }
                const std::uint32_t idx_w = pv.x;
                const std::uint32_t qh_byte = pv.y & 0xFFu;
                const std::uint32_t raw_signs = (pv.y >> 8u) | (b8 << 24u);
                const std::uint32_t signs32 = ::llaminar2::rocm_native_metadata::restoreSignParityWord<14u>(raw_signs);
                const std::uint64_t g0 = iq2_lds_grid[(idx_w & 0xFFu) | ((qh_byte & 0x1u) << 8u)];
                const std::uint64_t g1 = iq2_lds_grid[((idx_w >> 8u) & 0xFFu) | (((qh_byte >> 1u) & 0x1u) << 8u)];
                const int w0 = static_cast<int>(fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g0), signs32 & 0x0Fu));
                const int w1 = static_cast<int>(fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g0 >> 32u), (signs32 >> 4u) & 0x0Fu));
                const int w2 = static_cast<int>(fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g1), (signs32 >> 8u) & 0x0Fu));
                const int w3 = static_cast<int>(fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g1 >> 32u), (signs32 >> 12u) & 0x0Fu));
                int dlo0 = 0, dlo1 = 0;
                {
                    const int4 a0 = q8_i4[sr0 * 160 + b * 2];
                    dlo0 = rocm_integer_contract::signedDot4(a0.x, w0, 0);
                    dlo0 = rocm_integer_contract::signedDot4(a0.y, w1, dlo0);
                    dlo0 = rocm_integer_contract::signedDot4(a0.z, w2, dlo0);
                    dlo0 = rocm_integer_contract::signedDot4(a0.w, w3, dlo0);
                }
                if constexpr (RMax == 2)
                {
                    const int4 a0 = q8_i4[sr1 * 160 + b * 2];
                    dlo1 = rocm_integer_contract::signedDot4(a0.x, w0, 0);
                    dlo1 = rocm_integer_contract::signedDot4(a0.y, w1, dlo1);
                    dlo1 = rocm_integer_contract::signedDot4(a0.z, w2, dlo1);
                    dlo1 = rocm_integer_contract::signedDot4(a0.w, w3, dlo1);
                }
                const std::uint64_t g2 = iq2_lds_grid[((idx_w >> 16u) & 0xFFu) | (((qh_byte >> 2u) & 0x1u) << 8u)];
                const std::uint64_t g3 = iq2_lds_grid[((idx_w >> 24u) & 0xFFu) | (((qh_byte >> 3u) & 0x1u) << 8u)];
                const int w4 = static_cast<int>(fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g2), (signs32 >> 16u) & 0x0Fu));
                const int w5 = static_cast<int>(fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g2 >> 32u), (signs32 >> 20u) & 0x0Fu));
                const int w6 = static_cast<int>(fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g3), (signs32 >> 24u) & 0x0Fu));
                const int w7 = static_cast<int>(fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g3 >> 32u), (signs32 >> 28u) & 0x0Fu));
                const std::uint32_t code_lo = fast_cb::fastCode4FromSigns(raw_signs);
                const std::uint32_t code_hi = (qh_byte >> 4u) & 15u;
                const float raw_lo = device_fp32_contract::multiply(
                    device_fp32_contract::multiply(cur_d, 0.5f + static_cast<float>(code_lo)), 0.25f);
                const float raw_hi = device_fp32_contract::multiply(
                    device_fp32_contract::multiply(cur_d, 0.5f + static_cast<float>(code_hi)), 0.25f);
                const float s_lo = fast_cb::fastPreparedHalfScale(raw_lo, cur_d_non_nan);
                const float s_hi = fast_cb::fastPreparedHalfScale(raw_hi, cur_d_non_nan);
                {
                    const int4 a1 = q8_i4[sr0 * 160 + b * 2 + 1];
                    int dhi0 = rocm_integer_contract::signedDot4(a1.x, w4, 0);
                    dhi0 = rocm_integer_contract::signedDot4(a1.y, w5, dhi0);
                    dhi0 = rocm_integer_contract::signedDot4(a1.z, w6, dhi0);
                    dhi0 = rocm_integer_contract::signedDot4(a1.w, w7, dhi0);
                    pacc[0] = device_fp32_contract::add(
                        pacc[0], device_native_quantised_contract::dualScaleBlock(
                                     dlo0, dhi0, s_lo, s_hi, lds_meta[sr0 * 80 + b].x));
                }
                if constexpr (RMax == 2)
                {
                    const int4 a1 = q8_i4[sr1 * 160 + b * 2 + 1];
                    int dhi1 = rocm_integer_contract::signedDot4(a1.x, w4, 0);
                    dhi1 = rocm_integer_contract::signedDot4(a1.y, w5, dhi1);
                    dhi1 = rocm_integer_contract::signedDot4(a1.z, w6, dhi1);
                    dhi1 = rocm_integer_contract::signedDot4(a1.w, w7, dhi1);
                    pacc[1] = device_fp32_contract::add(
                        pacc[1], device_native_quantised_contract::dualScaleBlock(
                                     dlo1, dhi1, s_lo, s_hi, lds_meta[sr1 * 80 + b].x));
                }
            };
            const int n_blk = b_end - b_start;
#pragma unroll 1
            for (int pi = 0; pi < (p_end - p_beg); ++pi)
            {
                const int bo0 = pi * 5;
                float pacc[RMax]{};
                ldB(bo0 + 1, p1, b8_1); doB(bo0 + 0, p0, b8_0, pacc);
                ldB(bo0 + 2, p0, b8_0); doB(bo0 + 1, p1, b8_1, pacc);
                ldB(bo0 + 3, p1, b8_1); doB(bo0 + 2, p0, b8_0, pacc);
                ldB(bo0 + 4, p0, b8_0); doB(bo0 + 3, p1, b8_1, pacc);
                if (bo0 + 5 < n_blk) ldB(bo0 + 5, p1, b8_1);
                doB(bo0 + 4, p0, b8_0, pacc);
                p0 = p1; b8_0 = b8_1;
                storePart(pi, pacc);
            }
        }
        else if constexpr (CB == 15)
        {
            const std::uint32_t p_base = lin_base * 8u;
            const std::uint32_t p_step = n * 8u;
            const std::uint32_t m_base = (static_cast<std::uint32_t>(sb_u0) * n + col_u) * 2u;
            const std::uint32_t m_step = n * 2u;
            auto ldB = [&](int bo, uint2 &pv) __attribute__((always_inline)) {
                pv = ldSlc2Soff(r_p, p_base, static_cast<std::uint32_t>(bo) * p_step);
            };
            const int n_blk = b_end - b_start;
            const int sb_max = (b_end - 1 + sb_phase_i) >> 3;
            auto clampSb = [&](int sb) __attribute__((always_inline)) -> std::uint32_t {
                return static_cast<std::uint32_t>((sb <= sb_max ? sb : sb_max) - sb_u0);
            };
            std::uint16_t db_sb0 = ldL116Soff(r_m, m_base, 0u);
            std::uint16_t db_sb1 = ldL116Soff(r_m, m_base, clampSb(sb_u0 + 1) * m_step);
            uint2 p0{}, p1{}, p2{};
            ldB(0, p0);
            if constexpr (Pipe == 3)
            {
                ldB(1, p1);
                ldB(2, p2);
            }
            float d0 = 0.0f, d1 = 0.0f;
            bool pi_non_nan = true;
            int pi_sb0 = sb_u0;
            auto doB = [&](int bo, const uint2 &pv, float (&pacc)[RMax]) __attribute__((always_inline)) {
                const int b = b_start + bo;
                const float cur_d = (((b + sb_phase_i) >> 3) == pi_sb0) ? d0 : d1;
                const std::uint32_t idx_w = pv.x, raw_signs = pv.y;
                const std::uint32_t signs32 = ::llaminar2::rocm_native_metadata::restoreSignParityWord<15u>(raw_signs);
                const std::uint32_t code = fast_cb::fastCode4FromSigns(raw_signs);
                const float raw_sc = device_fp32_contract::multiply(
                    device_fp32_contract::multiply(cur_d, 0.5f + static_cast<float>(code)), 0.25f);
                const float s_lo = fast_cb::fastPreparedHalfScale(raw_sc, pi_non_nan);
                const std::uint64_t g0 = iq2_lds_grid[idx_w & 0xFFu];
                const std::uint64_t g1 = iq2_lds_grid[(idx_w >> 8u) & 0xFFu];
                const int w0 = static_cast<int>(fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g0), signs32 & 0x0Fu));
                const int w1 = static_cast<int>(fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g0 >> 32u), (signs32 >> 4u) & 0x0Fu));
                const int w2 = static_cast<int>(fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g1), (signs32 >> 8u) & 0x0Fu));
                const int w3 = static_cast<int>(fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g1 >> 32u), (signs32 >> 12u) & 0x0Fu));
                int dv0 = 0, dv1 = 0;
                {
                    const int4 a0 = q8_i4[sr0 * 160 + b * 2];
                    dv0 = rocm_integer_contract::signedDot4(a0.x, w0, 0);
                    dv0 = rocm_integer_contract::signedDot4(a0.y, w1, dv0);
                    dv0 = rocm_integer_contract::signedDot4(a0.z, w2, dv0);
                    dv0 = rocm_integer_contract::signedDot4(a0.w, w3, dv0);
                }
                if constexpr (RMax == 2)
                {
                    const int4 a0 = q8_i4[sr1 * 160 + b * 2];
                    dv1 = rocm_integer_contract::signedDot4(a0.x, w0, 0);
                    dv1 = rocm_integer_contract::signedDot4(a0.y, w1, dv1);
                    dv1 = rocm_integer_contract::signedDot4(a0.z, w2, dv1);
                    dv1 = rocm_integer_contract::signedDot4(a0.w, w3, dv1);
                }
                const std::uint64_t g2 = iq2_lds_grid[(idx_w >> 16u) & 0xFFu];
                const std::uint64_t g3 = iq2_lds_grid[(idx_w >> 24u) & 0xFFu];
                const int w4 = static_cast<int>(fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g2), (signs32 >> 16u) & 0x0Fu));
                const int w5 = static_cast<int>(fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g2 >> 32u), (signs32 >> 20u) & 0x0Fu));
                const int w6 = static_cast<int>(fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g3), (signs32 >> 24u) & 0x0Fu));
                const int w7 = static_cast<int>(fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g3 >> 32u), (signs32 >> 28u) & 0x0Fu));
                {
                    const int4 a1 = q8_i4[sr0 * 160 + b * 2 + 1];
                    dv0 = rocm_integer_contract::signedDot4(a1.x, w4, dv0);
                    dv0 = rocm_integer_contract::signedDot4(a1.y, w5, dv0);
                    dv0 = rocm_integer_contract::signedDot4(a1.z, w6, dv0);
                    dv0 = rocm_integer_contract::signedDot4(a1.w, w7, dv0);
                    pacc[0] = device_fp32_contract::add(
                        pacc[0], device_native_quantised_contract::singleScaleBlock(dv0, s_lo, lds_meta[sr0 * 80 + b].x));
                }
                if constexpr (RMax == 2)
                {
                    const int4 a1 = q8_i4[sr1 * 160 + b * 2 + 1];
                    dv1 = rocm_integer_contract::signedDot4(a1.x, w4, dv1);
                    dv1 = rocm_integer_contract::signedDot4(a1.y, w5, dv1);
                    dv1 = rocm_integer_contract::signedDot4(a1.z, w6, dv1);
                    dv1 = rocm_integer_contract::signedDot4(a1.w, w7, dv1);
                    pacc[1] = device_fp32_contract::add(
                        pacc[1], device_native_quantised_contract::singleScaleBlock(dv1, s_lo, lds_meta[sr1 * 80 + b].x));
                }
            };
#pragma unroll 1
            for (int pi = 0; pi < (p_end - p_beg); ++pi)
            {
                const int bo0 = pi * 5;
                pi_sb0 = (b_start + bo0 + sb_phase_i) >> 3;
                pi_non_nan = (__ballot(((db_sb0 & 0x7FFFu) > 0x7C00u) || ((db_sb1 & 0x7FFFu) > 0x7C00u)) == 0ull);
                d0 = __half2float(__ushort_as_half(db_sb0));
                d1 = __half2float(__ushort_as_half(db_sb1));
                const int nxt_sb0 = (b_start + bo0 + 5 + sb_phase_i) >> 3;
                db_sb0 = ldL116Soff(r_m, m_base, clampSb(nxt_sb0) * m_step);
                db_sb1 = ldL116Soff(r_m, m_base, clampSb(nxt_sb0 + 1) * m_step);
                const int b5 = (bo0 + 5 < n_blk) ? (bo0 + 5) : (n_blk - 1);
                const int b6 = (bo0 + 6 < n_blk) ? (bo0 + 6) : (n_blk - 1);
                const int b7 = (bo0 + 7 < n_blk) ? (bo0 + 7) : (n_blk - 1);
                float pacc[RMax]{};
                if constexpr (Pipe == 3)
                {
                    doB(bo0 + 0, p0, pacc); ldB(bo0 + 3, p0);
                    doB(bo0 + 1, p1, pacc); ldB(bo0 + 4, p1);
                    doB(bo0 + 2, p2, pacc); ldB(b5, p2);
                    doB(bo0 + 3, p0, pacc); ldB(b6, p0);
                    doB(bo0 + 4, p1, pacc); ldB(b7, p1);
                    const uint2 tp = p2;
                    p2 = p1; p1 = p0; p0 = tp;
                }
                else
                {
                    ldB(bo0 + 1, p1); doB(bo0 + 0, p0, pacc);
                    ldB(bo0 + 2, p0); doB(bo0 + 1, p1, pacc);
                    ldB(bo0 + 3, p1); doB(bo0 + 2, p0, pacc);
                    ldB(bo0 + 4, p0); doB(bo0 + 3, p1, pacc);
                    if (bo0 + 5 < n_blk) ldB(bo0 + 5, p1);
                    doB(bo0 + 4, p0, pacc);
                    p0 = p1;
                }
                storePart(pi, pacc);
            }
        }
        if (!is_hi_u)
        {
            lds_mat_base[wlane] = lo0;
            if constexpr (RMax == 2)
                lds_mat_base[row_st_u + wlane] = lo1;
        }
#else
        (void)up; (void)col; (void)p_beg; (void)p_end; (void)is_hi;
        (void)sr0; (void)sr1; (void)q8_i4; (void)lds_meta; (void)iq3_lds_grid; (void)iq2_lds_grid;
        (void)lds_mat_base; (void)row_stride; (void)nc; (void)wlane; (void)lds_meta_x;
#endif
    }

    /**
     * @brief Zero-atomic 1-pass 1-barrier 240-group 64-col 4-wave `Rot3` `SLC` Phase-5 Routed
     *        Gate+Up+SwiGLU+Q8 with static 2-wave parallel row fold (`7 * 1152 * 4 = 32,256 B <= 34,816 B`).
     *
     * When `n_chunks <= 79 && E_total <= 576`, idle group `u == 79` (`bid 0..2`, `waves 12..14` = 576
     * threads) validates `selectMoEIntermediateShardRow` for every selected expert bit in
     * `lds_saved_mask_all` concurrently with Phase 5 (keeping all 60 CTAs active) and returns `true`.
     * Returns `false` for `n_active <= 0` (all-remote EP), `n_chunks == 80`, or `E_total > 576`,
     * leaving Phase 7 to run the validation pass.
     */
    template <int CB, typename ActEidT = std::int32_t, typename ActCntT = std::int32_t, typename ActSlotT = std::int16_t>
    __device__ __forceinline__ bool runP5RoutedGU64Col4wCompact8(
        const DeviceMoELayerRuntimeView *rt,
        const std::uint8_t *local_mask_ptr,
        const std::uint32_t *lds_saved_mask_all,
        int E_total,
        const DeviceMoEPlacementBankView &bank,
        const ActEidT *lds_act_eid,
        const ActCntT *lds_act_cnt,
        const ActSlotT *lds_act_slots,
        int n_active,
        int fr_runtime,
        const std::int8_t *p5_mixed_q8,
        const float2 *p5_mixed_meta,
        const std::uint32_t *iq3_lds_grid,
        const std::uint64_t *iq2_lds_grid,
        float *p5_fold,
        std::uint8_t *chunk_lds,
        std::uint32_t &n_chunks_lds,
        std::int8_t *routed_q8,
        float2 *routed_meta,
        int bid,
        int wave,
        int wlane) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        if (n_active <= 0)
            return false;
        const float *meta_x_eff = nullptr;
        const std::uint64_t *iq2_eff = iq2_lds_grid;
        float *fold_eff = p5_fold;
        if constexpr (CB == 13)
        {
            // Phase 4bc is finished; compact symmetric meta.x (2,560 B) + slide 8 KB iq2s_grid
            // from [25600, 33792) to [23040, 31232) so 32,256 B p5_fold fits in [31232, 63488)
            // with pure AS(3) provenance (zero flat_load, full 1024-entry iq2s_grid in LDS!).
            const int tid_all = (wave << 6) | wlane;
            const std::uint64_t g_reg = iq2_lds_grid[tid_all];
            const float mx_reg = (tid_all < 640) ? p5_mixed_meta[tid_all].x : 0.0f;
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            auto *raw_base = reinterpret_cast<std::uint8_t *>(const_cast<std::int8_t *>(p5_mixed_q8));
            auto *mx_dst = reinterpret_cast<float *>(raw_base + 20480u);
            auto *iq_dst = reinterpret_cast<std::uint64_t *>(raw_base + 23040u);
            if (tid_all < 640)
                mx_dst[tid_all] = mx_reg;
            iq_dst[tid_all] = g_reg;
            meta_x_eff = mx_dst;
            iq2_eff = iq_dst;
            fold_eff = reinterpret_cast<float *>(raw_base + 31232u);
        }
        const std::uint32_t fr_u = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(fr_runtime));
        auto *chunk_eid = reinterpret_cast<std::uint16_t *>(chunk_lds);      // 160 B [80]
        auto *chunk_sl0 = reinterpret_cast<std::uint8_t *>(chunk_lds + 160u); // 80 B [80]
        auto *chunk_sl1 = reinterpret_cast<std::int8_t *>(chunk_lds + 240u);  // 80 B [80]

        if (wave == 0)
        {
            const int cnt = (wlane < n_active) ? static_cast<int>(lds_act_cnt[wlane]) : 0;
            const int np = cnt >> 1;
            const int nr = cnt & 1;
            int inc_p = np, inc_r = nr;
#pragma unroll
            for (int d = 1; d < 64; d <<= 1)
            {
                const int up_p = __shfl_up(inc_p, d, 64);
                const int up_r = __shfl_up(inc_r, d, 64);
                if (wlane >= d) { inc_p += up_p; inc_r += up_r; }
            }
            const int pair_off = inc_p - np;
            const int rem_off = inc_r - nr;
            const int tot_pairs = __shfl(inc_p, 63, 64);
            const int tot_rem64 = __shfl(inc_r, 63, 64);
            if (wlane < n_active)
            {
                const std::uint16_t eid16 = static_cast<std::uint16_t>(lds_act_eid[wlane]) | ((cnt > 2) ? 0x8000u : 0u);
#pragma unroll 1
                for (int k = 0; k < np; ++k)
                {
                    const int c = pair_off + k;
                    chunk_eid[c] = eid16;
                    chunk_sl0[c] = static_cast<std::uint8_t>(lds_act_slots[wlane * 8 + k * 2]);
                    chunk_sl1[c] = static_cast<std::int8_t>(lds_act_slots[wlane * 8 + k * 2 + 1]);
                }
                if (nr != 0)
                {
                    const int c = tot_pairs + rem_off;
                    chunk_eid[c] = eid16;
                    chunk_sl0[c] = static_cast<std::uint8_t>(lds_act_slots[wlane * 8 + cnt - 1]);
                    chunk_sl1[c] = static_cast<std::int8_t>(-1);
                }
            }
            if (wlane + 64 < n_active)
            {
                const int u = 64 + wlane;
                const int c = tot_pairs + tot_rem64 + wlane;
                chunk_eid[c] = static_cast<std::uint16_t>(lds_act_eid[u]);
                chunk_sl0[c] = static_cast<std::uint8_t>(lds_act_slots[u * 8]);
                chunk_sl1[c] = static_cast<std::int8_t>(-1);
            }
            if (wlane == 0)
                n_chunks_lds = static_cast<std::uint32_t>(
                    tot_pairs + tot_rem64 + ((n_active > 64) ? (n_active - 64) : 0));
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

        const int n_chunks = __builtin_amdgcn_readfirstlane(static_cast<int>(n_chunks_lds));
        const int grp = __builtin_amdgcn_readfirstlane(wave >> 2);
        const int gw = __builtin_amdgcn_readfirstlane(wave & 3);
        const int b3 = bid / 3;
        const int r3 = bid - b3 * 3;
        const int rb3 = (grp & 1) ? (19 - b3) : b3;
        const int tb = (r3 + grp) % 3;
        const int u = grp * 20 + rb3;
        const bool active = (u < n_chunks);
        // Under Rot3 (`(r3 + g) % 3`), at least 1 of the 4 groups has `tb == 2` (32 cols = 1 unit
        // of 1152 floats); at most 3 have `tb < 2` (64 cols = 2 units) => total <= 7 * 1152 * 4 = 32,256 B!
        int unit_off = 0;
#pragma unroll
        for (int g = 0; g < 3; ++g)
        {
            if (g < grp)
                unit_off += (((r3 + g) % 3) < 2) ? 2 : 1;
        }
        float *my_grp_lds = fold_eff + unit_off * 1152;
        const int nc = (tb < 2) ? 64 : 32;
        const int col_base = tb * 64;
        const int mat_stride = (tb < 2) ? 576 : 288;
        const int row_stride = mat_stride << 1;
        const auto *q8_i4 = reinterpret_cast<const int4 *>(p5_mixed_q8);

        int sl0 = 0, sl1 = -1;
        if (active)
        {
            const int eid_pk = __builtin_amdgcn_readfirstlane(static_cast<int>(chunk_eid[u]));
            const int eid = eid_pk & 0x7FFF;
            const bool is_split_exp = (eid_pk & 0x8000) != 0;
            sl0 = __builtin_amdgcn_readfirstlane(static_cast<int>(chunk_sl0[u]));
            sl1 = __builtin_amdgcn_readfirstlane(static_cast<int>(chunk_sl1[u]));
            const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);
            const int sr0 = (sl0 * 6554) >> 16;
            const int sr1 = (sl1 >= 0) ? ((sl1 * 6554) >> 16) : 0;
            const bool is_up = (gw >= 2);
            const bool is_hi = (gw & 1) != 0;
            if (wlane < nc)
            {
                const auto up = fast_cb::hoistUniformPlanes(is_up ? ed.up : ed.gate, fr_u);
                float *mat_base = my_grp_lds + (is_up ? mat_stride : 0);
                if (sl1 < 0)
                {
                    constexpr int kPipeC1 = (CB == 13 || CB == 14) ? 2 : 3;
                    runRoutedGU64ColHalfKCompact8<CB, 1, kPipeC1>(
                        up, col_base + wlane, is_hi ? 8 : 0, is_hi ? 16 : 8, is_hi,
                        sr0, 0, q8_i4, p5_mixed_meta, iq3_lds_grid, iq2_eff,
                        mat_base, row_stride, nc, wlane, meta_x_eff, is_split_exp);
                }
                else
                {
                    constexpr int kPipeC2 = (CB == 12 || CB == 13 || CB == 14) ? 2 : 3;
                    runRoutedGU64ColHalfKCompact8<CB, 2, kPipeC2>(
                        up, col_base + wlane, is_hi ? 8 : 0, is_hi ? 16 : 8, is_hi,
                        sr0, sr1, q8_i4, p5_mixed_meta, iq3_lds_grid, iq2_eff,
                        mat_base, row_stride, nc, wlane, meta_x_eff, is_split_exp);
                }
            }
        }
        else if (n_chunks <= 79 && E_total <= 576 && u == 79 && gw < 3)
        {
            // Idle group `u == 79` (`grp == 3, rb3 == 19 => b3 == 0 => bid 0..2`, `waves 12..14` = 576 threads)
            // hides `selectMoEIntermediateShardRow` inside Phase 5 while keeping all 60 CTAs active.
            const int eid_v = r3 * 192 + (gw << 6) + wlane;
            if (eid_v < E_total && (((lds_saved_mask_all[eid_v >> 5] >> (eid_v & 31)) & 1u) != 0u))
            {
                const auto &binding = *fast_cb::uniformPtr(&rt->intermediate_shard);
                const int participant_id = __builtin_amdgcn_readfirstlane(
                    static_cast<int>(*fast_cb::uniformPtr(&rt->participant_id)));
                MoEIntermediateShardRowSelection sel{};
                [[clang::always_inline]] sel = selectMoEIntermediateShardRow(binding, bank, eid_v, participant_id);
                const bool expect_loc = (local_mask_ptr[eid_v] != 0u);
                if (sel.disposition == MoEIntermediateShardRowDisposition::Invalid ||
                    (sel.disposition == MoEIntermediateShardRowDisposition::Local) != expect_loc)
                    __builtin_trap();
            }
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        // 1-barrier 2-wave parallel row fold (`gw == 0` -> row 0, `gw == 1` -> row 1)!
        const int my_cnt = (sl1 < 0) ? 1 : 2;
        if (active && gw < my_cnt && wlane < nc)
        {
            const float *gp = my_grp_lds + gw * row_stride + wlane;
            const float *up_p = gp + mat_stride;
            float gv = gp[0];
            float uv = up_p[0];
#pragma unroll
            for (int pi = 1; pi <= 8; pi += 4)
            {
                float g0 = gp[(pi + 0) * nc], g1 = gp[(pi + 1) * nc], g2 = gp[(pi + 2) * nc], g3 = gp[(pi + 3) * nc];
                float u0 = up_p[(pi + 0) * nc], u1 = up_p[(pi + 1) * nc], u2 = up_p[(pi + 2) * nc], u3 = up_p[(pi + 3) * nc];
                asm volatile("" : "+v"(g0), "+v"(g1), "+v"(g2), "+v"(g3),
                                  "+v"(u0), "+v"(u1), "+v"(u2), "+v"(u3));
                gv = rocm_native_quantised_accumulate_rn(gv, g0);
                gv = rocm_native_quantised_accumulate_rn(gv, g1);
                gv = rocm_native_quantised_accumulate_rn(gv, g2);
                gv = rocm_native_quantised_accumulate_rn(gv, g3);
                uv = rocm_native_quantised_accumulate_rn(uv, u0);
                uv = rocm_native_quantised_accumulate_rn(uv, u1);
                uv = rocm_native_quantised_accumulate_rn(uv, u2);
                uv = rocm_native_quantised_accumulate_rn(uv, u3);
            }
            const float sw = rocm::decode_equivalent::swigluValue(gv, uv);
            const int sl = (gw == 0) ? sl0 : sl1;
            const int blk = tb * 2 + (wlane >> 5);
            const int col = col_base + wlane;
            quantizeBlock32MoE1024(
                sw, routed_q8, routed_meta,
                static_cast<std::size_t>(sl) * static_cast<std::size_t>(fr_u) + static_cast<std::size_t>(col),
                static_cast<std::size_t>(sl) * 5u + static_cast<std::size_t>(blk));
        }
        return (n_chunks <= 79) && (E_total <= 576);
#else
        (void)rt; (void)local_mask_ptr; (void)lds_saved_mask_all; (void)E_total;
        (void)bank; (void)lds_act_eid; (void)lds_act_cnt; (void)lds_act_slots; (void)n_active;
        (void)fr_runtime; (void)p5_mixed_q8; (void)p5_mixed_meta; (void)iq3_lds_grid; (void)iq2_lds_grid; (void)p5_fold;
        (void)chunk_lds; (void)n_chunks_lds; (void)routed_q8; (void)routed_meta;
        (void)bid; (void)wave; (void)wlane;
        return false;
#endif
    }

    /** @brief Non-nested Wave64 Direct Down inner loop (hoisted `Q5_K`/`Q5_1`/`Q8_0` C1-Pipe3-ScalarK$ + Multi-Pipe2, 0B scratch!). */
    template <int FixedCB, int RMax, bool AllowPipe2, int kSb>
    __device__ __forceinline__ void runDirectDownLoopCompact8(
        float (&acc)[RMax],
        int r_count,
        int bpr,
        int i4_row,
        int col,
        const fast_cb::UniformMatrixPlanes &up,
        const int4 *__restrict__ lds_q8_i4,
        const float2 *__restrict__ lds_meta_f2,
        const rocm_q8_residual::NativeDecoder &decoder,
        const std::int8_t *__restrict__ sr0_q8 = nullptr,
        const float2 *__restrict__ sr0_meta = nullptr) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        using U8 = std::uint32_t __attribute__((ext_vector_type(8)));
        using U2 = std::uint32_t __attribute__((ext_vector_type(2)));
        using SmemU8 = const U8 __attribute__((address_space(4))) *;
        using SmemU2 = const U2 __attribute__((address_space(4))) *;
        if constexpr (FixedCB == 7 && kSb == -1 && AllowPipe2)
        {
            // Dedicated Q5_1 PerBlock (`is_sb == 0`, 43/48L UD-Q4_K_XL!):
            // C1 Pipe=3 Scalar-K$ (`0` LDS staging, `0` wave_barrier!) + Multi Pipe=2 overlapped prefetch!
            const auto r_p = fast_cb::makeSlcBufferRsrc(up.payload);
            const auto r_s = fast_cb::makeSlcBufferRsrc(up.scales);
            const auto r_m = fast_cb::makeSlcBufferRsrc(up.mins);
            const std::uint32_t cu = static_cast<std::uint32_t>(col);
            const std::uint32_t p_base = cu * 20u;
            const std::uint32_t sm_base = cu * 2u;
            auto ld5pb = [&](int b, uint4 &pv, std::uint32_t &qv, std::uint16_t &sv, std::uint16_t &mv) __attribute__((always_inline)) {
                const std::uint32_t bu = static_cast<std::uint32_t>(b);
                pv = fast_cb::loadBufSlc4(r_p, p_base + bu * 51200u);
                qv = fast_cb::loadBufSlc32(r_p, p_base + bu * 51200u + 16u);
                sv = fast_cb::loadBufL1D16(r_s, sm_base + bu * 5120u);
                mv = fast_cb::loadBufL1D16(r_m, sm_base + bu * 5120u);
            };
            if (__builtin_expect(r_count == 1 && bpr == 5 && sr0_q8 != nullptr, 1))
            {
                const auto *s_q8 = toPrefixSmemPtr(sr0_q8);
                const auto *s_mt = toPrefixSmemPtr(sr0_meta);
                float a = 0.0f;
                auto cs1 = [&](int b, const uint4 &pv, std::uint32_t qv, std::uint16_t sv, std::uint16_t mv) __attribute__((always_inline)) {
                    const U8 xq = *reinterpret_cast<SmemU8>(s_q8 + static_cast<std::uint32_t>(b) * 32u);
                    const U2 xm = *reinterpret_cast<SmemU2>(s_mt + static_cast<std::uint32_t>(b) * 8u);
                    const float s_lo = __half2float(__ushort_as_half(sv));
                    const float s_mn = __half2float(__ushort_as_half(mv));
                    int dv = prefixSignedDot4SV(xq[0], (pv.x & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 0) & 0xFu), 0);
                    dv = prefixSignedDot4SV(xq[1], (pv.y & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 4) & 0xFu), dv);
                    dv = prefixSignedDot4SV(xq[2], (pv.z & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 8) & 0xFu), dv);
                    dv = prefixSignedDot4SV(xq[3], (pv.w & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 12) & 0xFu), dv);
                    dv = prefixSignedDot4SV(xq[4], ((pv.x >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 16) & 0xFu), dv);
                    dv = prefixSignedDot4SV(xq[5], ((pv.y >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 20) & 0xFu), dv);
                    dv = prefixSignedDot4SV(xq[6], ((pv.z >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 24) & 0xFu), dv);
                    dv = prefixSignedDot4SV(xq[7], ((pv.w >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 28) & 0xFu), dv);
                    const float mtx = __uint_as_float(xm[0]);
                    const float mty = __uint_as_float(xm[1]);
                    a = device_fp32_contract::add(
                        a, device_native_quantised_contract::accumulate(
                               device_native_quantised_contract::singleScaleBlock(dv, s_lo, mtx),
                               device_native_quantised_contract::singleScaleCorrection(static_cast<int>(mty), s_mn, mtx)));
                };
                uint4 p0{}, p1{}, p2{};
                std::uint32_t q0 = 0u, q1 = 0u, q2 = 0u;
                std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u, m0 = 0u, m1 = 0u, m2 = 0u;
                ld5pb(0, p0, q0, s0, m0);
                ld5pb(1, p1, q1, s1, m1);
                ld5pb(2, p2, q2, s2, m2);
                cs1(0, p0, q0, s0, m0); ld5pb(3, p0, q0, s0, m0);
                cs1(1, p1, q1, s1, m1); ld5pb(4, p1, q1, s1, m1);
                cs1(2, p2, q2, s2, m2);
                cs1(3, p0, q0, s0, m0);
                cs1(4, p1, q1, s1, m1);
                acc[0] = a;
                return;
            }
            uint4 pA{};
            std::uint32_t qA = 0u;
            std::uint16_t sA = 0u, mA = 0u;
            ld5pb(0, pA, qA, sA, mA);
#pragma unroll 1
            for (int b = 0; b < bpr; ++b)
            {
                const float s_lo = __half2float(__ushort_as_half(sA));
                const float s_mn = __half2float(__ushort_as_half(mA));
                const int u0 = static_cast<int>((pA.x & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qA >> 0) & 0xFu));
                const int u1 = static_cast<int>((pA.y & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qA >> 4) & 0xFu));
                const int u2 = static_cast<int>((pA.z & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qA >> 8) & 0xFu));
                const int u3 = static_cast<int>((pA.w & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qA >> 12) & 0xFu));
                const int u4 = static_cast<int>(((pA.x >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qA >> 16) & 0xFu));
                const int u5 = static_cast<int>(((pA.y >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qA >> 20) & 0xFu));
                const int u6 = static_cast<int>(((pA.z >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qA >> 24) & 0xFu));
                const int u7 = static_cast<int>(((pA.w >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qA >> 28) & 0xFu));
                if (b + 1 < bpr)
                    ld5pb(b + 1, pA, qA, sA, mA);
#pragma unroll
                for (int r = 0; r < RMax; ++r)
                {
                    if (r < r_count)
                    {
                        const int4 x0 = lds_q8_i4[r * i4_row + b * 2];
                        int dv = rocm_integer_contract::signedDot4(x0.x, u0, 0);
                        dv = rocm_integer_contract::signedDot4(x0.y, u1, dv);
                        dv = rocm_integer_contract::signedDot4(x0.z, u2, dv);
                        dv = rocm_integer_contract::signedDot4(x0.w, u3, dv);
                        const int4 x1 = lds_q8_i4[r * i4_row + b * 2 + 1];
                        dv = rocm_integer_contract::signedDot4(x1.x, u4, dv);
                        dv = rocm_integer_contract::signedDot4(x1.y, u5, dv);
                        dv = rocm_integer_contract::signedDot4(x1.z, u6, dv);
                        dv = rocm_integer_contract::signedDot4(x1.w, u7, dv);
                        const float2 mt = lds_meta_f2[r * bpr + b];
                        acc[r] = device_fp32_contract::add(
                            acc[r], device_native_quantised_contract::accumulate(
                                        device_native_quantised_contract::singleScaleBlock(dv, s_lo, mt.x),
                                        device_native_quantised_contract::singleScaleCorrection(static_cast<int>(mt.y), s_mn, mt.x)));
                    }
                }
            }
            return;
        }
        if constexpr (FixedCB == 19 && AllowPipe2)
        {
            if (__builtin_expect(r_count == 1 && bpr == 5 && sr0_q8 != nullptr, 1))
            {
                // Q8_0 C1 Pipe=3 Scalar-K$ (0 LDS staging, 0 wave_barrier, 3-in-flight SLC)!
                const auto r_p = fast_cb::makeSlcBufferRsrc(up.payload);
                const auto r_s = fast_cb::makeSlcBufferRsrc(up.scales);
                const std::uint32_t cu = static_cast<std::uint32_t>(col);
                const std::uint32_t p_base = cu * 32u;
                const std::uint32_t s_base = cu * 2u;
                const auto *s_q8 = toPrefixSmemPtr(sr0_q8);
                const auto *s_mt = toPrefixSmemPtr(sr0_meta);
                auto ld8 = [&](int b, uint4 &w0, uint4 &w1, std::uint16_t &sv) __attribute__((always_inline)) {
                    const std::uint32_t bu = static_cast<std::uint32_t>(b);
                    w0 = fast_cb::loadBufSlc4(r_p, p_base + bu * 81920u);
                    w1 = fast_cb::loadBufSlc4(r_p, p_base + bu * 81920u + 16u);
                    sv = fast_cb::loadBufL1D16(r_s, s_base + bu * 5120u);
                };
                float a = 0.0f;
                auto cs8 = [&](int b, const uint4 &w0, const uint4 &w1, std::uint16_t sv) __attribute__((always_inline)) {
                    const U8 xq = *reinterpret_cast<SmemU8>(s_q8 + static_cast<std::uint32_t>(b) * 32u);
                    const U2 xm = *reinterpret_cast<SmemU2>(s_mt + static_cast<std::uint32_t>(b) * 8u);
                    const float s_lo = __half2float(__ushort_as_half(sv));
                    int dv = prefixSignedDot4SV(xq[0], w0.x, 0);
                    dv = prefixSignedDot4SV(xq[1], w0.y, dv);
                    dv = prefixSignedDot4SV(xq[2], w0.z, dv);
                    dv = prefixSignedDot4SV(xq[3], w0.w, dv);
                    dv = prefixSignedDot4SV(xq[4], w1.x, dv);
                    dv = prefixSignedDot4SV(xq[5], w1.y, dv);
                    dv = prefixSignedDot4SV(xq[6], w1.z, dv);
                    dv = prefixSignedDot4SV(xq[7], w1.w, dv);
                    a = device_fp32_contract::add(
                        a, device_native_quantised_contract::singleScaleBlock(dv, s_lo, __uint_as_float(xm[0])));
                };
                uint4 p0a{}, p0b{}, p1a{}, p1b{}, p2a{}, p2b{};
                std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u;
                ld8(0, p0a, p0b, s0);
                ld8(1, p1a, p1b, s1);
                ld8(2, p2a, p2b, s2);
                cs8(0, p0a, p0b, s0); ld8(3, p0a, p0b, s0);
                cs8(1, p1a, p1b, s1); ld8(4, p1a, p1b, s1);
                cs8(2, p2a, p2b, s2);
                cs8(3, p0a, p0b, s0);
                cs8(4, p1a, p1b, s1);
                acc[0] = a;
                return;
            }
        }
        if constexpr (FixedCB == 7 && kSb == 2 && AllowPipe2)
        {
            const auto r_p = fast_cb::makeSlcBufferRsrc(up.payload);
            const auto r_s = fast_cb::makeSlcBufferRsrc(up.scales);
            const auto r_m = fast_cb::makeSlcBufferRsrc(up.mins);
            const std::uint32_t idx0 = up.sb_phase >> 3u;
            const std::uint32_t idx1 = (static_cast<std::uint32_t>(bpr - 1) + up.sb_phase) >> 3u;
            const std::uint32_t w0 = fast_cb::loadBufL1D32(r_m, (idx0 * 2560u + static_cast<std::uint32_t>(col)) * 4u);
            const std::uint32_t w1 = (idx1 != idx0)
                ? fast_cb::loadBufL1D32(r_m, (idx1 * 2560u + static_cast<std::uint32_t>(col)) * 4u)
                : w0;
            const float d0 = __half2float(__ushort_as_half(static_cast<std::uint16_t>(w0 & 0xFFFFu)));
            const float m0 = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(w0 >> 16u)));
            const float d1 = __half2float(__ushort_as_half(static_cast<std::uint16_t>(w1 & 0xFFFFu)));
            const float m1 = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(w1 >> 16u)));
            const int b_t1 = static_cast<int>((idx0 + 1u) << 3u) - static_cast<int>(up.sb_phase);
            const std::uint32_t sc_shift = (up.code_shift + ((static_cast<std::uint32_t>(col) & 1u) << 2u)) & 7u;
            const std::uint32_t p_base = static_cast<std::uint32_t>(col) * 20u;
            const std::uint32_t s_base = up.code_shift + static_cast<std::uint32_t>(col) * 12u;

            auto ld5 = [&](int b, uint4 &pv, std::uint32_t &qv, std::uint32_t &sv) __attribute__((always_inline)) {
                const std::uint32_t bu = static_cast<std::uint32_t>(b);
                pv = fast_cb::loadBufSlc4(r_p, p_base + bu * 51200u);
                qv = fast_cb::loadBufSlc32(r_p, p_base + bu * 51200u + 16u);
                sv = fast_cb::loadBufL1D32(r_s, (s_base + bu * 30720u) >> 3u);
            };
            if (__builtin_expect(r_count == 1 && bpr == 5, 1))
            {
                float a = 0.0f;
                auto cs1 = [&](int b, const uint4 &pv, std::uint32_t qv, std::uint32_t sv) __attribute__((always_inline)) {
                    const std::uint32_t code = (sv >> sc_shift) & 0xFFFu;
                    const float dv_s = (b < b_t1) ? d0 : d1;
                    const float mv_s = (b < b_t1) ? m0 : m1;
                    const float s_lo = __fadd_rn(__half2float(__float2half_rn(dv_s * static_cast<float>(code & 63u))), 0.0f);
                    const float s_mn = __fadd_rn(__half2float(__float2half_rn(mv_s * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                    const int4 x0 = lds_q8_i4[b * 2];
                    int dv = rocm_integer_contract::signedDot4(x0.x, static_cast<int>((pv.x & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 0) & 0xFu)), 0);
                    dv = rocm_integer_contract::signedDot4(x0.y, static_cast<int>((pv.y & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 4) & 0xFu)), dv);
                    dv = rocm_integer_contract::signedDot4(x0.z, static_cast<int>((pv.z & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 8) & 0xFu)), dv);
                    dv = rocm_integer_contract::signedDot4(x0.w, static_cast<int>((pv.w & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 12) & 0xFu)), dv);
                    const int4 x1 = lds_q8_i4[b * 2 + 1];
                    dv = rocm_integer_contract::signedDot4(x1.x, static_cast<int>(((pv.x >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 16) & 0xFu)), dv);
                    dv = rocm_integer_contract::signedDot4(x1.y, static_cast<int>(((pv.y >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 20) & 0xFu)), dv);
                    dv = rocm_integer_contract::signedDot4(x1.z, static_cast<int>(((pv.z >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 24) & 0xFu)), dv);
                    dv = rocm_integer_contract::signedDot4(x1.w, static_cast<int>(((pv.w >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 28) & 0xFu)), dv);
                    const float2 mt = lds_meta_f2[b];
                    a = device_fp32_contract::add(
                        a, device_native_quantised_contract::accumulate(
                               device_native_quantised_contract::singleScaleBlock(dv, s_lo, mt.x),
                               device_native_quantised_contract::singleScaleCorrection(static_cast<int>(mt.y), s_mn, mt.x)));
                };
                uint4 p0{}, p1{}, p2{};
                std::uint32_t q0 = 0u, q1 = 0u, q2 = 0u, s0 = 0u, s1 = 0u, s2 = 0u;
                ld5(0, p0, q0, s0);
                ld5(1, p1, q1, s1);
                ld5(2, p2, q2, s2);
                cs1(0, p0, q0, s0); ld5(3, p0, q0, s0);
                cs1(1, p1, q1, s1); ld5(4, p1, q1, s1);
                cs1(2, p2, q2, s2);
                cs1(3, p0, q0, s0);
                cs1(4, p1, q1, s1);
                acc[0] = a;
                return;
            }
            auto csM = [&](int b, const uint4 &p0, std::uint32_t qh, std::uint32_t sc) __attribute__((always_inline)) {
                const std::uint32_t code = (sc >> sc_shift) & 0xFFFu;
                const float dv_s = (b < b_t1) ? d0 : d1;
                const float mv_s = (b < b_t1) ? m0 : m1;
                const float s_lo = __fadd_rn(__half2float(__float2half_rn(dv_s * static_cast<float>(code & 63u))), 0.0f);
                const float s_mn = __fadd_rn(__half2float(__float2half_rn(mv_s * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                const int u0 = static_cast<int>((p0.x & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qh >> 0) & 0xFu));
                const int u1 = static_cast<int>((p0.y & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qh >> 4) & 0xFu));
                const int u2 = static_cast<int>((p0.z & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qh >> 8) & 0xFu));
                const int u3 = static_cast<int>((p0.w & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qh >> 12) & 0xFu));
                const int u4 = static_cast<int>(((p0.x >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qh >> 16) & 0xFu));
                const int u5 = static_cast<int>(((p0.y >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qh >> 20) & 0xFu));
                const int u6 = static_cast<int>(((p0.z >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qh >> 24) & 0xFu));
                const int u7 = static_cast<int>(((p0.w >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qh >> 28) & 0xFu));
#pragma unroll
                for (int r = 0; r < RMax; ++r)
                {
                    if (r < r_count)
                    {
                        const int4 x0 = lds_q8_i4[r * i4_row + b * 2];
                        int dv = rocm_integer_contract::signedDot4(x0.x, u0, 0);
                        dv = rocm_integer_contract::signedDot4(x0.y, u1, dv);
                        dv = rocm_integer_contract::signedDot4(x0.z, u2, dv);
                        dv = rocm_integer_contract::signedDot4(x0.w, u3, dv);
                        const int4 x1 = lds_q8_i4[r * i4_row + b * 2 + 1];
                        dv = rocm_integer_contract::signedDot4(x1.x, u4, dv);
                        dv = rocm_integer_contract::signedDot4(x1.y, u5, dv);
                        dv = rocm_integer_contract::signedDot4(x1.z, u6, dv);
                        dv = rocm_integer_contract::signedDot4(x1.w, u7, dv);
                        const float2 mt = lds_meta_f2[r * bpr + b];
                        acc[r] = device_fp32_contract::add(
                            acc[r], device_native_quantised_contract::accumulate(
                                        device_native_quantised_contract::singleScaleBlock(dv, s_lo, mt.x),
                                        device_native_quantised_contract::singleScaleCorrection(static_cast<int>(mt.y), s_mn, mt.x)));
                    }
                }
            };
            uint4 pA{}, pB{};
            std::uint32_t qA = 0u, qB = 0u, sA = 0u, sB = 0u;
            ld5(0, pA, qA, sA);
#pragma unroll 1
            for (int b = 0; b + 1 < bpr; ++b)
            {
                ld5(b + 1, pB, qB, sB);
                csM(b, pA, qA, sA);
                pA = pB;
                qA = qB;
                sA = sB;
            }
            csM(bpr - 1, pA, qA, sA);
            return;
        }
#endif
        fast_cb::HoistedSuperblock hsb{};
        if constexpr (kSb == 2)
        {
            hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                up, 0u, static_cast<std::uint32_t>(bpr), static_cast<std::uint32_t>(col));
        }
        constexpr bool kDownC1Pipe3 =
            AllowPipe2 && (kSb >= 0) && (FixedCB == 6 || FixedCB == 4 || FixedCB == 26);
        if constexpr (kDownC1Pipe3)
        {
            if (__builtin_expect(r_count == 1 && bpr == 5, 1))
            {
                float a0 = 0.0f;
                auto r0 = fast_cb::prefetchFastBlock<FixedCB, true, kSb>(up, 0u, static_cast<std::uint32_t>(col));
                auto r1 = fast_cb::prefetchFastBlock<FixedCB, true, kSb>(up, 1u, static_cast<std::uint32_t>(col));
                auto r2 = fast_cb::prefetchFastBlock<FixedCB, true, kSb>(up, 2u, static_cast<std::uint32_t>(col));
                auto acc1 = [&](std::uint32_t bk, const fast_cb::FastBlockRaw<FixedCB> &rv) __attribute__((always_inline)) {
                    const std::uint32_t lin = bk * 2560u + static_cast<std::uint32_t>(col);
                    a0 = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, kSb>(
                        a0, rv, up, lin, decoder, nullptr, nullptr,
                        [&]() __attribute__((always_inline)) { return lds_q8_i4[bk * 2u]; },
                        [&]() __attribute__((always_inline)) { return lds_q8_i4[bk * 2u + 1u]; },
                        [&]() __attribute__((always_inline)) { return lds_meta_f2[bk]; },
                        bk, hsb);
                };
                acc1(0u, r0); r0 = fast_cb::prefetchFastBlock<FixedCB, true, kSb>(up, 3u, static_cast<std::uint32_t>(col));
                acc1(1u, r1); r1 = fast_cb::prefetchFastBlock<FixedCB, true, kSb>(up, 4u, static_cast<std::uint32_t>(col));
                acc1(2u, r2);
                acc1(3u, r0);
                acc1(4u, r1);
                acc[0] = a0;
                return;
            }
        }
        constexpr bool kDownPipe2 =
            AllowPipe2 && (kSb >= 0) && (FixedCB != 7 && FixedCB != 8 && FixedCB != 12 && FixedCB != 13);
        if constexpr (kDownPipe2)
        {
            auto rA = fast_cb::prefetchFastBlock<FixedCB, true, kSb>(up, 0u, static_cast<std::uint32_t>(col));
#pragma unroll 1
            for (int b = 0; b + 1 < bpr; ++b)
            {
                const auto rB = fast_cb::prefetchFastBlock<FixedCB, true, kSb>(
                    up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                const std::uint32_t lin = static_cast<std::uint32_t>(b) * 2560u + static_cast<std::uint32_t>(col);
                fast_cb::accumulateFastBlockRawMultiRowNoD8<FixedCB, kSb, RMax>(
                    acc, r_count, rA, up, lin, decoder, nullptr, nullptr,
                    [&](int r) __attribute__((always_inline)) { return lds_q8_i4[r * i4_row + b * 2]; },
                    [&](int r) __attribute__((always_inline)) { return lds_q8_i4[r * i4_row + b * 2 + 1]; },
                    [&](int r) __attribute__((always_inline)) { return lds_meta_f2[r * bpr + b]; },
                    static_cast<std::uint32_t>(b), hsb);
                rA = rB;
            }
            const int blast = bpr - 1;
            const std::uint32_t lin = static_cast<std::uint32_t>(blast) * 2560u + static_cast<std::uint32_t>(col);
            fast_cb::accumulateFastBlockRawMultiRowNoD8<FixedCB, kSb, RMax>(
                acc, r_count, rA, up, lin, decoder, nullptr, nullptr,
                [&](int r) __attribute__((always_inline)) { return lds_q8_i4[r * i4_row + blast * 2]; },
                [&](int r) __attribute__((always_inline)) { return lds_q8_i4[r * i4_row + blast * 2 + 1]; },
                [&](int r) __attribute__((always_inline)) { return lds_meta_f2[r * bpr + blast]; },
                static_cast<std::uint32_t>(blast), hsb);
        }
        else
        {
#pragma unroll 1
            for (int b = 0; b < bpr; ++b)
            {
                const auto raw = fast_cb::prefetchFastBlock<FixedCB, true, kSb>(
                    up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                const std::uint32_t lin = static_cast<std::uint32_t>(b) * 2560u + static_cast<std::uint32_t>(col);
                fast_cb::accumulateFastBlockRawMultiRowNoD8<FixedCB, kSb, RMax>(
                    acc, r_count, raw, up, lin, decoder, nullptr, nullptr,
                    [&](int r) __attribute__((always_inline)) { return lds_q8_i4[r * i4_row + b * 2]; },
                    [&](int r) __attribute__((always_inline)) { return lds_q8_i4[r * i4_row + b * 2 + 1]; },
                    [&](int r) __attribute__((always_inline)) { return lds_meta_f2[r * bpr + b]; },
                    static_cast<std::uint32_t>(b), hsb);
            }
        }
    }

    /**
     * @brief Always-LDS zero-barrier Wave64 Direct Down (`K <= 256`, `RMax = 8` or `4`, hoisted `SbMode = 2`).
     */
    template <int FixedCB, int RMax, bool AllowPipe2, typename StoreFn>
    __device__ __forceinline__ void directDownCompact8(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int col,
        int K,
        int r_count,
        const int (&src_rows)[RMax],
        const std::int8_t *x_q8,
        const float2 *x_meta,
        int lane_w,
        std::uint8_t *wave_lds, // 2,688 B/wave >= 8 * 8 * 40 B + 64 B = 2,624 B
        const rocm_q8_residual::NativeDecoder &decoder,
        StoreFn &&store_fn,
        const std::uint32_t *lds_q2_lut = nullptr) noexcept
    {
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int i4_row = bpr << 1;
        const auto up = fast_cb::hoistUniformPlanes(desc, 2560u);
        if constexpr (AllowPipe2 && (FixedCB == 19 || FixedCB == 26))
        {
            if (tryDirectDownScalarK2560<FixedCB, true, RMax>(
                    up, col, 2560, bpr, r_count, src_rows, x_q8, x_meta, store_fn, lds_q2_lut))
                return;
        }
#if defined(__GFX9__)
        if constexpr (AllowPipe2 && (FixedCB == 19 || FixedCB == 26))
        {
            if (col >= 2560 || bpr <= 0)
                return;
            float acc[RMax]{};
#pragma unroll 1
            for (int b = 0; b < bpr; ++b)
            {
                const auto cur = fast_cb::prefetchFastBlock<FixedCB, true>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                std::int32_t w[8]; float s_lo = 0.0f, s_hi = 0.0f;
                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                fast_cb::decodeFastBlock<FixedCB>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                auto rdA0 = [&](int r) __attribute__((always_inline)) { return fast_cb::loadActInt4(x_q8 + static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(K) + static_cast<std::size_t>(b) * 32u); };
                auto rdA1 = [&](int r) __attribute__((always_inline)) { return fast_cb::loadActInt4(x_q8 + static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(K) + static_cast<std::size_t>(b) * 32u + 16u); };
                auto rdMt = [&](int r) __attribute__((always_inline)) { const uint2 mu = fast_cb::loadG2<false>(x_meta + static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(bpr) + static_cast<std::size_t>(b)); return make_float2(__uint_as_float(mu.x), __uint_as_float(mu.y)); };
                fast_cb::accumulateFastBlockRows<FixedCB, RMax>(acc, r_count, w, s_lo, s_hi, rdA0, rdA1, rdMt);
            }
#pragma unroll
            for (int r = 0; r < RMax; ++r)
                if (r < r_count) store_fn(r, col, acc[r]);
            return;
        }
        else
#endif
        {
        auto *lds_q8_u4 = reinterpret_cast<uint4 *>(wave_lds);
        const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(wave_lds);
        auto *lds_meta_u2 = reinterpret_cast<uint2 *>(wave_lds + static_cast<std::size_t>(r_count * bpr) * 32u);
        const auto *lds_meta_f2 = reinterpret_cast<const float2 *>(lds_meta_u2);

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        const bool skip_c1_lds =
            (r_count == 1) && (bpr == 5) && AllowPipe2 &&
            (((FixedCB == 7) && (up.is_sb == 0u)) || (FixedCB == 19));
#else
        constexpr bool skip_c1_lds = false;
#endif
        const std::int8_t *sr0_q8 = nullptr;
        const float2 *sr0_meta = nullptr;
        if (__builtin_expect(r_count == 1, 1))
        {
            const int sr0 = src_rows[0];
            sr0_q8 = x_q8 + static_cast<std::size_t>(sr0) * static_cast<std::size_t>(K);
            sr0_meta = x_meta + static_cast<std::size_t>(sr0) * static_cast<std::size_t>(bpr);
            if (!skip_c1_lds)
            {
                if (lane_w < i4_row)
                    lds_q8_u4[lane_w] = fast_cb::loadG4<false>(sr0_q8 + static_cast<std::size_t>(lane_w) * 16u);
                if (lane_w < bpr)
                    lds_meta_u2[lane_w] = fast_cb::loadG2<false>(sr0_meta + lane_w);
                __builtin_amdgcn_wave_barrier();
            }
        }
        else
        {
            auto *lds_srows = reinterpret_cast<int *>(wave_lds + 2624u);
            prefill_universal::staticFor<RMax>([&](auto R) {
                constexpr int rr = R.value;
                if (rr < r_count && lane_w == rr)
                    lds_srows[rr] = src_rows[rr];
            });
            __builtin_amdgcn_wave_barrier();

            const int total_u4 = r_count * i4_row;
            for (int idx = lane_w; idx < total_u4; idx += 64)
            {
                const int rr = (bpr == 5) ? ((idx * 6554) >> 16) : (idx / i4_row);
                const int j = idx - rr * i4_row;
                lds_q8_u4[idx] = fast_cb::loadG4<false>(
                    x_q8 + static_cast<std::size_t>(lds_srows[rr]) * static_cast<std::size_t>(K) +
                    static_cast<std::size_t>(j) * 16u);
            }
            const int total_m = r_count * bpr;
            for (int idx = lane_w; idx < total_m; idx += 64)
            {
                const int rr = (bpr == 5) ? ((idx * 13108) >> 16) : (idx / bpr);
                const int b = idx - rr * bpr;
                lds_meta_u2[idx] = fast_cb::loadG2<false>(
                    x_meta + static_cast<std::size_t>(lds_srows[rr]) * static_cast<std::size_t>(bpr) + b);
            }
            __builtin_amdgcn_wave_barrier();
        }

        float acc[RMax]{};
        if (bpr > 0)
        {
            if constexpr (fast_cb::kHasSuperblockLayout<FixedCB>)
            {
                if (__builtin_expect(up.is_sb != 0u, 1))
                    runDirectDownLoopCompact8<FixedCB, RMax, AllowPipe2, 2>(acc, r_count, bpr, i4_row, col, up, lds_q8_i4, lds_meta_f2, decoder, sr0_q8, sr0_meta);
                else
                    runDirectDownLoopCompact8<FixedCB, RMax, AllowPipe2, -1>(acc, r_count, bpr, i4_row, col, up, lds_q8_i4, lds_meta_f2, decoder, sr0_q8, sr0_meta);
            }
            else
            {
                runDirectDownLoopCompact8<FixedCB, RMax, AllowPipe2, 0>(acc, r_count, bpr, i4_row, col, up, lds_q8_i4, lds_meta_f2, decoder, sr0_q8, sr0_meta);
            }
        }
#pragma unroll
        for (int r = 0; r < RMax; ++r)
            if (r < r_count) store_fn(r, col, acc[r]);
        }
    }

    /**
     * @brief L1I-compact, 100%-0-ULP, lockstep SIMD MI50 HyperConnection Prefix for canonical
     *        `IQ4_NL` (`HcCB == 4`) QFN grouped verification (`M <= 8, H=2560, R=320, down_kb=16, gdim=60`).
     *
     * Mirrors `executeVerifierHCPrefix1024Compact8` with `16 B/blk` (`1.74 MB`) `IQ4_NL` `hc_down` /
     * `hc_up` unpacked via split-4+4 `decodeNibbleLutWord<4>`, kept local to `HCFFNCompact8.hip.inc`
     * so `ROCmGroupedVerifier1024Prefix.cuh` stays untouched (`hc_attn_*` is always `Q8_0`).
     */
    template <bool WriteGlobalMixedQ8 = false, bool MoEMixedReciprocal = false,
              bool DeferFP32Injection = false, bool WriteMixedHalf2 = false>
    __device__ __forceinline__ void executeVerifierHCPrefix1024Compact8IQ4NL(
        const VerifierHCPrefixArgs &hc,
        const VerifierHCScratch &sc,
        int live,
        float *lds_buf,
        unsigned &barrier_phase) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int kGrid = 60;
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;

        // Phase 1: Single-Pass 640-Quad BranchRMSNorm + normQ8
        const int total_branches = live << 2;
        const bool do_norm = (bid < total_branches);
        if (do_norm)
        {
            const std::size_t norm_base = static_cast<std::size_t>(bid) * 2560u;
            const int row = bid >> 2;
            const int branch = bid & 3;
            const float *branch_gain = fast_cb::uniformPtr(
                hc.norm_gain + static_cast<std::size_t>(branch) * 2560u);
            float *lds_vals = lds_buf + 256;
            auto *lds_vals4 = reinterpret_cast<float4 *>(lds_vals);
            float4 my_g4{};
            float4 p4{};
            if (tid < 640)
            {
                const uint4 gu = fast_cb::loadG4<false>(branch_gain + (tid << 2));
                my_g4 = make_float4(__uint_as_float(gu.x), __uint_as_float(gu.y),
                                    __uint_as_float(gu.z), __uint_as_float(gu.w));
                if (hc.has_previous_write)
                {
                    const float *res = fast_cb::uniformPtr(hc.prev_write_residual + norm_base);
                    const float *blk = fast_cb::uniformPtr(
                        hc.prev_write_block + static_cast<std::size_t>(row) * 2560u);
                    const uint4 rvu = fast_cb::loadG4<false>(res + (tid << 2));
                    const uint4 bvu = fast_cb::loadG4<false>(blk + (tid << 2));
                    const float gate = qwen4exp::branch_norm_native::residualGate(
                        __uint_as_float(__builtin_amdgcn_readfirstlane(
                            fast_cb::loadG32<false>(hc.prev_write_gates + bid))));
                    p4.x = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.x), gate, __uint_as_float(bvu.x));
                    p4.y = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.y), gate, __uint_as_float(bvu.y));
                    p4.z = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.z), gate, __uint_as_float(bvu.z));
                    p4.w = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.w), gate, __uint_as_float(bvu.w));
                    reinterpret_cast<float4 *>(hc.trunk_out + norm_base)[tid] = p4;
                }
                else
                {
                    const uint4 svu = fast_cb::loadG4<false>(fast_cb::uniformPtr(hc.trunk_out + norm_base) + (tid << 2));
                    p4 = make_float4(__uint_as_float(svu.x), __uint_as_float(svu.y),
                                     __uint_as_float(svu.z), __uint_as_float(svu.w));
                }
                lds_vals4[tid] = p4;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            float partial = 0.0f;
            if (tid < 256)
            {
                float v0 = lds_vals[tid + 0 * 256], v1 = lds_vals[tid + 1 * 256];
                float v2 = lds_vals[tid + 2 * 256], v3 = lds_vals[tid + 3 * 256];
                float v4 = lds_vals[tid + 4 * 256], v5 = lds_vals[tid + 5 * 256];
                float v6 = lds_vals[tid + 6 * 256], v7 = lds_vals[tid + 7 * 256];
                float v8 = lds_vals[tid + 8 * 256], v9 = lds_vals[tid + 9 * 256];
                asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3), "+v"(v4),
                                  "+v"(v5), "+v"(v6), "+v"(v7), "+v"(v8), "+v"(v9));
                partial = fmaf(v0, v0, partial); partial = fmaf(v1, v1, partial);
                partial = fmaf(v2, v2, partial); partial = fmaf(v3, v3, partial);
                partial = fmaf(v4, v4, partial); partial = fmaf(v5, v5, partial);
                partial = fmaf(v6, v6, partial); partial = fmaf(v7, v7, partial);
                partial = fmaf(v8, v8, partial); partial = fmaf(v9, v9, partial);
            }
            (void)qwen4exp::branch_norm_native::squareSum<
                qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                partial, lds_buf, static_cast<unsigned>(tid), tid < 256);
            if (tid < 640)
            {
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(lds_buf[0], 2560, hc.hc_eps);
                float4 n4{};
                n4.x = qwen4exp::branch_norm_native::normalizedElement(p4.x, inv_rms, my_g4.x);
                n4.y = qwen4exp::branch_norm_native::normalizedElement(p4.y, inv_rms, my_g4.y);
                n4.z = qwen4exp::branch_norm_native::normalizedElement(p4.z, inv_rms, my_g4.z);
                n4.w = qwen4exp::branch_norm_native::normalizedElement(p4.w, inv_rms, my_g4.w);
                reinterpret_cast<float4 *>(hc.normalized_out + norm_base)[tid] = n4;
                quantizeQuad8LaneExact(
                    n4, sc.normQ8() + norm_base + static_cast<std::size_t>(tid << 2),
                    sc.normMeta(), (norm_base >> 5) + static_cast<std::size_t>(tid >> 3), tid & 7);
            }
        }
        gridBarrier1024<false>(sc.bar, kGrid, barrier_phase, do_norm);

        // Phase 2: 8-Wave Lockstep 64-Col/Wave L1D+L2-Cached Pipe=4 IQ4_NL HC_Down (1.74 MB)
        {
            const int pc0 = __builtin_amdgcn_readfirstlane((bid * 5120) / kGrid);
            const int pc1 = __builtin_amdgcn_readfirstlane(((bid + 1) * 5120) / kGrid);
            const int pc_cnt = pc1 - pc0; // 85 or 86
            const int p_min = __builtin_amdgcn_readfirstlane(((pc0 >> 5) * 6554) >> 16);
            const int p_max = __builtin_amdgcn_readfirstlane((((pc1 - 1) >> 5) * 6554) >> 16);
            const int blk_base = p_min * 20;
            const int blk_cnt = (p_max - p_min + 1) * 20; // 20 or 40

            auto *lds_raw = reinterpret_cast<std::uint8_t *>(lds_buf);
            auto *lds_q8_u4 = reinterpret_cast<uint4 *>(lds_raw);
            const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_raw);
            float *lds_sc = reinterpret_cast<float *>(lds_raw + 10240u);

            const auto *g_nq8_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.normQ8()));
            const float2 *g_nm = fast_cb::uniformPtr(sc.normMeta());
            const int blk_u4 = blk_cnt << 1;
            const int total_u4 = live * blk_u4;
            if (tid < total_u4)
            {
                const int r = (blk_cnt == 20) ? ((tid * 1639) >> 16) : ((tid * 820) >> 16);
                const int rem = tid - r * blk_u4;
                lds_q8_u4[tid] = fast_cb::loadG4<false>(g_nq8_u4 + r * 640 + (blk_base << 1) + rem);
            }
            const int total_sc = live * blk_cnt;
            if (tid < total_sc)
            {
                const int r = (blk_cnt == 20) ? ((tid * 3277) >> 16) : ((tid * 1639) >> 16);
                const int rem = tid - r * blk_cnt;
                lds_sc[tid] = g_nm[r * 320 + blk_base + rem].x;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            if (wave < 8)
            {
                const int wc = __builtin_amdgcn_readfirstlane(wave >> 2); // 0..1 (64 cols/wave)
                const int wr = __builtin_amdgcn_readfirstlane((live > 2) ? (wave & 3) : ((wave + wc) & 3));
                const int r0 = wr << 1;
                const int pc_loc = (wc << 6) + lane;
                if (r0 < live && pc_loc < pc_cnt)
                {
                    const int r1 = (r0 + 1 < live) ? (r0 + 1) : r0;
                    const int pc = pc0 + pc_loc;
                    const int part = ((pc >> 5) * 6554) >> 16;
                    const int col = pc - part * 320;
                    const int b_off = (part - p_min) * 20;
                    const int g_blk0 = part * 20;
                    const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_down.quantised.payload));
                    const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_down.quantised.scales));
                    auto ld = [&](int j, uint4 &wv, std::uint16_t &sv) __attribute__((always_inline)) {
                        const std::uint32_t lin =
                            static_cast<std::uint32_t>(g_blk0 + j) * 320u + static_cast<std::uint32_t>(col);
                        wv = fast_cb::loadBufL1D4(r_wp, lin << 4u);
                        const std::uint32_t s32 = fast_cb::loadBufL1D32(r_ws, (lin & ~1u) << 1u);
                        sv = (lin & 1u) ? static_cast<std::uint16_t>(s32 >> 16u)
                                        : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                    };
                    float acc0 = 0.0f, acc1 = 0.0f;
                    auto cs = [&](int j, const uint4 &wv, std::uint16_t sv) __attribute__((always_inline)) {
                        constexpr std::uint32_t kL0 = 0xbfad9881u, kL1 = 0xf6eaddcfu;
                        constexpr std::uint32_t kL2 = 0x26190d01u, kL3 = 0x71594535u;
                        auto lutLo = [&](std::uint32_t w) __attribute__((always_inline)) -> int {
                            const std::uint32_t idx = w & 0x07070707u;
                            return static_cast<int>(__builtin_amdgcn_perm(
                                __builtin_amdgcn_perm(kL3, kL2, idx),
                                __builtin_amdgcn_perm(kL1, kL0, idx),
                                0x03020100u | ((w >> 1u) & 0x04040404u)));
                        };
                        auto lutHi = [&](std::uint32_t w) __attribute__((always_inline)) -> int {
                            const std::uint32_t idx = (w >> 4u) & 0x07070707u;
                            return static_cast<int>(__builtin_amdgcn_perm(
                                __builtin_amdgcn_perm(kL3, kL2, idx),
                                __builtin_amdgcn_perm(kL1, kL0, idx),
                                0x03020100u | ((w >> 5u) & 0x04040404u)));
                        };
                        int d0 = 0, d1 = 0;
                        {
                            const int w0 = lutLo(wv.x), w1 = lutLo(wv.y), w2 = lutLo(wv.z), w3 = lutLo(wv.w);
                            const int4 a0 = lds_q8_i4[(r0 * blk_cnt + b_off + j) << 1];
                            d0 = rocm_integer_contract::signedDot4(a0.x, w0, 0);
                            d0 = rocm_integer_contract::signedDot4(a0.y, w1, d0);
                            d0 = rocm_integer_contract::signedDot4(a0.z, w2, d0);
                            d0 = rocm_integer_contract::signedDot4(a0.w, w3, d0);
                            if (r0 + 1 < live)
                            {
                                const int4 a1 = lds_q8_i4[(r1 * blk_cnt + b_off + j) << 1];
                                d1 = rocm_integer_contract::signedDot4(a1.x, w0, 0);
                                d1 = rocm_integer_contract::signedDot4(a1.y, w1, d1);
                                d1 = rocm_integer_contract::signedDot4(a1.z, w2, d1);
                                d1 = rocm_integer_contract::signedDot4(a1.w, w3, d1);
                            }
                        }
                        {
                            const int w4 = lutHi(wv.x), w5 = lutHi(wv.y), w6 = lutHi(wv.z), w7 = lutHi(wv.w);
                            const float wsf = __half2float(__ushort_as_half(sv));
                            const int4 a0 = lds_q8_i4[((r0 * blk_cnt + b_off + j) << 1) | 1];
                            d0 = rocm_integer_contract::signedDot4(a0.x, w4, d0);
                            d0 = rocm_integer_contract::signedDot4(a0.y, w5, d0);
                            d0 = rocm_integer_contract::signedDot4(a0.z, w6, d0);
                            d0 = rocm_integer_contract::signedDot4(a0.w, w7, d0);
                            acc0 = device_fp32_contract::add(
                                acc0, device_native_quantised_contract::singleScaleBlock(
                                          d0, wsf, lds_sc[r0 * blk_cnt + b_off + j]));
                            if (r0 + 1 < live)
                            {
                                const int4 a1 = lds_q8_i4[((r1 * blk_cnt + b_off + j) << 1) | 1];
                                d1 = rocm_integer_contract::signedDot4(a1.x, w4, d1);
                                d1 = rocm_integer_contract::signedDot4(a1.y, w5, d1);
                                d1 = rocm_integer_contract::signedDot4(a1.z, w6, d1);
                                d1 = rocm_integer_contract::signedDot4(a1.w, w7, d1);
                                acc1 = device_fp32_contract::add(
                                    acc1, device_native_quantised_contract::singleScaleBlock(
                                              d1, wsf, lds_sc[r1 * blk_cnt + b_off + j]));
                            }
                        }
                    };
                    uint4 w0{}, w1{}, w2{}, w3{};
                    std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u;
                    ld(0, w0, s0);
                    ld(1, w1, s1);
                    ld(2, w2, s2);
                    ld(3, w3, s3);
#pragma unroll 1
                    for (int j = 0; j < 16; j += 4)
                    {
                        cs(j + 0, w0, s0); ld(j + 4, w0, s0);
                        cs(j + 1, w1, s1); ld(j + 5, w1, s1);
                        cs(j + 2, w2, s2); ld(j + 6, w2, s2);
                        cs(j + 3, w3, s3); ld(j + 7, w3, s3);
                    }
                    cs(16, w0, s0);
                    cs(17, w1, s1);
                    cs(18, w2, s2);
                    cs(19, w3, s3);
                    sc.hcDownPartials()[static_cast<std::size_t>(r0) * 5120u + static_cast<std::size_t>(pc)] = acc0;
                    if (r0 + 1 < live)
                        sc.hcDownPartials()[static_cast<std::size_t>(r1) * 5120u + static_cast<std::size_t>(pc)] = acc1;
                }
            }
        }
        gridBarrier1024<false>(sc.bar, kGrid, barrier_phase, true);

        // Phase 3a: 60-CTA 16-In-Flight L2 Burst Fold + /4-SiLU + DPP TwoTermQ8
        {
            const int all_r_blks = live * 10;
            if constexpr (!DeferFP32Injection)
            {
                if (tid == 0)
                    reinterpret_cast<std::uint32_t *>(lds_buf + 256)[0] = 0u;
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            if (wave < 2)
            {
                const int b_idx = bid + wave * kGrid;
                if (b_idx < all_r_blks && lane < 32)
                {
                    const int r = (b_idx * 6554) >> 16;
                    const int col = (b_idx - r * 10) * 32 + lane;
                    const float *dp = fast_cb::uniformPtr(sc.hcDownPartials()) +
                                      static_cast<std::size_t>(r) * 5120u + static_cast<std::size_t>(col);
                    float v0 = __uint_as_float(fast_cb::loadG32<false>(dp + 0 * 320));
                    float v1 = __uint_as_float(fast_cb::loadG32<false>(dp + 1 * 320));
                    float v2 = __uint_as_float(fast_cb::loadG32<false>(dp + 2 * 320));
                    float v3 = __uint_as_float(fast_cb::loadG32<false>(dp + 3 * 320));
                    float v4 = __uint_as_float(fast_cb::loadG32<false>(dp + 4 * 320));
                    float v5 = __uint_as_float(fast_cb::loadG32<false>(dp + 5 * 320));
                    float v6 = __uint_as_float(fast_cb::loadG32<false>(dp + 6 * 320));
                    float v7 = __uint_as_float(fast_cb::loadG32<false>(dp + 7 * 320));
                    float v8 = __uint_as_float(fast_cb::loadG32<false>(dp + 8 * 320));
                    float v9 = __uint_as_float(fast_cb::loadG32<false>(dp + 9 * 320));
                    float v10 = __uint_as_float(fast_cb::loadG32<false>(dp + 10 * 320));
                    float v11 = __uint_as_float(fast_cb::loadG32<false>(dp + 11 * 320));
                    float v12 = __uint_as_float(fast_cb::loadG32<false>(dp + 12 * 320));
                    float v13 = __uint_as_float(fast_cb::loadG32<false>(dp + 13 * 320));
                    float v14 = __uint_as_float(fast_cb::loadG32<false>(dp + 14 * 320));
                    float v15 = __uint_as_float(fast_cb::loadG32<false>(dp + 15 * 320));
                    asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3), "+v"(v4), "+v"(v5), "+v"(v6), "+v"(v7));
                    float raw = 0.0f;
                    raw = device_fp32_contract::add(raw, v0);
                    raw = device_fp32_contract::add(raw, v1);
                    raw = device_fp32_contract::add(raw, v2);
                    raw = device_fp32_contract::add(raw, v3);
                    raw = device_fp32_contract::add(raw, v4);
                    raw = device_fp32_contract::add(raw, v5);
                    raw = device_fp32_contract::add(raw, v6);
                    raw = device_fp32_contract::add(raw, v7);
                    asm volatile("" : "+v"(v8), "+v"(v9), "+v"(v10), "+v"(v11), "+v"(v12), "+v"(v13), "+v"(v14), "+v"(v15));
                    raw = device_fp32_contract::add(raw, v8);
                    raw = device_fp32_contract::add(raw, v9);
                    raw = device_fp32_contract::add(raw, v10);
                    raw = device_fp32_contract::add(raw, v11);
                    raw = device_fp32_contract::add(raw, v12);
                    raw = device_fp32_contract::add(raw, v13);
                    raw = device_fp32_contract::add(raw, v14);
                    raw = device_fp32_contract::add(raw, v15);
                    const std::size_t off = static_cast<std::size_t>(r) * 320u + static_cast<std::size_t>(col);
                    if (hc.raw_down_out)
                        hc.raw_down_out[off] = raw;
                    const float scaled = raw * 0.25f;
                    const float val = scaled * (1.0f / (1.0f + expf(-scaled)));
                    if (__builtin_expect(!isfinite(val), 0))
                        __builtin_trap();
                    if (hc.activated_down_out)
                        hc.activated_down_out[off] = val;
                    quantizeTwoTermBlock32ToGlobal(val, sc, b_idx, lane);
                }
            }
            if constexpr (!DeferFP32Injection)
                runDeferredFP32Injection4Wave1024(hc, live, lds_buf);
            const bool drain_p3a =
                (wave < 2 && (bid + wave * kGrid) < all_r_blks) ||
                (!DeferFP32Injection && wave >= 4 && wave < 8 && bid < total_branches);
            gridBarrier1024<false>(sc.bar, kGrid, barrier_phase, drain_p3a);
        }

        // Phase 3b: 12-Wave Lockstep SIMD L1D+L2-Cached Pipe=2 IQ4_NL TwoTermQ8 HC_Up + ResidualRead
        {
            auto *lds_raw = reinterpret_cast<std::uint8_t *>(lds_buf);
            auto *lds_p_u4 = reinterpret_cast<uint4 *>(lds_raw);
            auto *lds_r_u4 = reinterpret_cast<uint4 *>(lds_raw + 2560u);
            const auto *lds_p_i4 = reinterpret_cast<const int4 *>(lds_raw);
            const auto *lds_r_i4 = reinterpret_cast<const int4 *>(lds_raw + 2560u);
            float *lds_ps = reinterpret_cast<float *>(lds_raw + 5120u);
            float *lds_rs = reinterpret_cast<float *>(lds_raw + 5440u);
            float *lds_logits = reinterpret_cast<float *>(lds_raw + 5760u);

            const int all_r_u4 = live * 20;
            const int all_r_blks = live * 10;
            if (tid < all_r_u4)
            {
                lds_p_u4[tid] = fast_cb::loadG4<false>(reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.downP())) + tid);
                lds_r_u4[tid] = fast_cb::loadG4<false>(reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.downR())) + tid);
            }
            if (tid < all_r_blks)
            {
                lds_ps[tid] = fast_cb::uniformPtr(sc.downPMeta())[tid].x;
                lds_rs[tid] = fast_cb::uniformPtr(sc.downRMeta())[tid].x;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            const int ch0 = __builtin_amdgcn_readfirstlane((bid * H) / kGrid);
            const int ch1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / kGrid);
            const int n_ch = ch1 - ch0; // 42 or 43
            const int tot_k = n_ch * 4; // 168 or 172
            if (wave < 12)
            {
                const int wc = __builtin_amdgcn_readfirstlane(wave >> 2);
                const int wr = __builtin_amdgcn_readfirstlane((live > 2) ? (wave & 3) : ((wave + wc) & 3));
                const int r0 = wr << 1;
                const int k_idx = (wc << 6) + lane;
                if (r0 < live && k_idx < tot_k)
                {
                    const int r1 = (r0 + 1 < live) ? (r0 + 1) : r0;
                    int br = 0;
                    int c = k_idx;
                    if (c >= n_ch) { c -= n_ch; ++br; }
                    if (c >= n_ch) { c -= n_ch; ++br; }
                    if (c >= n_ch) { c -= n_ch; ++br; }
                    const int col = br * H + ch0 + c;
                    const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_up.quantised.payload));
                    const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_up.quantised.scales));
                    auto ld = [&](int bk, uint4 &wv, std::uint16_t &sv) __attribute__((always_inline)) {
                        const std::uint32_t lin =
                            static_cast<std::uint32_t>(bk) * 10240u + static_cast<std::uint32_t>(col);
                        wv = fast_cb::loadBufL1D4(r_wp, lin << 4u);
                        const std::uint32_t sw = fast_cb::loadBufL1D32(r_ws, (lin & ~1u) << 1u);
                        sv = (lin & 1u) ? static_cast<std::uint16_t>(sw >> 16u)
                                        : static_cast<std::uint16_t>(sw & 0xFFFFu);
                    };
                    float sp0 = 0.0f, sr0 = 0.0f, sp1 = 0.0f, sr1 = 0.0f;
                    auto cs = [&](int bk, const uint4 &wv, std::uint16_t sv) __attribute__((always_inline)) {
                        constexpr std::uint32_t kL0 = 0xbfad9881u, kL1 = 0xf6eaddcfu;
                        constexpr std::uint32_t kL2 = 0x26190d01u, kL3 = 0x71594535u;
                        auto lutLo = [&](std::uint32_t w) __attribute__((always_inline)) -> int {
                            const std::uint32_t idx = w & 0x07070707u;
                            return static_cast<int>(__builtin_amdgcn_perm(
                                __builtin_amdgcn_perm(kL3, kL2, idx),
                                __builtin_amdgcn_perm(kL1, kL0, idx),
                                0x03020100u | ((w >> 1u) & 0x04040404u)));
                        };
                        auto lutHi = [&](std::uint32_t w) __attribute__((always_inline)) -> int {
                            const std::uint32_t idx = (w >> 4u) & 0x07070707u;
                            return static_cast<int>(__builtin_amdgcn_perm(
                                __builtin_amdgcn_perm(kL3, kL2, idx),
                                __builtin_amdgcn_perm(kL1, kL0, idx),
                                0x03020100u | ((w >> 5u) & 0x04040404u)));
                        };
                        const int l0 = r0 * 10 + bk;
                        const int l1 = r1 * 10 + bk;
                        int dp0 = 0, dq0 = 0, dp1 = 0, dq1 = 0;
                        {
                            const int w0 = lutLo(wv.x), w1 = lutLo(wv.y), w2 = lutLo(wv.z), w3 = lutLo(wv.w);
                            const int4 p00 = lds_p_i4[l0 << 1], q00 = lds_r_i4[l0 << 1];
                            dp0 = rocm_integer_contract::signedDot4(p00.x, w0, 0);
                            dp0 = rocm_integer_contract::signedDot4(p00.y, w1, dp0);
                            dp0 = rocm_integer_contract::signedDot4(p00.z, w2, dp0);
                            dp0 = rocm_integer_contract::signedDot4(p00.w, w3, dp0);
                            dq0 = rocm_integer_contract::signedDot4(q00.x, w0, 0);
                            dq0 = rocm_integer_contract::signedDot4(q00.y, w1, dq0);
                            dq0 = rocm_integer_contract::signedDot4(q00.z, w2, dq0);
                            dq0 = rocm_integer_contract::signedDot4(q00.w, w3, dq0);
                            if (r0 + 1 < live)
                            {
                                const int4 p10 = lds_p_i4[l1 << 1], q10 = lds_r_i4[l1 << 1];
                                dp1 = rocm_integer_contract::signedDot4(p10.x, w0, 0);
                                dp1 = rocm_integer_contract::signedDot4(p10.y, w1, dp1);
                                dp1 = rocm_integer_contract::signedDot4(p10.z, w2, dp1);
                                dp1 = rocm_integer_contract::signedDot4(p10.w, w3, dp1);
                                dq1 = rocm_integer_contract::signedDot4(q10.x, w0, 0);
                                dq1 = rocm_integer_contract::signedDot4(q10.y, w1, dq1);
                                dq1 = rocm_integer_contract::signedDot4(q10.z, w2, dq1);
                                dq1 = rocm_integer_contract::signedDot4(q10.w, w3, dq1);
                            }
                        }
                        {
                            const int w4 = lutHi(wv.x), w5 = lutHi(wv.y), w6 = lutHi(wv.z), w7 = lutHi(wv.w);
                            const float wsf = __half2float(__ushort_as_half(sv));
                            const int4 p01 = lds_p_i4[(l0 << 1) | 1], q01 = lds_r_i4[(l0 << 1) | 1];
                            dp0 = rocm_integer_contract::signedDot4(p01.x, w4, dp0);
                            dp0 = rocm_integer_contract::signedDot4(p01.y, w5, dp0);
                            dp0 = rocm_integer_contract::signedDot4(p01.z, w6, dp0);
                            dp0 = rocm_integer_contract::signedDot4(p01.w, w7, dp0);
                            sp0 = device_fp32_contract::add(
                                sp0, device_native_quantised_contract::singleScaleBlock(dp0, wsf, lds_ps[l0]));
                            dq0 = rocm_integer_contract::signedDot4(q01.x, w4, dq0);
                            dq0 = rocm_integer_contract::signedDot4(q01.y, w5, dq0);
                            dq0 = rocm_integer_contract::signedDot4(q01.z, w6, dq0);
                            dq0 = rocm_integer_contract::signedDot4(q01.w, w7, dq0);
                            sr0 = device_fp32_contract::add(
                                sr0, device_native_quantised_contract::singleScaleBlock(dq0, wsf, lds_rs[l0]));
                            if (r0 + 1 < live)
                            {
                                const int4 p11 = lds_p_i4[(l1 << 1) | 1], q11 = lds_r_i4[(l1 << 1) | 1];
                                dp1 = rocm_integer_contract::signedDot4(p11.x, w4, dp1);
                                dp1 = rocm_integer_contract::signedDot4(p11.y, w5, dp1);
                                dp1 = rocm_integer_contract::signedDot4(p11.z, w6, dp1);
                                dp1 = rocm_integer_contract::signedDot4(p11.w, w7, dp1);
                                sp1 = device_fp32_contract::add(
                                    sp1, device_native_quantised_contract::singleScaleBlock(dp1, wsf, lds_ps[l1]));
                                dq1 = rocm_integer_contract::signedDot4(q11.x, w4, dq1);
                                dq1 = rocm_integer_contract::signedDot4(q11.y, w5, dq1);
                                dq1 = rocm_integer_contract::signedDot4(q11.z, w6, dq1);
                                dq1 = rocm_integer_contract::signedDot4(q11.w, w7, dq1);
                                sr1 = device_fp32_contract::add(
                                    sr1, device_native_quantised_contract::singleScaleBlock(dq1, wsf, lds_rs[l1]));
                            }
                        }
                    };
                    uint4 wA{}, wB{};
                    std::uint16_t sA = 0u, sB = 0u;
                    ld(0, wA, sA);
#pragma unroll 1
                    for (int b = 0; b < 8; b += 2)
                    {
                        ld(b + 1, wB, sB);
                        cs(b, wA, sA);
                        ld(b + 2, wA, sA);
                        cs(b + 1, wB, sB);
                    }
                    ld(9, wB, sB);
                    cs(8, wA, sA);
                    cs(9, wB, sB);
                    lds_logits[(r0 * 4 + br) * 44 + c] = device_fp32_contract::add(sp0, sr0);
                    if (r0 + 1 < live)
                        lds_logits[(r1 * 4 + br) * 44 + c] = device_fp32_contract::add(sp1, sr1);
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (wave < live && lane < n_ch)
            {
                const int ch = ch0 + lane;
                const float *norm_row =
                    hc.normalized_out + static_cast<std::size_t>(wave) * 10240u + static_cast<std::size_t>(ch);
                float n0 = __uint_as_float(fast_cb::loadG32<false>(norm_row));
                float n1 = __uint_as_float(fast_cb::loadG32<false>(norm_row + 2560u));
                float n2 = __uint_as_float(fast_cb::loadG32<false>(norm_row + 5120u));
                float n3 = __uint_as_float(fast_cb::loadG32<false>(norm_row + 7680u));
                asm volatile("" : "+v"(n0), "+v"(n1), "+v"(n2), "+v"(n3));
                float mixed = 0.0f;
                mixed = appendReadBranch0ULP(mixed, lds_logits[(wave * 4 + 0) * 44 + lane], n0);
                mixed = appendReadBranch0ULP(mixed, lds_logits[(wave * 4 + 1) * 44 + lane], n1);
                mixed = appendReadBranch0ULP(mixed, lds_logits[(wave * 4 + 2) * 44 + lane], n2);
                mixed = appendReadBranch0ULP(mixed, lds_logits[(wave * 4 + 3) * 44 + lane], n3);
                mixed *= 0.25f;
                const std::size_t mix_off = static_cast<std::size_t>(wave) * 2560u + static_cast<std::size_t>(ch);
                hc.mixed_out[mix_off] = mixed;
                if constexpr (WriteMixedHalf2)
                    reinterpret_cast<__half *>(sc.mixedHalf2())[mix_off] = __float2half_rn(mixed);
            }
        }
        gridBarrier1024<false>(sc.bar, kGrid, barrier_phase, true);
        if constexpr (WriteGlobalMixedQ8)
        {
            const int total_blks = live * 80;
            const int b0 = __builtin_amdgcn_readfirstlane((bid * total_blks) / kGrid);
            const int b1 = __builtin_amdgcn_readfirstlane(((bid + 1) * total_blks) / kGrid);
            const int sg = tid >> 5;
            const int wl = tid & 31;
            const int b = b0 + sg;
            if (b < b1)
            {
                const std::size_t elem = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                const float v = __uint_as_float(fast_cb::loadG32<false>(hc.mixed_out + elem));
                quantizeBlock32Exact<MoEMixedReciprocal>(
                    v, sc.mixed_q8, sc.mixed_meta, elem, static_cast<std::size_t>(b));
            }
            gridBarrier1024<false>(sc.bar, kGrid, barrier_phase, b0 < b1);
        }
        barrier_phase = __builtin_amdgcn_readfirstlane(barrier_phase);
#else
        (void)hc; (void)sc; (void)live; (void)lds_buf; (void)barrier_phase;
        __builtin_trap();
#endif
    }

    /** @brief Extended 65,040 B LDS union (<= 65,536 B on GFX9, 1 CTA/CU) for `IQ2_S`/`IQ2_XS` 64c4w grids. */
    struct alignas(16) VerifierCompact8Shared65K
    {
        union
        {
            alignas(16) std::uint8_t raw[65024u];
            float prefix[kPrefix1024LdsFloats];
            decltype(VerifierHCFFN1024Shared::u.dir) dir;
        } u;
        std::uint32_t dyn_tile;
        std::uint32_t dyn_tile_pair[2];
    };
    static_assert(sizeof(VerifierCompact8Shared65K) <= 65536u,
                  "Compact8 65K IQ2 shared arena must fit within GFX9 64 KiB LDS");

    /**
     * @brief L1I-compact, 0-spill, PRIV=0, RMax=8 persistent MI50 HCFFN megakernel.
     */
    template <int HcCB, int ShGuCB, int ShDnCB, int RoutedGuCB, int RoutedDnCB>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierHCFFNCompact8Kernel(GroupedVerifierHCFFNInvocation inv)
    {
        static_assert(HcCB == 19 || HcCB == 4, "Compact8 HCFFN requires Q8_0 or IQ4_NL HC prefix");
        static_assert(fast_cb::kHasFastPath<ShGuCB> && fast_cb::kHasFastPath<ShDnCB> &&
                      (fast_cb::kHasFastPath<RoutedGuCB> || RoutedGuCB == kMixedIQ2S_IQ2XXS) &&
                      fast_cb::kHasFastPath<RoutedDnCB>,
                      "Compact8 HCFFN requires fast codebooks");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int R = 320;
        constexpr int E = 512;
        constexpr int kTopK = 10;
        constexpr int kGrid = 60;
        constexpr bool kUse65kLds = (RoutedGuCB == 13 || RoutedGuCB == 14);
        using Compact8SharedT = std::conditional_t<kUse65kLds, VerifierCompact8Shared65K, VerifierHCFFN1024Shared>;
        constexpr std::size_t kArenaBytes = kUse65kLds ? 65024u : kHCFFN1024ArenaBytes;
        __shared__ Compact8SharedT shared;

        using Inv = GroupedVerifierHCFFNInvocation;
        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int cap = __builtin_amdgcn_readfirstlane(inv.row_capacity);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int wlane = tid & 63;

        if (live == 0)
        {
            auto *ro0 = phaseKernargField<Inv, float *, offsetof(Inv, routed_out)>();
            auto *so0 = phaseKernargField<Inv, float *, offsetof(Inv, shared_output)>();
            auto *co0 = phaseKernargField<Inv, float *, offsetof(Inv, combined_out)>();
            const std::size_t total = static_cast<std::size_t>(cap) * 2560u;
            for (std::size_t idx = static_cast<std::size_t>(bid) * kThreads1024 + static_cast<std::size_t>(tid);
                 idx < total;
                 idx += static_cast<std::size_t>(kGrid) * kThreads1024)
            {
                if (ro0) ro0[idx] = 0.0f;
                if (so0) so0[idx] = 0.0f;
                co0[idx] = 0.0f;
            }
            return;
        }

        const int Fr = __builtin_amdgcn_readfirstlane(inv.routed_intermediate);
        const int Fs = __builtin_amdgcn_readfirstlane(inv.shared_intermediate);
        std::size_t hc_tail = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, cap, H, R, hc_tail);
        const HCFFN1024ScratchLayout sc{hc_sc, hc_tail, cap, H, E, kTopK, Fr, Fs};
        // Avoid loading 16+ `inv.iq_tables` SGPRs at prologue when no IQ-grid codebook is instantiated!
        constexpr bool kNeedsIQ =
            (ShGuCB == 12 || ShGuCB == 13 || ShGuCB == 14 || ShGuCB == 15 ||
             ShDnCB == 12 || ShDnCB == 13 || ShDnCB == 14 || ShDnCB == 15 ||
             RoutedGuCB == 12 || RoutedGuCB == 13 || RoutedGuCB == 14 || RoutedGuCB == 15 ||
             RoutedGuCB == kMixedIQ2S_IQ2XXS ||
             RoutedDnCB == 12 || RoutedDnCB == 13 || RoutedDnCB == 14 || RoutedDnCB == 15);
        const NativeEmbeddingIQTables empty_iq{};
        const rocm_q8_residual::NativeDecoder decoder(kNeedsIQ ? inv.iq_tables : empty_iq);
        unsigned barrier_phase = 0u;

        // Tail LDS slots preserved across Bar4a (ptr prefetch) and ActDir->P5 (selected-expert bitmask).
        constexpr std::size_t kP4aInjLdsOff = 50240u;
        constexpr std::size_t kPtrPrefetchLdsOff = kUse65kLds ? 64896u : 63872u;   // 3 x uintptr_t = 24 B ({rt, bank, local_mask})
        constexpr std::size_t kSavedMaskAllLdsOff = kUse65kLds ? 64960u : 63936u;  // 16 x uint32_t = 64 B (dir0.mask_all[0..15])
        static_assert(50176u + 5u * sizeof(float) <= kP4aInjLdsOff,
                      "Compact8 Phase 4a aux scratch must not overlap deferred FP32 injection LDS");
        static_assert((kP4aInjLdsOff & 15u) == 0u && kP4aInjLdsOff + 10240u <= kPtrPrefetchLdsOff,
                      "Compact8 Phase 4a deferred FP32 injection LDS must fit before pointer prefetch tail");
        static_assert((kPtrPrefetchLdsOff & 15u) == 0u &&
                          kPtrPrefetchLdsOff + 3u * sizeof(std::uintptr_t) <= kSavedMaskAllLdsOff,
                      "Compact8 pointer prefetch tail must not overlap saved mask_all tail");
        static_assert(kSavedMaskAllLdsOff + 16u * sizeof(std::uint32_t) <= kArenaBytes,
                      "Compact8 saved mask_all tail must fit within LDS arena");

        // =====================================================================
        // Phases 1..3: Compact8 HC Prefix (mixed_h2 pre-packed in P3b into dead
        //              hcDownPartials; mixed_q8 and deferred FP32 Injection
        //              both overlapped onto Phase 4a free waves while
        //              `normalized_out` is still hot in L2!)
        // =====================================================================
        if constexpr (HcCB == 19)
            executeVerifierHCPrefix1024Compact8<false, true, true, true>(inv.hc, sc.hc, live, shared.u.prefix, barrier_phase);
        else
            executeVerifierHCPrefix1024Compact8IQ4NL<false, true, true, true>(inv.hc, sc.hc, live, shared.u.prefix, barrier_phase);

        // =====================================================================
        // Phase 4a: Exact 0-ULP Pre-Packed FP16 Router || Deferred FP32 Injection
        //           (`bid < live*4`, `waves 4..7`) || SharedGate (`bid 32..32+live-1`,
        //           `waves 12..15`) || FP32 mixed_q8 Quant || LDS bank-ptr prefetch
        // =====================================================================
        {
            const int e_begin = __builtin_amdgcn_readfirstlane((bid * E) / kGrid);
            const int e_end = __builtin_amdgcn_readfirstlane(((bid + 1) * E) / kGrid);
            const int nl = __builtin_amdgcn_readfirstlane(e_end - e_begin); // 8 or 9 <= 9
            const float *mixed_base = fast_cb::uniformPtr(inv.hc.mixed_out);
            const auto *mixed_h2_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.hc.mixedHalf2()));
            const auto *gate_base = fast_cb::uniformPtr(
                static_cast<const std::uint32_t *>(inv.router_weights.floating_weights));
            auto *lds_h2 = reinterpret_cast<uint4 *>(shared.u.raw);
            auto *lds_w = reinterpret_cast<uint4 *>(shared.u.raw + 40960u);
            float *lds_aux = reinterpret_cast<float *>(shared.u.raw + 50176u);
            float *lds_inj = reinterpret_cast<float *>(shared.u.raw + kP4aInjLdsOff);
            {
                const int r = __builtin_amdgcn_readfirstlane(wave >> 1);
                const int h = __builtin_amdgcn_readfirstlane(wave & 1);
                if (r < live)
                {
                    const uint4 *mr = mixed_h2_u4 + static_cast<std::size_t>(r) * 320u;
                    const int k_end = h * 160 + 160;
#pragma unroll
                    for (int step = 0; step < 3; ++step)
                    {
                        const int k = h * 160 + step * 64 + wlane;
                        if (k < k_end)
                            lds_h2[k * 8 + ((r ^ k) & 7)] = fast_cb::loadG4<false>(mr + k);
                    }
                }
            }
            if (tid == 0)
            {
                reinterpret_cast<std::uint32_t *>(lds_aux + 4)[0] = 0u;
                reinterpret_cast<std::uint32_t *>(lds_inj + 256)[0] = 0u;
                if (bid == 0)
                {
                    *sc.phase5TileCounter() = 0u;
                    *sc.phase6TileCounter() = 0u;
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            const int n_inj = live << 2;
            const bool inj_cta = (bid < n_inj);
            const int r_w = inj_cta
                ? ((wave < 4) ? wave : ((wave >= 8) ? (wave - 4) : -1))
                : wave;
            if (r_w >= 0 && r_w < nl)
            {
                const int p_loc = wlane >> 3;
                const int r_loc = wlane & 7;
                const int r_safe = (r_loc < live) ? r_loc : 0;
                uint4 *my_w = lds_w + r_w * 64;
                const int k_base = p_loc * 40;
                const int w_swz = (p_loc << 3) | (r_loc ^ p_loc);
                const auto r_wbuf = fast_cb::makeSlcBufferRsrc(
                    gate_base + static_cast<std::size_t>(e_begin + r_w) * 1280u);
                const std::uint32_t wb = static_cast<std::uint32_t>(k_base + r_loc) * 16u;
                const uint4 w0 = fast_cb::loadBufSlc4(r_wbuf, wb + 0u);
                const uint4 w1 = fast_cb::loadBufSlc4(r_wbuf, wb + 128u);
                const uint4 w2 = fast_cb::loadBufSlc4(r_wbuf, wb + 256u);
                const uint4 w3 = fast_cb::loadBufSlc4(r_wbuf, wb + 384u);
                const uint4 w4 = fast_cb::loadBufSlc4(r_wbuf, wb + 512u);
                const uint4 warr[5] = {w0, w1, w2, w3, w4};
                float acc = 0.0f;
#pragma unroll
                for (int c = 0; c < 5; ++c)
                {
                    my_w[w_swz] = warr[c];
                    __builtin_amdgcn_wave_barrier();
                    const int j0 = c * 8;
#pragma unroll
                    for (int k = 0; k < 8; ++k)
                    {
                        const int kj = k_base + j0 + k;
                        const uint4 ww = my_w[(p_loc << 3) | (k ^ p_loc)];
                        const uint4 xv = lds_h2[kj * 8 + ((r_safe ^ kj) & 7)];
                        acc = router_native::router_fp16_fdot2_pair(xv.x, ww.x, acc);
                        acc = router_native::router_fp16_fdot2_pair(xv.y, ww.y, acc);
                        acc = router_native::router_fp16_fdot2_pair(xv.z, ww.z, acc);
                        acc = router_native::router_fp16_fdot2_pair(xv.w, ww.w, acc);
                    }
                }
                float tot = acc;
#pragma unroll
                for (int p = 1; p < 8; ++p)
                    tot = __fadd_rn(tot, __shfl(acc, (p << 3) | r_loc, 64));
                if (p_loc == 0 && r_loc < live)
                {
                    sc.routerLogits()[static_cast<std::size_t>(r_loc) * 512u +
                                      static_cast<std::size_t>(e_begin + r_w)] = tot;
                }
            }
            else if (inj_cta && wave >= 4 && wave < 8)
            {
                runDeferredFP32Injection4Wave1024(inv.hc, live, lds_inj);
            }
            else if (!inj_cta && bid >= 32 && bid < 32 + live && wave >= 12)
            {
                const auto *sh_gate_inp = fast_cb::uniformPtr(
                    phaseKernargField<Inv, const float *, offsetof(Inv, shared_gate_inp)>());
                runRouterOverlapAux1024(
                    bid - 32, kGrid, live, mixed_base, sh_gate_inp,
                    sc.sharedGateVals(), sc.hc.mixed_q8, sc.hc.mixed_meta, lds_aux);
            }
            else
            {
                // Pack remaining free waves across all 60 CTAs (`>= 3` waves on every CTA for live in 1..8)
                // into a contiguous subwarp space for exact FP32 `mixed_out -> mixed_q8/meta` quantization.
                const int sg_end = 32 + live;
                int my_w = -1;
                int base_w = 0;
                if (bid < n_inj)
                {
                    if (wave >= 13) my_w = wave - 13;
                    base_w = bid * 3;
                }
                else if (bid < 32)
                {
                    if (wave >= 9) my_w = wave - 9;
                    base_w = n_inj * 3 + (bid - n_inj) * 7;
                }
                else if (bid < sg_end)
                {
                    if (wave >= 9 && wave < 12) my_w = wave - 9;
                    base_w = n_inj * 3 + (32 - n_inj) * 7 + (bid - 32) * 3;
                }
                else
                {
                    if (wave >= 9) my_w = wave - 9;
                    base_w = n_inj * 3 + (32 - n_inj) * 7 + live * 3 + (bid - sg_end) * 7;
                }
                if (my_w >= 0)
                {
                    const int tot_sw = (n_inj * 3 + (32 - n_inj) * 7 + live * 3 + (kGrid - sg_end) * 7) * 2;
                    const int sw_id = (base_w + my_w) * 2 + (wlane >> 5);
                    const int wl32 = wlane & 31;
                    const int total_h_blks = live * 80;
                    // Hide the cold 3-hop `rt -> bank -> local_compute_mask` pointer chase before Bar4a
                    // on every CTA (`my_w == 0` is always live across `bid = 0..59`, published by Bar4a).
                    if (my_w == 0 && wlane == 0)
                    {
                        const auto *rt_p = fast_cb::uniformPtr(reinterpret_cast<const DeviceMoELayerRuntimeView *>(
                            phaseKernargField<Inv, DeviceMoELayerRuntime *, offsetof(Inv, runtime_layer)>()));
                        const std::uint32_t b_idx = __builtin_amdgcn_readfirstlane(
                            router_native::runtime_require_decode_execution_bank(rt_p));
                        const DeviceMoEPlacementBankView *bs = fast_cb::uniformPtr(
                            router_native::runtime_placement_banks(rt_p));
                        if (!bs)
                            __builtin_trap();
                        const DeviceMoEPlacementBankView *bk = &bs[b_idx];
                        auto *ptr_lds = reinterpret_cast<std::uintptr_t *>(shared.u.raw + kPtrPrefetchLdsOff);
                        ptr_lds[0] = reinterpret_cast<std::uintptr_t>(rt_p);
                        ptr_lds[1] = reinterpret_cast<std::uintptr_t>(bk);
                        ptr_lds[2] = reinterpret_cast<std::uintptr_t>(bk->local_compute_mask);
                    }
                    for (int b = sw_id; b < total_h_blks; b += tot_sw)
                    {
                        const std::size_t eoff = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl32);
                        const float mv = __uint_as_float(fast_cb::loadG32<false>(mixed_base + eoff));
                        quantizeBlock32MoE1024(mv, sc.hc.mixed_q8, sc.hc.mixed_meta, eoff, static_cast<std::size_t>(b));
                    }
                }
            }
        }
        gridBarrier1024<false>(sc.hc.bar, kGrid, barrier_phase, true);

        // =====================================================================
        // Compile-Time Constant 64 KB AS3 LDS Layout for Phase 5 (`live <= 8`)
        // =====================================================================
        constexpr std::size_t kIQGridBytes =
            (RoutedGuCB == 12) ? (256u * sizeof(std::uint32_t)) :
            (RoutedGuCB == 13) ? (1024u * sizeof(std::uint64_t)) :
            (RoutedGuCB == 14) ? (512u * sizeof(std::uint64_t)) :
            (RoutedGuCB == 15) ? (256u * sizeof(std::uint64_t)) :
            (RoutedGuCB == kMixedIQ2S_IQ2XXS) ? (1280u * sizeof(std::uint64_t)) : 0u;
        constexpr std::size_t kMixedQ8Bytes = 20480u;
        constexpr std::size_t kIQOff = 25600u;
        constexpr std::size_t kFoldOff = kIQOff + ((kIQGridBytes + 63u) & ~std::size_t{63u});
        constexpr bool kCompactActDir = (RoutedGuCB == 13);
        constexpr std::size_t kActDirOff =
            (RoutedGuCB == 13) ? 63488u : ((RoutedGuCB == 14) ? 62464u : 61440u);
        constexpr std::size_t kActDirBytes = kCompactActDir ? 896u : 1920u; // compact: 160+80+640=880 -> 896 B aligned
        constexpr std::size_t kP5ChunkLdsOff = kActDirOff + kActDirBytes;
        constexpr bool kCanDoubleBufP5 = (kFoldOff + 32768u <= kActDirOff);
        constexpr std::size_t kP5FoldBytes = kCanDoubleBufP5 ? 32768u : 16384u;
        static_assert(kFoldOff + kP5FoldBytes <= kActDirOff,
                      "Compact8 Phase 5 fold buffer must not overlap LDS ActiveDir");
        static_assert(!(ShGuCB == 8) || (kFoldOff + 8u * 644u * sizeof(float) <= kActDirOff),
                      "Compact8 Phase 4bc Q6_K 10-wave fold buffer must fit before LDS ActiveDir");
        static_assert(!(RoutedGuCB == 5 || RoutedGuCB == 24 || RoutedGuCB == 12 ||
                        RoutedGuCB == 14 || RoutedGuCB == 15 || RoutedGuCB == 4) ||
                          (kFoldOff + 7u * 1152u * sizeof(float) <= kActDirOff),
                      "Compact8 Phase 5 64-col Rot3 1-barrier fold buffer must fit before LDS ActiveDir");
        static_assert(!(RoutedGuCB == 13) || (31232u + 7u * 1152u * sizeof(float) <= kActDirOff),
                      "Compact8 IQ2_S compacted 64-col Rot3 fold buffer must fit before LDS ActiveDir");
        static_assert(kP5ChunkLdsOff + 324u <= kPtrPrefetchLdsOff,
                      "Compact8 Phase 5 chunk descriptor tail must fit before pointer prefetch / mask_all tail");
        static_assert(16u * 2688u <= kActDirOff,
                      "Compact8 Phase 6 wave staging LDS must not overlap LDS ActiveDir");
        auto *p5_mixed_q8 = reinterpret_cast<std::int8_t *>(shared.u.raw);
        auto *p5_mixed_meta = reinterpret_cast<float2 *>(shared.u.raw + kMixedQ8Bytes);
        float *p5_fold = reinterpret_cast<float *>(shared.u.raw + kFoldOff);
        // Keep unconditional AS3 provenance (no `?: nullptr` ternary) so LLVM emits `ds_read_b32`, never `flat_load`.
        const std::uint32_t *iq3_lds = reinterpret_cast<const std::uint32_t *>(shared.u.raw + kIQOff);
        const std::uint64_t *iq2_lds = reinterpret_cast<const std::uint64_t *>(shared.u.raw + kIQOff);

        auto stageMixedAndIQToLdsWithAux = [&](auto &&aux_issue_fn) __attribute__((always_inline)) {
            const auto *src_q8_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.hc.mixed_q8));
            const auto *src_meta_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.hc.mixed_meta));
            const int q8_u4_cnt = live * 160;
            const int meta_u4_cnt = live * 40;
            uint4 st_q0{}, st_q1{}, st_m0{};
            std::uint32_t st_iq3 = 0u;
            std::uint64_t st_iq2 = 0ull;
            std::uint64_t st_iq2x = 0ull;
            if (tid < q8_u4_cnt)
                st_q0 = fast_cb::loadG4<false>(src_q8_u4 + tid);
            if (tid + kThreads1024 < q8_u4_cnt)
                st_q1 = fast_cb::loadG4<false>(src_q8_u4 + tid + kThreads1024);
            if (tid < meta_u4_cnt)
                st_m0 = fast_cb::loadG4<false>(src_meta_u4 + tid);
            if constexpr (RoutedGuCB == 12)
            {
                if (tid < 256)
                    st_iq3 = fast_cb::loadG32<false>(decoder.d_iq3xxs_grid + tid);
            }
            else if constexpr (RoutedGuCB == 13)
            {
                st_iq2 = decoder.d_iq2s_grid[tid];
            }
            else if constexpr (RoutedGuCB == 14)
            {
                if (tid < 512)
                    st_iq2 = decoder.d_iq2xs_grid[tid];
            }
            else if constexpr (RoutedGuCB == 15)
            {
                if (tid < 256)
                    st_iq2 = decoder.d_iq2xxs_grid[tid];
            }
            else if constexpr (RoutedGuCB == kMixedIQ2S_IQ2XXS)
            {
                st_iq2 = decoder.d_iq2s_grid[tid];
                if (tid < 256)
                    st_iq2x = decoder.d_iq2xxs_grid[tid];
            }
            // Issue cold HBM2 SharedGU weight loads AFTER L2 stageMixed loads (GCN vmcnt FIFO):
            // LDS writes below wait only on earlier stageMixed loads while weight fetches keep flying!
            aux_issue_fn();
            auto *dst_q8_u4 = reinterpret_cast<uint4 *>(p5_mixed_q8);
            if (tid < q8_u4_cnt)
                dst_q8_u4[tid] = st_q0;
            if (tid + kThreads1024 < q8_u4_cnt)
                dst_q8_u4[tid + kThreads1024] = st_q1;
            auto *dst_meta_u4 = reinterpret_cast<uint4 *>(p5_mixed_meta);
            if (tid < meta_u4_cnt)
                dst_meta_u4[tid] = st_m0;
            if constexpr (RoutedGuCB == 12)
            {
                auto *dst = reinterpret_cast<std::uint32_t *>(shared.u.raw + kIQOff);
                if (tid < 256)
                    dst[tid] = st_iq3;
            }
            else if constexpr (RoutedGuCB == 13)
            {
                auto *dst = reinterpret_cast<std::uint64_t *>(shared.u.raw + kIQOff);
                dst[tid] = st_iq2;
            }
            else if constexpr (RoutedGuCB == 14)
            {
                auto *dst = reinterpret_cast<std::uint64_t *>(shared.u.raw + kIQOff);
                if (tid < 512)
                    dst[tid] = st_iq2;
            }
            else if constexpr (RoutedGuCB == 15)
            {
                auto *dst = reinterpret_cast<std::uint64_t *>(shared.u.raw + kIQOff);
                if (tid < 256)
                    dst[tid] = st_iq2;
            }
            else if constexpr (RoutedGuCB == kMixedIQ2S_IQ2XXS)
            {
                auto *dst = reinterpret_cast<std::uint64_t *>(shared.u.raw + kIQOff);
                dst[tid] = st_iq2;
                if (tid < 256)
                    dst[1024 + tid] = st_iq2x;
            }
            (void)st_iq2x;
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        };
        auto stageMixedAndIQToLds = [&]() __attribute__((always_inline)) {
            stageMixedAndIQToLdsWithAux([]() __attribute__((always_inline)) {});
        };

        // =====================================================================
        // Phase 4bc: 8-CTA Zero-Barrier 1-Wave Exact 512-Expert Top-K
        //            (CTAs 52..59 wave 0, decoupled from 12-wave stageMixed on waves 4..15)
        //            || 40-CTA SharedGU (Q8 Pipe=3 8-wave / Q6_K FIFO-overlapped 10-wave, CTAs 0..39)
        // =====================================================================
        const auto *ptr_lds_p4 = reinterpret_cast<const std::uintptr_t *>(shared.u.raw + kPtrPrefetchLdsOff);
        const auto *rt = fast_cb::uniformPtr(
            reinterpret_cast<const DeviceMoELayerRuntimeView *>(ptr_lds_p4[0]));
        const DeviceMoEPlacementBankView &bank = *fast_cb::uniformPtr(
            reinterpret_cast<const DeviceMoEPlacementBankView *>(ptr_lds_p4[1]));

        const int fs_blocks = __builtin_amdgcn_readfirstlane(Fs >> 5);
        const int fs_quarters = __builtin_amdgcn_readfirstlane(Fs >> 2);
        std::int8_t *shared_q8 = sc.sharedQ8();
        float2 *shared_meta = sc.sharedMeta();
        float *shared_sw_tmp = sc.sharedRaw();
        const std::uint8_t *local_mask_ptr = fast_cb::uniformPtr(
            reinterpret_cast<const std::uint8_t *>(ptr_lds_p4[2]));
        const bool fast_sh_q8 =
            (ShGuCB == 19) && (Fs == 160) &&
            (inv.shared_gate.k_partitions == 16) && (inv.shared_up.k_partitions == 16);
        const bool fast_sh_q6 =
            (ShGuCB == 8) && (Fs == 160) &&
            (inv.shared_gate.k_partitions == 16) && (inv.shared_up.k_partitions == 16) &&
            (::llaminar2::nativeQuantisedLayoutRepresentation(inv.shared_gate.quantised.metadata_layout) ==
             ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded) &&
            (::llaminar2::nativeQuantisedLayoutRepresentation(inv.shared_up.quantised.metadata_layout) ==
             ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded);

        bool p4bc_wrote = false;
        if (bid >= 52 && (bid - 52) < live)
        {
            p4bc_wrote = true;
            const int my_row = bid - 52;
            const bool norm_tk = phaseKernargField<Inv, bool, offsetof(Inv, norm_topk_prob)>();
            auto *r_idx_out = phaseKernargField<Inv, float *, offsetof(Inv, routing_indices_out)>();
            auto *r_w_out = phaseKernargField<Inv, float *, offsetof(Inv, routing_weights_out)>();
            // 4-wave threshold-pruned exact 512-expert Top-K (`waves 0..3`) with latency-hidden
            // stageMixed on `waves 4..15`: issue global loads before barrier #1 (LDSOnly join does
            // not drain vmcnt) and commit ds_write during wave 0's 10-round merge before barrier #5.
            const int t768 = tid - 256; // 0..767 across waves 4..15
            const int q8_u4_cnt = live * 160;
            const int meta_u4_cnt = live * 40;
            uint4 st_q8_0{}, st_q8_1{}, st_mt_0{};
            std::uint32_t st_iq3 = 0u;
            if (wave == 0)
            {
                selectExact512Wave1PerRow(
                    sc.routerLogits() + static_cast<std::size_t>(my_row) * 512u,
                    my_row, kTopK, norm_tk,
                    local_mask_ptr,
                    r_idx_out, r_w_out,
                    sc.slotExpertId(), sc.slotWeight(), sc.slotIsLocal(),
                    reinterpret_cast<std::uint32_t *>(p5_fold),
                    reinterpret_cast<std::uint16_t *>(p5_fold + 64));
            }
            else if (wave >= 4)
            {
                const auto *src_q8_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.hc.mixed_q8));
                if (t768 < q8_u4_cnt)
                    st_q8_0 = fast_cb::loadG4<false>(src_q8_u4 + t768);
                if (t768 + 768 < q8_u4_cnt)
                    st_q8_1 = fast_cb::loadG4<false>(src_q8_u4 + t768 + 768);
                const auto *src_meta_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.hc.mixed_meta));
                if (t768 < meta_u4_cnt)
                    st_mt_0 = fast_cb::loadG4<false>(src_meta_u4 + t768);
                if constexpr (RoutedGuCB == 12)
                {
                    if (t768 < 256)
                        st_iq3 = fast_cb::loadG32<false>(decoder.d_iq3xxs_grid + t768);
                }
                auto *dst_q8_u4 = reinterpret_cast<uint4 *>(p5_mixed_q8);
                if (t768 < q8_u4_cnt)
                    dst_q8_u4[t768] = st_q8_0;
                if (t768 + 768 < q8_u4_cnt)
                    dst_q8_u4[t768 + 768] = st_q8_1;
                auto *dst_meta_u4 = reinterpret_cast<uint4 *>(p5_mixed_meta);
                if (t768 < meta_u4_cnt)
                    dst_meta_u4[t768] = st_mt_0;
                if constexpr (RoutedGuCB == 12)
                {
                    auto *dst = reinterpret_cast<std::uint32_t *>(shared.u.raw + kIQOff);
                    if (t768 < 256)
                        dst[t768] = st_iq3;
                }
                else if constexpr (RoutedGuCB == 13)
                {
                    auto *dst = reinterpret_cast<std::uint64_t *>(shared.u.raw + kIQOff);
                    for (int i = t768; i < 1024; i += 768)
                        dst[i] = decoder.d_iq2s_grid[i];
                }
                else if constexpr (RoutedGuCB == 14)
                {
                    auto *dst = reinterpret_cast<std::uint64_t *>(shared.u.raw + kIQOff);
                    if (t768 < 512)
                        dst[t768] = decoder.d_iq2xs_grid[t768];
                }
                else if constexpr (RoutedGuCB == 15)
                {
                    auto *dst = reinterpret_cast<std::uint64_t *>(shared.u.raw + kIQOff);
                    if (t768 < 256)
                        dst[t768] = decoder.d_iq2xxs_grid[t768];
                }
                else if constexpr (RoutedGuCB == kMixedIQ2S_IQ2XXS)
                {
                    auto *dst = reinterpret_cast<std::uint64_t *>(shared.u.raw + kIQOff);
                    for (int i = t768; i < 1024; i += 768)
                        dst[i] = decoder.d_iq2s_grid[i];
                    if (t768 < 256)
                        dst[1024 + t768] = decoder.d_iq2xxs_grid[t768];
                }
            }
        }
        else if (bid < 52)
        {
            auto *sh_g_scr = phaseKernargField<Inv, float *, offsetof(Inv, shared_gate_scratch)>();
            auto *sh_u_scr = phaseKernargField<Inv, float *, offsetof(Inv, shared_up_scratch)>();
            if constexpr (ShGuCB == 19)
            {
                if (__builtin_expect(fast_sh_q8, 1))
                {
                    stageMixedAndIQToLds();
                    if (bid < 40)
                    {
                        p4bc_wrote = true;
                        fusedSharedGateUp4ColQ8Pipe3(
                            inv.shared_gate.quantised, inv.shared_up.quantised,
                            bid << 2, Fs, live, p5_mixed_q8, p5_mixed_meta,
                            p5_fold, shared_sw_tmp, sh_g_scr, sh_u_scr);
                    }
                }
                else
                {
                    stageMixedAndIQToLds();
#pragma unroll 1
                    for (int tile = bid; tile < fs_quarters; tile += 52)
                    {
                        p4bc_wrote = true;
                        fusedSharedGateUp4ColCompact8<ShGuCB>(
                            inv.shared_gate.quantised, inv.shared_up.quantised, inv.shared_gate.k_partitions,
                            tile << 2, Fs, live, p5_mixed_q8, p5_mixed_meta,
                            decoder, p5_fold, shared_sw_tmp, sh_g_scr, sh_u_scr);
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                }
            }
            else if constexpr (ShGuCB == 8)
            {
                if (__builtin_expect(fast_sh_q6, 1))
                {
                    if (bid < 40)
                    {
                        p4bc_wrote = true;
                        fusedSharedGateUp4ColQ6K_10w(
                            inv.shared_gate.quantised, inv.shared_up.quantised,
                            bid << 2, Fs, live, p5_mixed_q8, p5_mixed_meta,
                            p5_fold, shared_sw_tmp, sh_g_scr, sh_u_scr,
                            stageMixedAndIQToLdsWithAux);
                    }
                    else
                    {
                        stageMixedAndIQToLds();
                    }
                }
                else
                {
                    stageMixedAndIQToLds();
#pragma unroll 1
                    for (int tile = bid; tile < fs_quarters; tile += 52)
                    {
                        p4bc_wrote = true;
                        fusedSharedGateUp4ColCompact8<ShGuCB>(
                            inv.shared_gate.quantised, inv.shared_up.quantised, inv.shared_gate.k_partitions,
                            tile << 2, Fs, live, p5_mixed_q8, p5_mixed_meta,
                            decoder, p5_fold, shared_sw_tmp, sh_g_scr, sh_u_scr);
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                }
            }
            else
            {
                stageMixedAndIQToLds();
#pragma unroll 1
                for (int tile = bid; tile < fs_quarters; tile += 52)
                {
                    p4bc_wrote = true;
                    fusedSharedGateUp4ColCompact8<ShGuCB>(
                        inv.shared_gate.quantised, inv.shared_up.quantised, inv.shared_gate.k_partitions,
                        tile << 2, Fs, live, p5_mixed_q8, p5_mixed_meta,
                        decoder, p5_fold, shared_sw_tmp, sh_g_scr, sh_u_scr);
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
        }
        else
        {
            stageMixedAndIQToLds();
        }
        gridBarrier1024<false>(sc.hc.bar, kGrid, barrier_phase, p4bc_wrote);

        const auto *scratch_origin = fast_cb::uniformPtr(static_cast<const std::uint8_t *>(inv.scratch));
        const auto r_scratch = fast_cb::makeSlcBufferRsrc(scratch_origin);
        auto scLoad32 = [&](const void *ptr, std::uint32_t idx) __attribute__((always_inline)) -> std::uint32_t {
            return fast_cb::loadBufL1D32(
                r_scratch, static_cast<std::uint32_t>(static_cast<const std::uint8_t *>(ptr) - scratch_origin) + (idx << 2u));
        };
        auto scLoad8 = [&](const void *ptr, std::uint32_t idx) __attribute__((always_inline)) -> std::uint8_t {
            return fast_cb::loadBufL1D8(
                r_scratch, static_cast<std::uint32_t>(static_cast<const std::uint8_t *>(ptr) - scratch_origin) + idx);
        };

        // Quantize compact 5 KB `shared_sw_tmp` -> `shared_q8/meta` (CTAs 0..1) + build exact
        // 3-bucket deterministic LPT ActiveDir (`count >= 4`, `count == 2..3`, `count == 1`) directly
        // in LDS tail (`shared.u.raw + kActDirOff`, 1,920 B) on all 60 CTAs!
        using ActEidT = std::conditional_t<kCompactActDir, std::uint16_t, std::int32_t>;
        using ActCntT = std::conditional_t<kCompactActDir, std::uint8_t, std::int32_t>;
        using ActSlotT = std::conditional_t<kCompactActDir, std::uint8_t, std::int16_t>;
        constexpr std::size_t kActCntOff = kCompactActDir ? 160u : 320u;
        constexpr std::size_t kActSlotsOff = kCompactActDir ? 240u : 640u;
        auto *lds_act_eid = reinterpret_cast<ActEidT *>(shared.u.raw + kActDirOff);
        auto *lds_act_cnt = reinterpret_cast<ActCntT *>(shared.u.raw + kActDirOff + kActCntOff);
        auto *lds_act_slots = reinterpret_cast<ActSlotT *>(shared.u.raw + kActDirOff + kActSlotsOff);
        int n_active = 0;
        {
            auto &dir0 = *reinterpret_cast<decltype(shared.u.dir) *>(shared.u.raw + kFoldOff);
            auto *cnt32 = dir0.red_keys; // 512 x uint32 per-expert local row bitmask (`1u << r`)
            auto *mask4 = reinterpret_cast<std::uint32_t *>(dir0.red_prob);        // [0..15]: count >= 4
            auto *word_off4 = reinterpret_cast<std::uint32_t *>(dir0.red_prob) + 16u; // [16..31]
            auto *lds_saved_mask_all = reinterpret_cast<std::uint32_t *>(shared.u.raw + kSavedMaskAllLdsOff);
            const int total_slots = live * kTopK;
            if (tid < E)
                cnt32[tid] = 0u;
            if (tid < 16)
            {
                dir0.mask_all[tid] = 0u;
                dir0.mask[tid] = 0u;
                dir0.mask_heavy[tid] = 0u;
                mask4[tid] = 0u;
            }
            int s_eid = 0;
            std::uint8_t s_loc = 0u;
            if (tid < total_slots)
            {
                s_eid = static_cast<int>(scLoad32(sc.slotExpertId(), static_cast<std::uint32_t>(tid)));
                s_loc = scLoad8(sc.slotIsLocal(), static_cast<std::uint32_t>(tid));
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < total_slots)
            {
                dir0.slot_eid[tid] = s_eid;
                dir0.slot_loc[tid] = s_loc;
                const std::uint32_t bit = 1u << (s_eid & 31);
                atomicOr(&dir0.mask_all[s_eid >> 5], bit);
                if (s_loc)
                {
                    const int r = (tid * 6554) >> 16; // exact tid / 10 for tid < 80
                    const std::uint32_t prev_rm = atomicOr(&cnt32[s_eid], 1u << r);
                    const int prev_c = __popc(prev_rm);
                    if (prev_c == 0)
                        atomicOr(&dir0.mask[s_eid >> 5], bit);
                    else if (prev_c == 1)
                        atomicOr(&dir0.mask_heavy[s_eid >> 5], bit);
                    else if (prev_c == 3)
                        atomicOr(&mask4[s_eid >> 5], bit);
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < 16)
            {
                const std::uint32_t ma = dir0.mask_all[tid];
                lds_saved_mask_all[tid] = ma;
                if (bid == 0)
                    reinterpret_cast<std::uint32_t *>(sc.routerLogits())[tid] = ma;
                const std::uint32_t m4 = mask4[tid];
                const std::uint32_t m23 = dir0.mask_heavy[tid] & ~m4;
                const std::uint32_t m1 = dir0.mask[tid] & ~dir0.mask_heavy[tid];
                const std::uint32_t c4 = __popc(m4), c23 = __popc(m23), c1 = __popc(m1);
                std::uint32_t inc4 = c4, inc23 = c23, inc1 = c1;
#pragma unroll
                for (int d = 1; d < 16; d <<= 1)
                {
                    const std::uint32_t u4 = __shfl_up(inc4, d, 16);
                    const std::uint32_t u23 = __shfl_up(inc23, d, 16);
                    const std::uint32_t u1 = __shfl_up(inc1, d, 16);
                    if (tid >= d) { inc4 += u4; inc23 += u23; inc1 += u1; }
                }
                const std::uint32_t n4 = __shfl(inc4, 15, 16);
                const std::uint32_t n23 = __shfl(inc23, 15, 16);
                word_off4[tid] = inc4 - c4;
                dir0.word_off_heavy[tid] = n4 + (inc23 - c23);
                dir0.word_off_single[tid] = n4 + n23 + (inc1 - c1);
                if (tid == 15)
                {
                    dir0.n_active = static_cast<int>(n4 + n23 + inc1);
                    shared.dyn_tile = 1u;
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            n_active = __builtin_amdgcn_readfirstlane(dir0.n_active);
            if (tid < E)
            {
                const std::uint32_t rm = cnt32[tid];
                if (rm != 0u)
                {
                    const int w_idx = tid >> 5;
                    const std::uint32_t m4 = mask4[w_idx];
                    const std::uint32_t m23 = dir0.mask_heavy[w_idx] & ~m4;
                    const std::uint32_t m1 = dir0.mask[w_idx] & ~dir0.mask_heavy[w_idx];
                    const int bit = tid & 31;
                    const std::uint32_t below_mask = (1u << bit) - 1u;
                    const int b = ((m4 >> bit) & 1u)
                        ? (static_cast<int>(word_off4[w_idx]) + __popc(m4 & below_mask))
                        : (((m23 >> bit) & 1u)
                            ? (static_cast<int>(dir0.word_off_heavy[w_idx]) + __popc(m23 & below_mask))
                            : (static_cast<int>(dir0.word_off_single[w_idx]) + __popc(m1 & below_mask)));
                    lds_act_eid[b] = static_cast<ActEidT>(tid);
                    lds_act_cnt[b] = static_cast<ActCntT>(__popc(rm));
                    if constexpr (RoutedGuCB == 5 || RoutedGuCB == 24 || RoutedGuCB == 12 ||
                                  RoutedGuCB == 13 || RoutedGuCB == 14 || RoutedGuCB == 15)
                    {
                        using ExpDescT = std::remove_cv_t<std::remove_reference_t<decltype(bank.experts[0])>>;
                        using MatDescT = std::remove_cv_t<std::remove_reference_t<decltype(bank.experts[0].gate)>>;
                        const auto r_exps = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(bank.experts));
                        const std::uint32_t e_off =
                            static_cast<std::uint32_t>(tid) * static_cast<std::uint32_t>(sizeof(ExpDescT));
                        const std::uint8_t g_ml = fast_cb::loadBufL1D8(
                            r_exps, e_off + static_cast<std::uint32_t>(
                                                offsetof(ExpDescT, gate) + offsetof(MatDescT, metadata_layout)));
                        const std::uint8_t u_ml = fast_cb::loadBufL1D8(
                            r_exps, e_off + static_cast<std::uint32_t>(
                                                offsetof(ExpDescT, up) + offsetof(MatDescT, metadata_layout)));
                        if (::llaminar2::nativeQuantisedLayoutRepresentation(g_ml) !=
                                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded ||
                            ::llaminar2::nativeQuantisedLayoutRepresentation(u_ml) !=
                                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded ||
                            (RoutedGuCB == 13 &&
                             (::llaminar2::nativeQuantisedLayoutCodeBitShift(g_ml) != 0u ||
                              ::llaminar2::nativeQuantisedLayoutCodeBitShift(u_ml) != 0u)))
                            shared.dyn_tile = 0u;
                    }
                }
            }
            else if (tid >= 512 && (tid - 512) < total_slots)
            {
                const int sl = tid - 512;
                if (dir0.slot_loc[sl])
                {
                    const int eid = dir0.slot_eid[sl];
                    const int w_idx = eid >> 5;
                    const int bit = eid & 31;
                    const std::uint32_t below_mask = (1u << bit) - 1u;
                    const std::uint32_t m4 = mask4[w_idx];
                    const std::uint32_t m23 = dir0.mask_heavy[w_idx] & ~m4;
                    const int b = ((m4 >> bit) & 1u)
                        ? (static_cast<int>(word_off4[w_idx]) + __popc(m4 & below_mask))
                        : (((m23 >> bit) & 1u)
                            ? (static_cast<int>(dir0.word_off_heavy[w_idx]) + __popc(m23 & below_mask))
                            : (static_cast<int>(dir0.word_off_single[w_idx]) +
                               __popc((dir0.mask[w_idx] & ~dir0.mask_heavy[w_idx]) & below_mask)));
                    const int r = (sl * 6554) >> 16; // exact sl / 10 for sl < 80
                    const int pos = __popc(cnt32[eid] & ((1u << r) - 1u));
                    lds_act_slots[b * 8 + pos] = static_cast<ActSlotT>(sl);
                }
            }
            if (bid < 2)
            {
                const int sh_q8_blks = live * fs_blocks;
                const int sb_idx = bid * 32 + (tid >> 5);
                if (sb_idx < sh_q8_blks)
                {
                    const std::size_t eoff =
                        static_cast<std::size_t>(sb_idx) * 32u + static_cast<std::size_t>(tid & 31);
                    quantizeBlock32MoE1024(
                        __uint_as_float(fast_cb::loadG32<false>(shared_sw_tmp + eoff)),
                        shared_q8, shared_meta, eoff, static_cast<std::size_t>(sb_idx));
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }

        // =====================================================================
        // Phase 5: Zero-Atomic 1-Barrier 240-Group 64-Col 4-Wave Rot3 Slc Fast Path
        //          (`CB in {5, 24, 12}, Fr=160, kp=16, SB`) || 1-Barrier `CTA_32col` General!
        //          Also hides `selectMoEIntermediateShardRow` inside idle `u == 79` (fast)
        //          or CTA 0 preamble before stealing from `p5_ctr` (general).
        // =====================================================================
        bool selrow_done = false;
        {
            std::int8_t *routed_q8 = sc.routedQ8();
            float2 *routed_meta = sc.routedMeta();
            bool used_fast_p5_64col = false;
            if constexpr (RoutedGuCB == 5 || RoutedGuCB == 24 || RoutedGuCB == 12 ||
                          RoutedGuCB == 13 || RoutedGuCB == 14 || RoutedGuCB == 15 || RoutedGuCB == 4)
            {
                const bool prefer_64col = (RoutedGuCB == 5) || (n_active >= 36);
                const bool all_active_sb = (RoutedGuCB == 4) || (__builtin_amdgcn_readfirstlane(shared.dyn_tile) != 0u);
                if (__builtin_expect(
                        prefer_64col && Fr == 160 && inv.routed_gate_k_partitions == 16 &&
                        n_active <= 80 && live <= 8 && all_active_sb, 1))
                {
                    selrow_done = runP5RoutedGU64Col4wCompact8<RoutedGuCB>(
                        rt, local_mask_ptr,
                        reinterpret_cast<const std::uint32_t *>(shared.u.raw + kSavedMaskAllLdsOff), E,
                        bank, lds_act_eid, lds_act_cnt, lds_act_slots, n_active, Fr,
                        p5_mixed_q8, p5_mixed_meta, iq3_lds, iq2_lds, p5_fold,
                        shared.u.raw + kP5ChunkLdsOff,
                        *reinterpret_cast<std::uint32_t *>(shared.u.raw + kP5ChunkLdsOff + 320u),
                        routed_q8, routed_meta,
                        bid, wave, wlane);
                    used_fast_p5_64col = true;
                }
            }
            if (!used_fast_p5_64col)
            {
            const int fr_blocks = __builtin_amdgcn_readfirstlane(Fr >> 5);
            const int routed_tiles = n_active * fr_blocks;
            std::uint32_t *p5_ctr = sc.phase5TileCounter();
            constexpr int kP5RMax =
                (RoutedGuCB == 8 || RoutedGuCB == 13 || RoutedGuCB == 14 || RoutedGuCB == kMixedIQ2S_IQ2XXS) ? 4 : 8;
            constexpr bool kUseDBuf = kCanDoubleBufP5 && (kP5RMax == 8);

            selrow_done = true;
            const int init_routed = kGrid - 1;
            int rt_tile = -1;
            if (bid == 0)
            {
                const auto *ma = reinterpret_cast<const std::uint32_t *>(shared.u.raw + kSavedMaskAllLdsOff);
                for (int eid_v = tid; eid_v < E; eid_v += kThreads1024)
                {
                    if (((ma[eid_v >> 5] >> (eid_v & 31)) & 1u) != 0u)
                    {
                        const auto &binding = *fast_cb::uniformPtr(&rt->intermediate_shard);
                        const int participant_id = __builtin_amdgcn_readfirstlane(
                            static_cast<int>(*fast_cb::uniformPtr(&rt->participant_id)));
                        MoEIntermediateShardRowSelection sel{};
                        [[clang::always_inline]] sel = selectMoEIntermediateShardRow(binding, bank, eid_v, participant_id);
                        const bool expect_loc = (local_mask_ptr[eid_v] != 0u);
                        if (sel.disposition == MoEIntermediateShardRowDisposition::Invalid ||
                            (sel.disposition == MoEIntermediateShardRowDisposition::Local) != expect_loc)
                            __builtin_trap();
                    }
                }
                if (routed_tiles > init_routed)
                {
                    if (tid == 0)
                        shared.dyn_tile = atomicAdd(p5_ctr, 1u);
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const int nxt = __builtin_amdgcn_readfirstlane(static_cast<int>(shared.dyn_tile));
                    if (init_routed + nxt < routed_tiles)
                        rt_tile = init_routed + nxt;
                }
            }
            else if (bid - 1 < routed_tiles)
            {
                rt_tile = bid - 1;
            }
            int buf_sel = 0;
            int prev_cnt = 0;
#pragma unroll 1
            while (rt_tile >= 0)
            {
                const int u = (fr_blocks == 5) ? (rt_tile / 5) : (rt_tile / fr_blocks);
                const int blk = rt_tile - u * fr_blocks;
                const int col_base = blk << 5;
                const int eid = __builtin_amdgcn_readfirstlane(static_cast<int>(lds_act_eid[u]));
                const int count = __builtin_amdgcn_readfirstlane(static_cast<int>(lds_act_cnt[u]));
                const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);

                if constexpr (kUseDBuf)
                {
                    int src_rows[8]{};
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                    {
                        if (r < count)
                        {
                            const int sl = __builtin_amdgcn_readfirstlane(static_cast<int>(lds_act_slots[u * 8 + r]));
                            src_rows[r] = sl / kTopK;
                        }
                    }
                    float *cur_fold = (count <= 4) ? (p5_fold + buf_sel * 4096) : p5_fold;
                    const bool need_pre_bar = (prev_cnt > 4) || (count > 4 && prev_cnt > 0);
                    fusedGateUpCompact8OneBar<RoutedGuCB, 8>(
                        ed.gate, ed.up, inv.routed_gate_k_partitions, col_base, Fr,
                        count, src_rows, p5_mixed_q8, p5_mixed_meta,
                        decoder, iq3_lds, iq2_lds, cur_fold, need_pre_bar,
                        [&]() __attribute__((always_inline)) {
                            if (routed_tiles > init_routed && tid == 0)
                                shared.dyn_tile_pair[buf_sel] = atomicAdd(p5_ctr, 1u);
                        },
                        [&](int lane_r, int cl, float gv, float uv) __attribute__((always_inline)) {
                            const float sw = rocm::decode_equivalent::swigluValue(gv, uv);
                            const int sl = static_cast<int>(lds_act_slots[u * 8 + lane_r]);
                            const std::size_t elem_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(Fr) + col_base + cl;
                            const std::size_t blk_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(fr_blocks) + blk;
                            quantizeBlock32MoE1024(sw, routed_q8, routed_meta, elem_off, blk_off);
                        });
                    if (routed_tiles <= init_routed)
                    {
                        rt_tile = -1;
                    }
                    else
                    {
                        const int nxt = __builtin_amdgcn_readfirstlane(static_cast<int>(shared.dyn_tile_pair[buf_sel]));
                        prev_cnt = count;
                        buf_sel ^= 1;
                        rt_tile = (init_routed + nxt < routed_tiles) ? (init_routed + nxt) : -1;
                    }
                }
                else
                {
#pragma unroll 1
                    for (int r0 = 0; r0 < count; r0 += kP5RMax)
                    {
                        const int rc = (count - r0 < kP5RMax) ? (count - r0) : kP5RMax;
                        int src_rows[kP5RMax]{};
#pragma unroll
                        for (int r = 0; r < kP5RMax; ++r)
                        {
                            if (r < rc)
                            {
                                const int sl = __builtin_amdgcn_readfirstlane(static_cast<int>(lds_act_slots[u * 8 + r0 + r]));
                                src_rows[r] = sl / kTopK;
                            }
                        }
                        if constexpr (RoutedGuCB == kMixedIQ2S_IQ2XXS)
                        {
                            fusedGateUpMixedIQ2Compact8OneBar<kP5RMax>(
                                ed.gate, ed.up, inv.routed_gate_k_partitions, col_base, Fr,
                                rc, src_rows, p5_mixed_q8, p5_mixed_meta,
                                decoder, iq2_lds, p5_fold,
                                [&](int lane_r, int cl, float gv, float uv) __attribute__((always_inline)) {
                                    const float sw = rocm::decode_equivalent::swigluValue(gv, uv);
                                    const int sl = static_cast<int>(lds_act_slots[u * 8 + r0 + lane_r]);
                                    const std::size_t elem_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(Fr) + col_base + cl;
                                    const std::size_t blk_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(fr_blocks) + blk;
                                    quantizeBlock32MoE1024(sw, routed_q8, routed_meta, elem_off, blk_off);
                                });
                        }
                        else
                        {
                            fusedGateUpCompact8OneBar<RoutedGuCB, kP5RMax>(
                                ed.gate, ed.up, inv.routed_gate_k_partitions, col_base, Fr,
                                rc, src_rows, p5_mixed_q8, p5_mixed_meta,
                                decoder, iq3_lds, iq2_lds, p5_fold, false,
                                []() __attribute__((always_inline)) {},
                                [&](int lane_r, int cl, float gv, float uv) __attribute__((always_inline)) {
                                    const float sw = rocm::decode_equivalent::swigluValue(gv, uv);
                                    const int sl = static_cast<int>(lds_act_slots[u * 8 + r0 + lane_r]);
                                    const std::size_t elem_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(Fr) + col_base + cl;
                                    const std::size_t blk_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(fr_blocks) + blk;
                                    quantizeBlock32MoE1024(sw, routed_q8, routed_meta, elem_off, blk_off);
                                });
                        }
                        if (r0 + kP5RMax < count)
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                    if (routed_tiles <= init_routed)
                    {
                        rt_tile = -1;
                    }
                    else
                    {
                        const int nxt = claimNextTile1024<1u>(p5_ctr, routed_tiles - init_routed, shared.dyn_tile);
                        rt_tile = (nxt >= 0) ? (init_routed + nxt) : -1;
                    }
                }
            }
            }
        }
        // Invalidate scalar K$ (`s_dcache_inv`) at Bar5 when Phase 6 `runDirectDownLoopCompact8`
        // (`RoutedDnCB == 7 || 19`) or `tryDirectDownScalarK2560<26>` issues `s_load` on `routed_q8`/`shared_q8`.
        constexpr bool kP6UsesScalarK =
            (RoutedDnCB == 7 || RoutedDnCB == 19 || RoutedDnCB == 26 || ShDnCB == 19 || ShDnCB == 26);
        gridBarrier1024<kP6UsesScalarK>(sc.hc.bar, kGrid, barrier_phase, true);

        // =====================================================================
        // Phase 6: 4-Wave Sub-CTA Zero-Atomic Heavy-Alone Static Pairing (`<= 1920`
        //          tiles) || Dynamic Wave-Stealing (`> 1920` tiles) Wave64 Direct Down!
        // =====================================================================
        {
            const float *slot_wt = fast_cb::uniformPtr(sc.slotWeight());
            const std::int8_t *routed_q8 = fast_cb::uniformPtr(sc.routedQ8());
            const float2 *routed_meta = fast_cb::uniformPtr(sc.routedMeta());
            float *shared_raw = sc.sharedRaw();

            constexpr int kP6Waves = 16;
            constexpr int kHTiles = 40;
            constexpr std::size_t kP6WaveLdsBytes = 2688u; // 16 * 2688 = 43,008 < 58,368 (preserves lds_act_*!)
            constexpr int kP6ShRMax = (ShDnCB == 19) ? 8 : 4;
            constexpr int kP6RtRMax = (RoutedDnCB == 8 || RoutedDnCB == 13) ? 4 : 8;
            constexpr int kTotalWaves = kGrid * kP6Waves; // 960
            const std::uint32_t *lds_q2_lut = nullptr;
            if constexpr (ShDnCB == 26 || RoutedDnCB == 26)
            {
                constexpr std::size_t kQ2LutOff = kP6Waves * kP6WaveLdsBytes; // 43,008 B
                static_assert(kQ2LutOff + 256u * sizeof(std::uint32_t) <= kActDirOff,
                              "Compact8 P6 Q2_0 1 KB LDS LUT must fit before lds_act_*");
                auto *q2l = reinterpret_cast<std::uint32_t *>(shared.u.raw + kQ2LutOff);
                if (tid < 256)
                {
                    const std::uint32_t bv = static_cast<std::uint32_t>(tid);
                    const std::uint32_t u =
                        (bv & 0x03u) | ((bv & 0x0Cu) << 6u) | ((bv & 0x30u) << 12u) | ((bv & 0xC0u) << 18u);
                    q2l[tid] = (u + 0x7F7F7F7Fu) ^ 0x80808080u;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                lds_q2_lut = q2l;
            }
            std::uint8_t *my_wave_lds = shared.u.raw + static_cast<std::size_t>(wave) * kP6WaveLdsBytes;
            const int sh_dn_rg = (live + kP6ShRMax - 1) / kP6ShRMax;
            const int sh_dn_tiles = kHTiles * sh_dn_rg;
            const int routed_tiles = n_active * kHTiles;
            const int total_p6_tiles = sh_dn_tiles + routed_tiles;
            // 4-wave Sub-CTA grouping: 4 adjacent waves per CU share routed_q8 in L1D + DRAM
            // row-buffer locality without CTA-Major hot-spot skew (`-5.44 us/L` on Q5_K!).
            const int wave_gid = (wave >> 2) * 240 + bid * 4 + (wave & 3);
            const bool use_static_pair = (total_p6_tiles <= 2 * kTotalWaves);

            auto *p6_route_partials =
                phaseKernargField<Inv, float *, offsetof(Inv, route_partials)>();
            std::uint32_t *p6_ctr = sc.phase6TileCounter();
            auto claimP6 = [&]() __attribute__((always_inline)) -> int {
                unsigned claimed = 0u;
                if (wlane == 0)
                    claimed = atomicAdd(p6_ctr, 1u);
                return kTotalWaves + __builtin_amdgcn_readfirstlane(static_cast<int>(claimed));
            };

            int g_tile = wave_gid;
            if (wave_gid < sh_dn_tiles)
            {
                const int rh = wave_gid / kHTiles;
                const int ht = wave_gid - rh * kHTiles;
                const int col = ht * 64 + wlane;
                const int r0 = rh * kP6ShRMax;
                const int rc = (live - r0 < kP6ShRMax) ? (live - r0) : kP6ShRMax;
                int rows_sh[kP6ShRMax]{};
#pragma unroll
                for (int r = 0; r < kP6ShRMax; ++r)
                    rows_sh[r] = r0 + r;
                directDownCompact8<ShDnCB, kP6ShRMax, true>(
                    inv.shared_down.quantised, col, Fs, rc, rows_sh, shared_q8, shared_meta,
                    wlane, my_wave_lds, decoder,
                    [&](int r, int c, float raw) __attribute__((always_inline)) {
                        const float val = rocm_native_quantised_accumulate_rn(
                            0.0f, rocm_native_quantised_weight_route_rn(1.0f, raw));
                        shared_raw[static_cast<std::size_t>(r0 + r) * 2560u + c] = val;
                    },
                    lds_q2_lut);
                g_tile = use_static_pair ? ((2 * kTotalWaves - 1) - wave_gid) : claimP6();
            }
            bool did_first_rt = (wave_gid < sh_dn_tiles);
#pragma unroll 1
            while (g_tile < total_p6_tiles)
            {
                const int rt_tile = g_tile - sh_dn_tiles;
                const int u = rt_tile / kHTiles;
                const int ht = rt_tile - u * kHTiles;
                const int col = ht * 64 + wlane;
                const int eid = __builtin_amdgcn_readfirstlane(static_cast<int>(lds_act_eid[u]));
                const int count = __builtin_amdgcn_readfirstlane(static_cast<int>(lds_act_cnt[u]));
                const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);

                if constexpr (kP6RtRMax == 8)
                {
                    int slots_k[8]{};
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                    {
                        if (r < count)
                            slots_k[r] = __builtin_amdgcn_readfirstlane(static_cast<int>(lds_act_slots[u * 8 + r]));
                    }
                    directDownCompact8<RoutedDnCB, 8, true>(
                        ed.down, col, Fr, count, slots_k, routed_q8, routed_meta,
                        wlane, my_wave_lds, decoder,
                        [&](int r, int c, float raw) __attribute__((always_inline)) {
                            const int sl = slots_k[r];
                            const float wt = __uint_as_float(__builtin_amdgcn_readfirstlane(
                                scLoad32(slot_wt, static_cast<std::uint32_t>(sl))));
                            p6_route_partials[static_cast<std::size_t>(sl) * 2560u + c] =
                                rocm_native_quantised_weight_route_rn(wt, raw);
                        },
                        lds_q2_lut);
                }
                else
                {
#pragma unroll 1
                    for (int r0 = 0; r0 < count; r0 += kP6RtRMax)
                    {
                        const int rc = (count - r0 < kP6RtRMax) ? (count - r0) : kP6RtRMax;
                        int slots_k[kP6RtRMax]{};
#pragma unroll
                        for (int r = 0; r < kP6RtRMax; ++r)
                        {
                            if (r < rc)
                                slots_k[r] = __builtin_amdgcn_readfirstlane(static_cast<int>(lds_act_slots[u * 8 + r0 + r]));
                        }
                        directDownCompact8<RoutedDnCB, kP6RtRMax, true>(
                            ed.down, col, Fr, rc, slots_k, routed_q8, routed_meta,
                            wlane, my_wave_lds, decoder,
                            [&](int r, int c, float raw) __attribute__((always_inline)) {
                                const int sl = slots_k[r];
                                const float wt = __uint_as_float(__builtin_amdgcn_readfirstlane(
                                    scLoad32(slot_wt, static_cast<std::uint32_t>(sl))));
                                p6_route_partials[static_cast<std::size_t>(sl) * 2560u + c] =
                                    rocm_native_quantised_weight_route_rn(wt, raw);
                            },
                            lds_q2_lut);
                    }
                }
                if (total_p6_tiles <= kTotalWaves)
                    break;
                if (use_static_pair)
                {
                    if (did_first_rt)
                        break;
                    did_first_rt = true;
                    g_tile = (2 * kTotalWaves - 1) - wave_gid;
                }
                else
                {
                    g_tile = claimP6();
                }
            }
        }
        gridBarrier1024<false>(sc.hc.bar, kGrid, barrier_phase, true);

        // =====================================================================
        // Phase 7: Evenly-Balanced 60-CTA RouteFold + SharedGateAdd
        //          (`bid 0..19`: 6 waves, `bid 20..59`: 5 waves -> 120 + 200 = 320 exact tiles;
        //           deferred FP32 Injection moved to Phase 4a; `selectMoEIntermediateShardRow`
        //           hidden in Phase 5 except rare `n_chunks == 80` / `n_active == 0` / `E > 576`!)
        // =====================================================================
        if (__builtin_expect(!selrow_done && wave < 4, 0))
        {
            const auto *g_mask_all = fast_cb::uniformPtr(reinterpret_cast<const std::uint32_t *>(sc.routerLogits()));
            const auto &binding = *fast_cb::uniformPtr(&rt->intermediate_shard);
            const int participant_id = __builtin_amdgcn_readfirstlane(
                static_cast<int>(*fast_cb::uniformPtr(&rt->participant_id)));
            const std::uint8_t *lm_p7 = fast_cb::uniformPtr(bank.local_compute_mask);
            const int eid = bid + ((wave << 6) | wlane) * kGrid;
            if (eid < E)
            {
                const std::uint32_t mw = scLoad32(g_mask_all, static_cast<std::uint32_t>(eid >> 5));
                if ((mw >> (eid & 31)) & 1u)
                {
                    MoEIntermediateShardRowSelection sel{};
                    [[clang::always_inline]] sel = selectMoEIntermediateShardRow(binding, bank, eid, participant_id);
                    const bool expect_loc = (lm_p7[eid] != 0u);
                    if (sel.disposition == MoEIntermediateShardRowDisposition::Invalid ||
                        (sel.disposition == MoEIntermediateShardRowDisposition::Local) != expect_loc)
                        __builtin_trap();
                }
            }
        }
        {
            const int my_max_w = (bid < 20) ? 6 : 5;
            if (wave < my_max_w)
            {
                const int w_gid = (bid < 20) ? (bid * 6 + wave) : (120 + (bid - 20) * 5 + wave);
                if (w_gid < cap * 40)
                {
                    auto *p7_routed_out = phaseKernargField<Inv, float *, offsetof(Inv, routed_out)>();
                    auto *p7_shared_out = phaseKernargField<Inv, float *, offsetof(Inv, shared_output)>();
                    auto *p7_combined_out = phaseKernargField<Inv, float *, offsetof(Inv, combined_out)>();
                    const int row = static_cast<int>((static_cast<unsigned>(w_gid) * 1639u) >> 16u);
                    const int col = (w_gid - row * 40) * 64 + wlane;
                    const int idx = row * 2560 + col;
                    if (row < live)
                    {
                        const std::uint8_t *slot_loc = fast_cb::uniformPtr(sc.slotIsLocal());
                        const float *shared_gate_vals = fast_cb::uniformPtr(sc.sharedGateVals());
                        const float *shared_raw = fast_cb::uniformPtr(sc.sharedRaw());
                        const int slot_base = row * kTopK;
                        const float sh_raw_v = __uint_as_float(fast_cb::loadG32<false>(shared_raw + idx));
                        const float sh_gate_v = __uint_as_float(__builtin_amdgcn_readfirstlane(
                            scLoad32(shared_gate_vals, static_cast<std::uint32_t>(row))));
                        std::uint32_t loc_mask = 0u;
#pragma unroll
                        for (int route = 0; route < kTopK; ++route)
                        {
                            if (__builtin_amdgcn_readfirstlane(
                                    scLoad8(slot_loc, static_cast<std::uint32_t>(slot_base + route))) != 0u)
                                loc_mask |= (1u << static_cast<unsigned>(route));
                        }
                        const float *p7_route_partials =
                            phaseKernargField<Inv, float *, offsetof(Inv, route_partials)>();
                        const float *rp_base = p7_route_partials +
                            static_cast<std::size_t>(slot_base) * 2560u + static_cast<std::size_t>(col);
                        float c0, c1, c2, c3, c4, c5, c6, c7, c8, c9;
                        if (__builtin_expect(loc_mask == 0x3FFu, 1))
                        {
                            c0 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 0u * 2560u));
                            c1 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 1u * 2560u));
                            c2 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 2u * 2560u));
                            c3 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 3u * 2560u));
                            c4 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 4u * 2560u));
                            c5 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 5u * 2560u));
                            c6 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 6u * 2560u));
                            c7 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 7u * 2560u));
                            c8 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 8u * 2560u));
                            c9 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 9u * 2560u));
                        }
                        else
                        {
                            auto loadRoute = [&](int rt_i) __attribute__((always_inline)) -> float {
                                return ((loc_mask >> static_cast<unsigned>(rt_i)) & 1u)
                                    ? __uint_as_float(fast_cb::loadG32<false>(rp_base + static_cast<std::size_t>(rt_i) * 2560u))
                                    : 0.0f;
                            };
                            c0 = loadRoute(0); c1 = loadRoute(1); c2 = loadRoute(2); c3 = loadRoute(3);
                            c4 = loadRoute(4); c5 = loadRoute(5); c6 = loadRoute(6); c7 = loadRoute(7);
                            c8 = loadRoute(8); c9 = loadRoute(9);
                        }
                        asm volatile("" : "+v"(c0), "+v"(c1), "+v"(c2), "+v"(c3),
                                          "+v"(c4), "+v"(c5), "+v"(c6), "+v"(c7),
                                          "+v"(c8), "+v"(c9));
                        float routed = rocm_native_quantised_accumulate_rn(0.0f, c0);
                        routed = rocm_native_quantised_accumulate_rn(routed, c1);
                        routed = rocm_native_quantised_accumulate_rn(routed, c2);
                        routed = rocm_native_quantised_accumulate_rn(routed, c3);
                        routed = rocm_native_quantised_accumulate_rn(routed, c4);
                        routed = rocm_native_quantised_accumulate_rn(routed, c5);
                        routed = rocm_native_quantised_accumulate_rn(routed, c6);
                        routed = rocm_native_quantised_accumulate_rn(routed, c7);
                        routed = rocm_native_quantised_accumulate_rn(routed, c8);
                        routed = rocm_native_quantised_accumulate_rn(routed, c9);
                        const float sh_gated = device_fp32_contract::multiply(sh_gate_v, sh_raw_v);
                        if (p7_routed_out) p7_routed_out[idx] = routed;
                        if (p7_shared_out) p7_shared_out[idx] = sh_gated;
                        p7_combined_out[idx] = device_fp32_contract::add(routed, sh_gated);
                    }
                    else
                    {
                        if (p7_routed_out) p7_routed_out[idx] = 0.0f;
                        if (p7_shared_out) p7_shared_out[idx] = 0.0f;
                        p7_combined_out[idx] = 0.0f;
                    }
                }
            }
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }

} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail

/**
 * @file ROCmGroupedVerifierQSA1024Common.hip.inc
 * @brief Single-launch 1024-thread (60 CTAs = 1 CTA/CU on MI50, 64 KB LDS) persistent
 *        cooperative megakernel bodies for ROCm Grouped MTP Verifier QSA Pre/Post
 *        (and Dense FA MTP0_rope) across M = 1..16 live rows.
 *
 * Key silicon advantages (0-ULP bit-identical to serial M=1, 0B spills on gfx906 & gfx1100):
 *   - QSA Pre:
 *     - Step 0: exact `prepareReplay + snapshotPrior` on CTA 0 (even when live == 0).
 *     - Phases 1..3: `executeVerifierHCPrefix1024Q8<true, false>` (concurrent FP32 & Q8_0
 *       `hc_attn_inject`, 1.00x-HBM2 wave-coalesced HC_Down & HC_Up, 60-CTA barriers).
 *     - Phase 4:
 *       - `M = 1` (`MTP0_rope` 7x/step): 1-shot LDS + `64`-col single-row `slc`-only engine
 *         (`56` tiles <= `60` CUs = ONE single wave!).
 *       - `M = 2..16`: 1-shot 25.6 KB LDS + `1.00x`-HBM2 wave-coalesced `16`-col dual/single-tile
 *         `slc`-only `Wq/Wk/Wv` + staggered 4-team `8`-row `1.00x`-HBM2 `BF16` `qsa_key/query`!
 *     - Phase 5: 60-CU-wide wave64-private (ZERO LDS, ZERO barriers on gfx906!) QK RMSNorm +
 *       RoPE + FP16 KV append + 1024-thread `RetainCandidates`.
 *   - QSA Post:
 *     - Phase 1: 60-CU-balanced `sigmoid(fa_gate) * attn` + `quantizeBlock32Exact`.
 *     - Phase 2: 1-shot LDS + `slc`-only `64`-col (`M=1`) / `16`-col dual-tile (`M=2..16`) `Wo`.
 */
#pragma once

#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierQSA.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifier1024Dense.cuh"
#include "kernels/rocm/common/ROCmKernargField.h"
#include "kernels/qwen4exp/QwenSparseTerminalCounters.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm::grouped_verifier_qsa::detail
{
    using namespace grouped_verifier;

    /** @brief Unified Q/K/V store epilogue (eliminates 3x template code bloat in QSA Phase 4). */
    struct QSAQkvStore1024
    {
        float *primary = nullptr;
        float *fa_gate = nullptr;
        int stride = 0;
        bool split_q_gate = false;
        __device__ __forceinline__ void operator()(int row, int col, float val) const noexcept
        {
            if (__builtin_amdgcn_readfirstlane(static_cast<unsigned>(split_q_gate)))
            {
                const int head = col >> 9;
                const int local = col & 511;
                const std::size_t dst_off =
                    static_cast<std::size_t>(row) * static_cast<std::size_t>(stride) +
                    static_cast<std::size_t>(head) * 256u +
                    static_cast<std::size_t>(local & 255);
                if (local < 256)
                    primary[dst_off] = val;
                else
                    fa_gate[dst_off] = val;
            }
            else
            {
                primary[static_cast<std::size_t>(row) * static_cast<std::size_t>(stride) +
                        static_cast<std::size_t>(col)] = val;
            }
        }
    };

    /** @brief Always-inline checked UINT64 counter add matching QwenSparseWorkCounterRow::metric. */
    __device__ __forceinline__ void addWorkCounterChecked1024(
        std::int32_t *control,
        int words,
        qwen4exp::QwenSparseWorkCounter kind,
        std::uint64_t delta) noexcept
    {
        if (!control && words == 0)
            return;
        if (!control || words != sampling_math::kDeviceGenerationControlCount ||
            (reinterpret_cast<std::uintptr_t>(control) % alignof(std::uint64_t)) != 0u)
        {
            __builtin_trap();
        }
        auto *ptr = reinterpret_cast<unsigned long long *>(control + static_cast<int>(kind));
        const unsigned long long prev = atomicAdd(ptr, static_cast<unsigned long long>(delta));
        if (static_cast<std::uint64_t>(prev) > UINT64_MAX - delta)
            __builtin_trap();
    }

    /** @brief Overlaid 60 KB LDS union for 1024-thread persistent QSA Pre verifier (1 CTA/CU). */
    union VerifierQSA1024Shared
    {
        alignas(16) std::uint8_t raw[kPrefix1024LdsFloats * sizeof(float)]; // 61,440 B
        float prefix[kPrefix1024LdsFloats];
        struct
        {
            float head_buf[8][256]; // 8,192 B (portable !__GFX9__ wave32 path)
            float sg_sq[8][2];      //    64 B
        } norm;
    };
    static_assert(sizeof(VerifierQSA1024Shared) <= 65536u, "VerifierQSA1024Shared must fit in 64 KB LDS");

    /**
     * @brief Per-codebook overlaid LDS union for `groupedVerifierQSAPre1024Kernel`.
     *
     * On GFX9 (`QkvCB in {19, 8}`), expands to the full 64 KB CU LDS (still 1 CTA/CU at 1024 threads)
     * so all 16 Q8_0 activation rows + float scales + Q6_K LUT + 4-row fold fit simultaneously
     * (`40,960 + 5,120 + 1,024 + 16,384 = 63,488 B <= 65,536 B`) and 4-col x 16-row BF16 `qsa_query`
     * reduces in a single barrier (`4 * 16 * 256 * 4 = 65,536 B`). All other codebooks & `!__GFX9__`
     * remain at `61,440 B`.
     */
    template <int QkvCB>
    union VerifierQSA1024PreShared
    {
#if defined(__GFX9__)
        static constexpr std::size_t kFloats =
            (QkvCB == 19 || QkvCB == 8) ? 16384u : kPrefix1024LdsFloats;
#else
        static constexpr std::size_t kFloats = kPrefix1024LdsFloats;
#endif
        alignas(16) std::uint8_t raw[kFloats * sizeof(float)];
        float prefix[kFloats];
        struct
        {
            float head_buf[8][256];
            float sg_sq[8][2];
        } norm;
    };

#if defined(__GFX9__)
    /** @brief Populate the 1 KB `Q6_K` high-2-bit nibble LUT in LDS (`tid < 256`). */
    __device__ __forceinline__ void initQ6KHighBitLut256(std::uint32_t *s_qh_lut, int tid) noexcept
    {
        if (tid < 256)
        {
            const std::uint32_t b = static_cast<std::uint32_t>(tid);
            auto map2 = [](std::uint32_t q) -> std::uint32_t {
                return ((q & 2u) ? 0x00u : 0xE0u) | ((q & 1u) << 4u);
            };
            s_qh_lut[tid] = map2(b & 3u) |
                            (map2((b >> 2u) & 3u) << 8u) |
                            (map2((b >> 4u) & 3u) << 16u) |
                            (map2((b >> 6u) & 3u) << 24u);
        }
    }

#if defined(__HIP_DEVICE_COMPILE__)
    /**
     * @brief Exact 0-ULP 16-row (`live == 16`) `Q8_0` block accumulator reading compact `float`
     *        activation scales (`lds_sc[r * bpr + bk]`) with cross-row LDS ping-pong prefetch.
     */
    __device__ __forceinline__ void accumQ8Row16Exact(
        int bk,
        int bpr,
        const int4 *lds_q8_i4,
        const float *lds_sc,
        const uint4 &w0,
        const uint4 &w1,
        float wsf,
        float &a0, float &a1, float &a2, float &a3,
        float &a4, float &a5, float &a6, float &a7,
        float &a8, float &a9, float &a10, float &a11,
        float &a12, float &a13, float &a14, float &a15) noexcept
    {
        int4 c0 = lds_q8_i4[(0 * bpr + bk) * 2];
        int4 c1 = lds_q8_i4[(0 * bpr + bk) * 2 + 1];
        float cm = lds_sc[0 * bpr + bk];
        int4 n0{}, n1{};
        float nm = 0.0f;
        auto step = [&](int next_r, int4 &nx0, int4 &nx1, float &nm_out,
                        const int4 &x0, const int4 &x1, float m, float &acc) __attribute__((always_inline)) {
            if (next_r < 16)
            {
                nx0 = lds_q8_i4[(next_r * bpr + bk) * 2];
                nx1 = lds_q8_i4[(next_r * bpr + bk) * 2 + 1];
                nm_out = lds_sc[next_r * bpr + bk];
            }
            int dlo = rocm_integer_contract::signedDot4(x0.x, static_cast<int>(w0.x), 0);
            int dhi = rocm_integer_contract::signedDot4(x1.x, static_cast<int>(w1.x), 0);
            dlo = rocm_integer_contract::signedDot4(x0.y, static_cast<int>(w0.y), dlo);
            dhi = rocm_integer_contract::signedDot4(x1.y, static_cast<int>(w1.y), dhi);
            dlo = rocm_integer_contract::signedDot4(x0.z, static_cast<int>(w0.z), dlo);
            dhi = rocm_integer_contract::signedDot4(x1.z, static_cast<int>(w1.z), dhi);
            dlo = rocm_integer_contract::signedDot4(x0.w, static_cast<int>(w0.w), dlo);
            dhi = rocm_integer_contract::signedDot4(x1.w, static_cast<int>(w1.w), dhi);
            acc = device_fp32_contract::add(
                acc, device_native_quantised_contract::singleScaleBlock(dlo + dhi, wsf, m));
        };
        step(1, n0, n1, nm, c0, c1, cm, a0);   step(2, c0, c1, cm, n0, n1, nm, a1);
        step(3, n0, n1, nm, c0, c1, cm, a2);   step(4, c0, c1, cm, n0, n1, nm, a3);
        step(5, n0, n1, nm, c0, c1, cm, a4);   step(6, c0, c1, cm, n0, n1, nm, a5);
        step(7, n0, n1, nm, c0, c1, cm, a6);   step(8, c0, c1, cm, n0, n1, nm, a7);
        step(9, n0, n1, nm, c0, c1, cm, a8);   step(10, c0, c1, cm, n0, n1, nm, a9);
        step(11, n0, n1, nm, c0, c1, cm, a10); step(12, c0, c1, cm, n0, n1, nm, a11);
        step(13, n0, n1, nm, c0, c1, cm, a12); step(14, c0, c1, cm, n0, n1, nm, a13);
        step(15, n0, n1, nm, c0, c1, cm, a14); step(16, c0, c1, cm, n0, n1, nm, a15);
    }

    /** @brief Exact 0-ULP variable `live <= 16` `Q8_0` block accumulator (register-safe scalar refs). */
    __device__ __forceinline__ void accumQ8RowN16Exact(
        int bk,
        int bpr,
        int live,
        const int4 *lds_q8_i4,
        const float *lds_sc,
        const uint4 &w0,
        const uint4 &w1,
        float wsf,
        float &a0, float &a1, float &a2, float &a3,
        float &a4, float &a5, float &a6, float &a7,
        float &a8, float &a9, float &a10, float &a11,
        float &a12, float &a13, float &a14, float &a15) noexcept
    {
        auto doR = [&](int r, float &acc) __attribute__((always_inline)) {
            if (r >= live)
                return;
            const int idx = r * bpr + bk;
            const int4 x0 = lds_q8_i4[idx * 2];
            const int4 x1 = lds_q8_i4[idx * 2 + 1];
            int dlo = rocm_integer_contract::signedDot4(x0.x, static_cast<int>(w0.x), 0);
            int dhi = rocm_integer_contract::signedDot4(x1.x, static_cast<int>(w1.x), 0);
            dlo = rocm_integer_contract::signedDot4(x0.y, static_cast<int>(w0.y), dlo);
            dhi = rocm_integer_contract::signedDot4(x1.y, static_cast<int>(w1.y), dhi);
            dlo = rocm_integer_contract::signedDot4(x0.z, static_cast<int>(w0.z), dlo);
            dhi = rocm_integer_contract::signedDot4(x1.z, static_cast<int>(w1.z), dhi);
            dlo = rocm_integer_contract::signedDot4(x0.w, static_cast<int>(w0.w), dlo);
            dhi = rocm_integer_contract::signedDot4(x1.w, static_cast<int>(w1.w), dhi);
            acc = device_fp32_contract::add(
                acc, device_native_quantised_contract::singleScaleBlock(dlo + dhi, wsf, lds_sc[idx]));
        };
        doR(0, a0);   doR(1, a1);   doR(2, a2);   doR(3, a3);
        doR(4, a4);   doR(5, a5);   doR(6, a6);   doR(7, a7);
        doR(8, a8);   doR(9, a9);   doR(10, a10); doR(11, a11);
        doR(12, a12); doR(13, a13); doR(14, a14); doR(15, a15);
    }

    /**
     * @brief Exact 0-ULP 16-row (`live == 16`) `Q6_K` dual-scale block accumulator reading compact
     *        `float` activation scales (`lds_sc[r * bpr + bk]`) with cross-row LDS ping-pong prefetch.
     */
    template <bool kPingPong = true>
    __device__ __forceinline__ void accumQ6KRow16Exact(
        int bk,
        int bpr,
        const int4 *lds_q8_i4,
        const float *lds_sc,
        std::int32_t w0, std::int32_t w1, std::int32_t w2, std::int32_t w3,
        std::int32_t w4, std::int32_t w5, std::int32_t w6, std::int32_t w7,
        float s_lo,
        float s_hi,
        float &a0, float &a1, float &a2, float &a3,
        float &a4, float &a5, float &a6, float &a7,
        float &a8, float &a9, float &a10, float &a11,
        float &a12, float &a13, float &a14, float &a15) noexcept
    {
        if constexpr (!kPingPong)
        {
            auto step1 = [&](int r, float &acc) __attribute__((always_inline)) {
                const int idx = r * bpr + bk;
                const int4 x0 = lds_q8_i4[idx * 2];
                const int4 x1 = lds_q8_i4[idx * 2 + 1];
                const float m = lds_sc[idx];
                int dlo = rocm_integer_contract::signedDot4(x0.x, w0, 0);
                int dhi = rocm_integer_contract::signedDot4(x1.x, w4, 0);
                dlo = rocm_integer_contract::signedDot4(x0.y, w1, dlo);
                dhi = rocm_integer_contract::signedDot4(x1.y, w5, dhi);
                dlo = rocm_integer_contract::signedDot4(x0.z, w2, dlo);
                dhi = rocm_integer_contract::signedDot4(x1.z, w6, dhi);
                dlo = rocm_integer_contract::signedDot4(x0.w, w3, dlo);
                dhi = rocm_integer_contract::signedDot4(x1.w, w7, dhi);
                acc = device_fp32_contract::add(
                    acc, device_native_quantised_contract::dualScaleBlock(dlo, dhi, s_lo, s_hi, m));
                __builtin_amdgcn_sched_barrier(0);
            };
            step1(0, a0);   step1(1, a1);   step1(2, a2);   step1(3, a3);
            step1(4, a4);   step1(5, a5);   step1(6, a6);   step1(7, a7);
            step1(8, a8);   step1(9, a9);   step1(10, a10); step1(11, a11);
            step1(12, a12); step1(13, a13); step1(14, a14); step1(15, a15);
            return;
        }
        int4 c0 = lds_q8_i4[(0 * bpr + bk) * 2];
        int4 c1 = lds_q8_i4[(0 * bpr + bk) * 2 + 1];
        float cm = lds_sc[0 * bpr + bk];
        int4 n0{}, n1{};
        float nm = 0.0f;
        auto step = [&](int next_r, int4 &nx0, int4 &nx1, float &nm_out,
                        const int4 &x0, const int4 &x1, float m, float &acc) __attribute__((always_inline)) {
            if (next_r < 16)
            {
                nx0 = lds_q8_i4[(next_r * bpr + bk) * 2];
                nx1 = lds_q8_i4[(next_r * bpr + bk) * 2 + 1];
                nm_out = lds_sc[next_r * bpr + bk];
            }
            int dlo = rocm_integer_contract::signedDot4(x0.x, w0, 0);
            int dhi = rocm_integer_contract::signedDot4(x1.x, w4, 0);
            dlo = rocm_integer_contract::signedDot4(x0.y, w1, dlo);
            dhi = rocm_integer_contract::signedDot4(x1.y, w5, dhi);
            dlo = rocm_integer_contract::signedDot4(x0.z, w2, dlo);
            dhi = rocm_integer_contract::signedDot4(x1.z, w6, dhi);
            dlo = rocm_integer_contract::signedDot4(x0.w, w3, dlo);
            dhi = rocm_integer_contract::signedDot4(x1.w, w7, dhi);
            acc = device_fp32_contract::add(
                acc, device_native_quantised_contract::dualScaleBlock(dlo, dhi, s_lo, s_hi, m));
        };
        step(1, n0, n1, nm, c0, c1, cm, a0);   step(2, c0, c1, cm, n0, n1, nm, a1);
        step(3, n0, n1, nm, c0, c1, cm, a2);   step(4, c0, c1, cm, n0, n1, nm, a3);
        step(5, n0, n1, nm, c0, c1, cm, a4);   step(6, c0, c1, cm, n0, n1, nm, a5);
        step(7, n0, n1, nm, c0, c1, cm, a6);   step(8, c0, c1, cm, n0, n1, nm, a7);
        step(9, n0, n1, nm, c0, c1, cm, a8);   step(10, c0, c1, cm, n0, n1, nm, a9);
        step(11, n0, n1, nm, c0, c1, cm, a10); step(12, c0, c1, cm, n0, n1, nm, a11);
        step(13, n0, n1, nm, c0, c1, cm, a12); step(14, c0, c1, cm, n0, n1, nm, a13);
        step(15, n0, n1, nm, c0, c1, cm, a14); step(16, c0, c1, cm, n0, n1, nm, a15);
    }

    /** @brief Exact 0-ULP variable `live <= 16` `Q6_K` dual-scale block accumulator. */
    __device__ __forceinline__ void accumQ6KRowN16Exact(
        int bk,
        int bpr,
        int live,
        const int4 *lds_q8_i4,
        const float *lds_sc,
        std::int32_t w0, std::int32_t w1, std::int32_t w2, std::int32_t w3,
        std::int32_t w4, std::int32_t w5, std::int32_t w6, std::int32_t w7,
        float s_lo,
        float s_hi,
        float &a0, float &a1, float &a2, float &a3,
        float &a4, float &a5, float &a6, float &a7,
        float &a8, float &a9, float &a10, float &a11,
        float &a12, float &a13, float &a14, float &a15) noexcept
    {
        auto doR = [&](int r, float &acc) __attribute__((always_inline)) {
            if (r >= live)
                return;
            const int idx = r * bpr + bk;
            const int4 x0 = lds_q8_i4[idx * 2];
            const int4 x1 = lds_q8_i4[idx * 2 + 1];
            int dlo = rocm_integer_contract::signedDot4(x0.x, w0, 0);
            int dhi = rocm_integer_contract::signedDot4(x1.x, w4, 0);
            dlo = rocm_integer_contract::signedDot4(x0.y, w1, dlo);
            dhi = rocm_integer_contract::signedDot4(x1.y, w5, dhi);
            dlo = rocm_integer_contract::signedDot4(x0.z, w2, dlo);
            dhi = rocm_integer_contract::signedDot4(x1.z, w6, dhi);
            dlo = rocm_integer_contract::signedDot4(x0.w, w3, dlo);
            dhi = rocm_integer_contract::signedDot4(x1.w, w7, dhi);
            acc = device_fp32_contract::add(
                acc, device_native_quantised_contract::dualScaleBlock(dlo, dhi, s_lo, s_hi, lds_sc[idx]));
        };
        doR(0, a0);   doR(1, a1);   doR(2, a2);   doR(3, a3);
        doR(4, a4);   doR(5, a5);   doR(6, a6);   doR(7, a7);
        doR(8, a8);   doR(9, a9);   doR(10, a10); doR(11, a11);
        doR(12, a12); doR(13, a13); doR(14, a14); doR(15, a15);
    }

    /**
     * @brief Exact 0-ULP 1024-thread (4 x 256-lane teams x 4 rows/team = 16 rows) `1.00x`-HBM2
     *        BF16 projection for QSA indexer `qsa_key` (`kAllow5Cols=true`, `num_cols in {4,5}`,
     *        2-half 40 KB reduction) and `qsa_query` (`kAllow5Cols=false`, `num_cols=4`,
     *        single-barrier 64 KB reduction), `H = 2560`, `live_rows <= 16`.
     *
     * Matches `floatingProj4Cols8RowsBF161024` bit-for-bit across `k_step = 0..9` and the
     * 256-lane binary reduction tree.
     */
    template <bool kAllow5Cols>
    __device__ __forceinline__ void floatingProjCols16RowsBF16(
        const void *floating_weights,
        int N_in,
        int col_base,
        int live_rows,
        const float *input,
        float *output,
        float *lds_red,
        float *retain_output = nullptr,
        int num_cols = 4) noexcept
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int team4 = __builtin_amdgcn_readfirstlane(tid >> 8); // 0..3
        const int t256 = tid & 255;                                 // 0..255
        const int N = __builtin_amdgcn_readfirstlane(N_in);
        const auto *w_all = fast_cb::uniformPtr(static_cast<const std::uint16_t *>(floating_weights));
        const auto w_rsrc = fast_cb::makeSlcBufferRsrc(w_all);
        const auto x_rsrc = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(input));
        const std::uint32_t w_base_b =
            (static_cast<std::uint32_t>(col_base) * 2560u + static_cast<std::uint32_t>(t256)) * 2u;
        const std::uint32_t t256_b = static_cast<std::uint32_t>(t256) * 4u;
        const int my_r0 = team4 * 2;
        const int my_r1 = my_r0 + 1;
        const int my_r2 = 8 + my_r0;
        const int my_r3 = 8 + my_r1;
        const bool has_r0 = (my_r0 < live_rows);
        const bool has_r1 = (my_r1 < live_rows);
        const bool has_r2 = (my_r2 < live_rows);
        const bool has_r3 = (my_r3 < live_rows);
        const bool has4 = kAllow5Cols && (num_cols >= 5);
        const std::uint32_t xr0_b = static_cast<std::uint32_t>(has_r0 ? my_r0 : 0) * (2560u * 4u);
        const std::uint32_t xr1_b = static_cast<std::uint32_t>(has_r1 ? my_r1 : 0) * (2560u * 4u);
        const std::uint32_t xr2_b = static_cast<std::uint32_t>(has_r2 ? my_r2 : 0) * (2560u * 4u);
        const std::uint32_t xr3_b = static_cast<std::uint32_t>(has_r3 ? my_r3 : 0) * (2560u * 4u);

        float p0_0 = 0.0f, p1_0 = 0.0f, p2_0 = 0.0f, p3_0 = 0.0f, p4_0 = 0.0f;
        float p0_1 = 0.0f, p1_1 = 0.0f, p2_1 = 0.0f, p3_1 = 0.0f, p4_1 = 0.0f;
        float p0_2 = 0.0f, p1_2 = 0.0f, p2_2 = 0.0f, p3_2 = 0.0f, p4_2 = 0.0f;
        float p0_3 = 0.0f, p1_3 = 0.0f, p2_3 = 0.0f, p3_3 = 0.0f, p4_3 = 0.0f;

        if (has_r0)
        {
            auto ldX = [&](std::uint32_t row_b, std::uint32_t koff_b) __attribute__((always_inline)) -> float {
                return __uint_as_float(static_cast<std::uint32_t>(
                    __builtin_amdgcn_raw_buffer_load_b32(
                        x_rsrc, static_cast<int>(t256_b), static_cast<int>(row_b + koff_b), 0)));
            };
            auto ldStep = [&](int k_step,
                              std::uint16_t &u0, std::uint16_t &u1, std::uint16_t &u2,
                              std::uint16_t &u3, std::uint16_t &u4,
                              float &x0, float &x1, float &x2, float &x3) __attribute__((always_inline)) {
                const std::uint32_t koff = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(k_step)) * 256u;
                const std::uint32_t kb_off = w_base_b + koff * 2u;
                auto ldW = [&](std::uint32_t off) __attribute__((always_inline)) -> std::uint16_t {
                    if constexpr (kAllow5Cols)
                        return fast_cb::loadBufL1D16(w_rsrc, off);
                    else
                        return fast_cb::loadBufSlc16(w_rsrc, off);
                };
                u0 = ldW(kb_off + 0u * 5120u);
                u1 = ldW(kb_off + 1u * 5120u);
                u2 = ldW(kb_off + 2u * 5120u);
                u3 = ldW(kb_off + 3u * 5120u);
                if constexpr (kAllow5Cols)
                    u4 = has4 ? ldW(kb_off + 4u * 5120u) : 0u;
                const std::uint32_t koff_b = koff * 4u;
                x0 = ldX(xr0_b, koff_b);
                x1 = has_r1 ? ldX(xr1_b, koff_b) : 0.0f;
                x2 = has_r2 ? ldX(xr2_b, koff_b) : 0.0f;
                x3 = has_r3 ? ldX(xr3_b, koff_b) : 0.0f;
            };
            auto csStep = [&](std::uint16_t u0, std::uint16_t u1, std::uint16_t u2,
                              std::uint16_t u3, std::uint16_t u4,
                              float x0, float x1, float x2, float x3) __attribute__((always_inline)) {
                const float w0 = __uint_as_float(static_cast<std::uint32_t>(u0) << 16u);
                const float w1 = __uint_as_float(static_cast<std::uint32_t>(u1) << 16u);
                const float w2 = __uint_as_float(static_cast<std::uint32_t>(u2) << 16u);
                const float w3 = __uint_as_float(static_cast<std::uint32_t>(u3) << 16u);
                const float w4 = kAllow5Cols ? __uint_as_float(static_cast<std::uint32_t>(u4) << 16u) : 0.0f;
                p0_0 += x0 * w0; p1_0 += x0 * w1; p2_0 += x0 * w2; p3_0 += x0 * w3;
                if constexpr (kAllow5Cols) { if (has4) p4_0 += x0 * w4; }
                if (has_r1)
                {
                    p0_1 += x1 * w0; p1_1 += x1 * w1; p2_1 += x1 * w2; p3_1 += x1 * w3;
                    if constexpr (kAllow5Cols) { if (has4) p4_1 += x1 * w4; }
                }
                if (has_r2)
                {
                    p0_2 += x2 * w0; p1_2 += x2 * w1; p2_2 += x2 * w2; p3_2 += x2 * w3;
                    if constexpr (kAllow5Cols) { if (has4) p4_2 += x2 * w4; }
                }
                if (has_r3)
                {
                    p0_3 += x3 * w0; p1_3 += x3 * w1; p2_3 += x3 * w2; p3_3 += x3 * w3;
                    if constexpr (kAllow5Cols) { if (has4) p4_3 += x3 * w4; }
                }
            };
            std::uint16_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u, a4 = 0u;
            std::uint16_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u, b4 = 0u;
            float xa0 = 0.0f, xa1 = 0.0f, xa2 = 0.0f, xa3 = 0.0f;
            float xb0 = 0.0f, xb1 = 0.0f, xb2 = 0.0f, xb3 = 0.0f;
            ldStep(0, a0, a1, a2, a3, a4, xa0, xa1, xa2, xa3);
            ldStep(1, b0, b1, b2, b3, b4, xb0, xb1, xb2, xb3);
#pragma unroll 1
            for (int k_step = 0; k_step < 8; k_step += 2)
            {
                csStep(a0, a1, a2, a3, a4, xa0, xa1, xa2, xa3);
                ldStep(k_step + 2, a0, a1, a2, a3, a4, xa0, xa1, xa2, xa3);
                csStep(b0, b1, b2, b3, b4, xb0, xb1, xb2, xb3);
                ldStep(k_step + 3, b0, b1, b2, b3, b4, xb0, xb1, xb2, xb3);
            }
            csStep(a0, a1, a2, a3, a4, xa0, xa1, xa2, xa3);
            csStep(b0, b1, b2, b3, b4, xb0, xb1, xb2, xb3);
        }

        const int slot = tid >> 4; // 0..63
        const int lane = tid & 15; // 0..15
        auto reduceSlot = [&](int slot_idx, int out_c, int out_r) __attribute__((always_inline)) {
            const int b0 = slot_idx * 256 + lane;
            float a0 = ((lds_red[b0 + 0] + lds_red[b0 + 128]) + (lds_red[b0 + 64] + lds_red[b0 + 192])) +
                       ((lds_red[b0 + 32] + lds_red[b0 + 160]) + (lds_red[b0 + 96] + lds_red[b0 + 224]));
            const int b1 = b0 + 16;
            float a1 = ((lds_red[b1 + 0] + lds_red[b1 + 128]) + (lds_red[b1 + 64] + lds_red[b1 + 192])) +
                       ((lds_red[b1 + 32] + lds_red[b1 + 160]) + (lds_red[b1 + 96] + lds_red[b1 + 224]));
            float v = a0 + a1;
#pragma unroll
            for (int stride = 8; stride > 0; stride >>= 1)
                v += __shfl_down(v, stride, 16);
            if (lane == 0)
            {
                const std::size_t out_idx =
                    static_cast<std::size_t>(out_r) * static_cast<std::size_t>(N) +
                    static_cast<std::size_t>(col_base + out_c);
                output[out_idx] = v;
                if (retain_output)
                    retain_output[out_idx] = v;
            }
        };

        if constexpr (!kAllow5Cols)
        {
            if (has_r0)
            {
                lds_red[(0 * 16 + my_r0) * 256 + t256] = p0_0;
                lds_red[(1 * 16 + my_r0) * 256 + t256] = p1_0;
                lds_red[(2 * 16 + my_r0) * 256 + t256] = p2_0;
                lds_red[(3 * 16 + my_r0) * 256 + t256] = p3_0;
                if (has_r1)
                {
                    lds_red[(0 * 16 + my_r1) * 256 + t256] = p0_1;
                    lds_red[(1 * 16 + my_r1) * 256 + t256] = p1_1;
                    lds_red[(2 * 16 + my_r1) * 256 + t256] = p2_1;
                    lds_red[(3 * 16 + my_r1) * 256 + t256] = p3_1;
                }
                if (has_r2)
                {
                    lds_red[(0 * 16 + my_r2) * 256 + t256] = p0_2;
                    lds_red[(1 * 16 + my_r2) * 256 + t256] = p1_2;
                    lds_red[(2 * 16 + my_r2) * 256 + t256] = p2_2;
                    lds_red[(3 * 16 + my_r2) * 256 + t256] = p3_2;
                }
                if (has_r3)
                {
                    lds_red[(0 * 16 + my_r3) * 256 + t256] = p0_3;
                    lds_red[(1 * 16 + my_r3) * 256 + t256] = p1_3;
                    lds_red[(2 * 16 + my_r3) * 256 + t256] = p2_3;
                    lds_red[(3 * 16 + my_r3) * 256 + t256] = p3_3;
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            const int out_c = slot >> 4; // 0..3
            const int out_r = slot & 15; // 0..15
            if (out_r < live_rows)
                reduceSlot(slot, out_c, out_r);
        }
        else
        {
            if (has_r0)
            {
                lds_red[(0 * 8 + my_r0) * 256 + t256] = p0_0;
                lds_red[(1 * 8 + my_r0) * 256 + t256] = p1_0;
                lds_red[(2 * 8 + my_r0) * 256 + t256] = p2_0;
                lds_red[(3 * 8 + my_r0) * 256 + t256] = p3_0;
                if (has4) lds_red[(4 * 8 + my_r0) * 256 + t256] = p4_0;
                if (has_r1)
                {
                    lds_red[(0 * 8 + my_r1) * 256 + t256] = p0_1;
                    lds_red[(1 * 8 + my_r1) * 256 + t256] = p1_1;
                    lds_red[(2 * 8 + my_r1) * 256 + t256] = p2_1;
                    lds_red[(3 * 8 + my_r1) * 256 + t256] = p3_1;
                    if (has4) lds_red[(4 * 8 + my_r1) * 256 + t256] = p4_1;
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (slot < num_cols * 8)
            {
                const int out_c = slot >> 3;
                const int out_r = slot & 7;
                if (out_r < live_rows)
                    reduceSlot(slot, out_c, out_r);
            }
            if (live_rows > 8)
            {
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (has_r2)
                {
                    lds_red[(0 * 8 + my_r0) * 256 + t256] = p0_2;
                    lds_red[(1 * 8 + my_r0) * 256 + t256] = p1_2;
                    lds_red[(2 * 8 + my_r0) * 256 + t256] = p2_2;
                    lds_red[(3 * 8 + my_r0) * 256 + t256] = p3_2;
                    if (has4) lds_red[(4 * 8 + my_r0) * 256 + t256] = p4_2;
                    if (has_r3)
                    {
                        lds_red[(0 * 8 + my_r1) * 256 + t256] = p0_3;
                        lds_red[(1 * 8 + my_r1) * 256 + t256] = p1_3;
                        lds_red[(2 * 8 + my_r1) * 256 + t256] = p2_3;
                        lds_red[(3 * 8 + my_r1) * 256 + t256] = p3_3;
                        if (has4) lds_red[(4 * 8 + my_r1) * 256 + t256] = p4_3;
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (slot < num_cols * 8)
                {
                    const int out_c = slot >> 3;
                    const int out_r = 8 + (slot & 7);
                    if (out_r < live_rows)
                        reduceSlot(slot, out_c, out_r);
                }
            }
        }
    }
#endif // defined(__HIP_DEVICE_COMPILE__)
    /**
     * @brief Zero-LDS, zero-barrier exact 0-ULP 256-dim RMSNorm + optional split-half RoPE
     *        running inside a single wave64 (`lane = tid & 63`).
     */
    __device__ __forceinline__ void qsaNormAndRoPE256Wave64(
        float *head_ptr,
        const float *gamma,
        float eps,
        bool do_rope,
        int pos,
        int rotary_dim,
        float neg_log_theta,
        bool write_fp16_kv,
        void *kv_dst,
        int lane) noexcept
    {
        float4 v = *reinterpret_cast<const float4 *>(head_ptr + lane * 4);
        if (gamma)
        {
            float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
            for (int off = 32; off > 0; off >>= 1)
                sq += __shfl_xor(sq, off);
            const float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + eps);
            const float4 g = *reinterpret_cast<const float4 *>(gamma + lane * 4);
            v.x = v.x * inv_rms * g.x;
            v.y = v.y * inv_rms * g.y;
            v.z = v.z * inv_rms * g.z;
            v.w = v.w * inv_rms * g.w;
        }
        if (do_rope)
        {
            const int half_rotary = rotary_dim >> 1;
            const int half_lanes = half_rotary >> 2;
            const bool in_rot = (lane < 2 * half_lanes);
            const bool is_low = (lane < half_lanes);
            const int partner_lane = in_rot ? (is_low ? (lane + half_lanes) : (lane - half_lanes)) : lane;
            const float4 pv = make_float4(
                __shfl(v.x, partner_lane, 64),
                __shfl(v.y, partner_lane, 64),
                __shfl(v.z, partner_lane, 64),
                __shfl(v.w, partner_lane, 64));
            if (in_rot)
            {
                const int pair_base = (is_low ? lane : (lane - half_lanes)) * 4;
                const float vals[4] = {v.x, v.y, v.z, v.w};
                const float pvals[4] = {pv.x, pv.y, pv.z, pv.w};
                float out[4];
#pragma unroll
                for (int c = 0; c < 4; ++c)
                {
                    const int pair = pair_base + c;
                    const float exponent = (2.0f * static_cast<float>(pair)) / static_cast<float>(rotary_dim);
                    const float angle = static_cast<float>(pos) * expf(neg_log_theta * exponent);
                    const float cv = __cosf(angle);
                    const float sv = __sinf(angle);
                    out[c] = is_low ? (vals[c] * cv - pvals[c] * sv) : (pvals[c] * sv + vals[c] * cv);
                }
                v = make_float4(out[0], out[1], out[2], out[3]);
            }
        }
        *reinterpret_cast<float4 *>(head_ptr + lane * 4) = v;
        if (write_fp16_kv)
        {
            auto *dst_h2 = reinterpret_cast<uint2 *>(kv_dst) + lane;
            *dst_h2 = make_uint2(packHalf2BitsExact(v.x, v.y), packHalf2BitsExact(v.z, v.w));
        }
    }
#else
    /** @brief Portable wave32 (gfx1100) 8-head/CTA exact 0-ULP 256-dim RMSNorm + optional RoPE. */
    __device__ __forceinline__ void qsaNormAndRoPE256Slot(
        bool active,
        float *head_ptr,
        const float *gamma,
        float eps,
        bool do_rope,
        int pos,
        int rotary_dim,
        float neg_log_theta,
        float *lds_head,
        float *lds_sq,
        bool write_fp16_kv,
        void *kv_dst,
        int lane) noexcept
    {
        float4 v{};
        if (active)
        {
            v = *reinterpret_cast<const float4 *>(head_ptr + lane * 4);
            if (gamma)
            {
                float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    sq += __shfl_xor(sq, off, 32);
                if ((lane & 31) == 0)
                    lds_sq[lane >> 5] = sq;
            }
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (active)
        {
            if (gamma)
            {
                const float total_sq = lds_sq[0] + lds_sq[1];
                const float inv_rms = rsqrtf(total_sq * (1.0f / 256.0f) + eps);
                const float4 g = *reinterpret_cast<const float4 *>(gamma + lane * 4);
                v.x = v.x * inv_rms * g.x;
                v.y = v.y * inv_rms * g.y;
                v.z = v.z * inv_rms * g.z;
                v.w = v.w * inv_rms * g.w;
            }
            if (do_rope)
                *reinterpret_cast<float4 *>(lds_head + lane * 4) = v;
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (active)
        {
            if (do_rope)
            {
                const int half_rotary = rotary_dim >> 1;
                const int half_lanes = half_rotary >> 2;
                if (lane < 2 * half_lanes)
                {
                    const bool is_low = (lane < half_lanes);
                    const int partner_lane = is_low ? (lane + half_lanes) : (lane - half_lanes);
                    const float4 pv = *reinterpret_cast<const float4 *>(lds_head + partner_lane * 4);
                    const int pair_base = (is_low ? lane : (lane - half_lanes)) * 4;
                    const float vals[4] = {v.x, v.y, v.z, v.w};
                    const float pvals[4] = {pv.x, pv.y, pv.z, pv.w};
                    float out[4];
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                    {
                        const int pair = pair_base + c;
                        const float exponent = (2.0f * static_cast<float>(pair)) / static_cast<float>(rotary_dim);
                        const float angle = static_cast<float>(pos) * expf(neg_log_theta * exponent);
                        const float cv = __cosf(angle);
                        const float sv = __sinf(angle);
                        out[c] = is_low ? (vals[c] * cv - pvals[c] * sv) : (pvals[c] * sv + vals[c] * cv);
                    }
                    v = make_float4(out[0], out[1], out[2], out[3]);
                }
            }
            *reinterpret_cast<float4 *>(head_ptr + lane * 4) = v;
            if (write_fp16_kv)
            {
                auto *dst_h2 = reinterpret_cast<uint2 *>(kv_dst) + lane;
                *dst_h2 = make_uint2(packHalf2BitsExact(v.x, v.y), packHalf2BitsExact(v.z, v.w));
            }
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
    }
#endif

    /**
     * @brief Single-launch 1024-thread (60 CTAs on MI50) persistent cooperative QSA Pre-Attention
     *        (and Dense FA MTP0_rope) megakernel.
     */
    template <int HcCB, int QkvCB>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierQSAPre1024Kernel(GroupedVerifierQSAPreInvocation inv)
    {
        static_assert(HcCB == 19, "1024-thread fast QSA Pre requires Q8_0 HC prefix");
        static_assert(fast_cb::kHasFastPath<QkvCB>, "1024-thread fast QSA Pre requires fast QKV codebook");

        __shared__ VerifierQSA1024PreShared<QkvCB> shared;
        static_assert(sizeof(shared) <= 65536u, "VerifierQSA1024PreShared must fit in 64 KB LDS");

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int gdim = static_cast<int>(gridDim.x);
        const unsigned grid_size = gridDim.x;

        // =====================================================================
        // Step 0: Exact prepareReplay + snapshotPrior on CTA 0 (runs even for live == 0!)
        // =====================================================================
        if (inv.has_qsa_indexer && bid == 0)
        {
            const int prefix0 = __builtin_amdgcn_readfirstlane(*inv.d_cached_tokens);
            const int ring_head0 = __builtin_amdgcn_readfirstlane(*inv.d_ring_head);
            const int cap0 = __builtin_amdgcn_readfirstlane(inv.kv_token_capacity);
            const int first_pos = inv.position_ids_device ? inv.position_ids_device[0] : inv.first_position;
            if (ring_head0 < 0 || ring_head0 >= cap0 || prefix0 < 0 || prefix0 > cap0 ||
                live < 0 || live > inv.row_capacity ||
                static_cast<long long>(prefix0) + live > cap0 ||
                first_pos < prefix0 ||
                static_cast<long long>(first_pos) + live > 0x7fffffffLL)
            {
                __builtin_trap();
            }
            const int origin = (ring_head0 >= prefix0) ? (ring_head0 - prefix0) : (ring_head0 - prefix0 + cap0);
            if (tid == 0)
                *inv.replay_out = {prefix0, live, first_pos - prefix0};
            if (tid < inv.row_capacity)
            {
                if (tid >= live)
                {
                    inv.row_params_out[tid] = {};
                }
                else
                {
                    if (inv.position_ids_device && inv.position_ids_device[tid] != first_pos + tid)
                        __builtin_trap();
                    inv.row_params_out[tid] = {prefix0 + tid + 1, cap0, first_pos + tid, 0, origin, cap0};
                }
            }
            if (inv.has_snapshot_prior)
            {
                const int prior_rows = live ? (prefix0 % 4) : 0;
                if (tid < 128)
                {
                    for (int r = 0; r < prior_rows; ++r)
                        inv.transaction_prior->partial[r * 128 + tid] = inv.accepted_partial[r * 128 + tid];
                }
                if (tid == 0)
                {
                    inv.transaction_prior->replay = {prefix0, live, first_pos - prefix0};
                    inv.transaction_prior->row_capacity = inv.row_capacity;
                    *inv.prior_traffic = {16u, static_cast<std::uint32_t>(prior_rows * 128 * sizeof(float))};
                    addWorkCounterChecked1024(
                        inv.prior_work_counters.control, inv.prior_work_counters.words,
                        qwen4exp::QwenSparseWorkCounter::PriorHeader, 16u);
                    addWorkCounterChecked1024(
                        inv.prior_work_counters.control, inv.prior_work_counters.words,
                        qwen4exp::QwenSparseWorkCounter::PriorPayload,
                        static_cast<std::uint64_t>(prior_rows) * 128u * sizeof(float));
                }
            }
            if (live == 0 && inv.has_retain_candidates && tid == 0)
            {
                if (inv.retained_copied_bytes)
                    *inv.retained_copied_bytes = 0u;
            }
        }
        if (live == 0)
            return;

        std::size_t tail_off = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(
            inv.scratch, inv.row_capacity, inv.hc.hidden, inv.hc.low_rank, tail_off);
        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
        unsigned barrier_phase = 0u;

        // =====================================================================
        // Phases 1-3: 60x1024 Exact 0-ULP HC Prefix -> mixed_out + mixed_q8/meta
        // =====================================================================
        executeVerifierHCPrefix1024Q8<true, false>(
            inv.hc, hc_sc, live, shared.prefix, barrier_phase);

        // =====================================================================
        // Phase 4: Zero-Duplicate-Quarter-Wave Balanced-Col slc-Only Wq/Wk/Wv (SGPR Act Broadcast!)
        //          + 4-Team 8-Row BF16 qsa_key/query
        // =====================================================================
        const int H = __builtin_amdgcn_readfirstlane(inv.hc.hidden);
        const int q_stride = __builtin_amdgcn_readfirstlane(inv.local_q_heads * 256);
        const int kv_stride = __builtin_amdgcn_readfirstlane(inv.local_kv_heads * 256);
        const int wq_n = __builtin_amdgcn_readfirstlane(inv.wq.n);
        bool p4_wrote = true;
        bool fused_retain_16 = false;
        {
            const bool run_key = inv.has_qsa_indexer;
            const bool run_query =
                inv.has_qsa_indexer && inv.has_query_proj &&
                (!inv.query_ranking_only_guard ||
                 (__builtin_amdgcn_readfirstlane(*inv.d_cached_tokens) + live >
                  qwen4exp::QwenSparseFirstRankingLogicalRow));
            bool handled_fast_m16 = false;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (QkvCB == 19 || QkvCB == 8)
            {
                const bool q6_sb_ok = (QkvCB == 19) ||
                    (fast_cb::hoistUniformPlanes(inv.wq.quantised, 3072u).is_sb != 0u &&
                     fast_cb::hoistUniformPlanes(inv.wq.quantised, 3072u).code_shift == 0u &&
                     fast_cb::hoistUniformPlanes(inv.wk.quantised, 512u).is_sb != 0u &&
                     fast_cb::hoistUniformPlanes(inv.wk.quantised, 512u).code_shift == 0u &&
                     fast_cb::hoistUniformPlanes(inv.wv.quantised, 512u).is_sb != 0u &&
                     fast_cb::hoistUniformPlanes(inv.wv.quantised, 512u).code_shift == 0u);
                const bool can_fast_qsa_m16 =
                    (live >= 2 && live <= 16 && gdim == 60 && H == 2560 &&
                     wq_n == 3072 && kv_stride == 512 &&
                     inv.wq.k_partitions == 16 && inv.wk.k_partitions == 16 && inv.wv.k_partitions == 16 &&
                     q6_sb_ok &&
                     (!run_key || inv.qsa_key.encoding == WeightEncoding::BF16) &&
                     (!run_query || inv.qsa_query.encoding == WeightEncoding::BF16));
                if (__builtin_expect(can_fast_qsa_m16, 1))
                {
                    handled_fast_m16 = true;
                    p4_wrote = true;
                    using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));
                    using u32x2 = std::uint32_t __attribute__((ext_vector_type(2)));
                    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6); // 0..15
                    const int lane = tid & 63;                                 // 0..63
                    auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
                    // 64 KB LDS layout (63,488 B <= 65,536 B):
                    //   [     0 .. 40,960): lds_q8   (16 x 2560 B)
                    //   [40,960 .. 46,080): lds_sc   (16 x 80 float scales; .y sum unused by Q8_0/Q6_K)
                    //   [46,080 .. 47,104): s_qh_lut (256 x uint32 Q6_K high-2-bit LUT)
                    //   [47,104 .. 63,488): lds_fold (4 rows x 16 waves x 64 lanes x 4 B)
                    auto *lds_q8 = reinterpret_cast<std::int8_t *>(lds_raw);
                    auto *lds_sc = reinterpret_cast<float *>(lds_raw + 40960u);
                    auto *s_qh_lut = reinterpret_cast<std::uint32_t *>(lds_raw + 46080u);
                    auto *lds_fold = reinterpret_cast<float *>(lds_raw + 47104u);

                    const bool p1_is_q = (bid < 48);
                    const bool p1_is_k = (!p1_is_q && bid < 56);
                    const int p1_c0 = p1_is_q ? (bid << 6) : (p1_is_k ? ((bid - 48) << 6) : ((bid - 56) << 6));
                    const std::uint32_t p1_n = p1_is_q ? 3072u : 512u;
                    const auto p1_up = fast_cb::hoistUniformPlanes(
                        p1_is_q ? inv.wq.quantised : (p1_is_k ? inv.wk.quantised : inv.wv.quantised), p1_n);
                    const int b0 = wave * 5;
                    const std::uint32_t col_u = static_cast<std::uint32_t>(p1_c0 + lane);
                    const bool odd_col = (col_u & 1u) != 0u;
                    const auto r_wp = fast_cb::makeSlcBufferRsrc(p1_up.payload);
                    const auto r_ws = fast_cb::makeSlcBufferRsrc(p1_up.scales);

                    auto ld8 = [&](int bk, uint4 &w0, uint4 &w1, std::uint32_t &sw) __attribute__((always_inline)) {
                        const std::uint32_t ro = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(bk)) * p1_n;
                        const auto a = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>(col_u << 5u), static_cast<int>(ro << 5u), 2));
                        const auto b = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>((col_u << 5u) | 16u), static_cast<int>(ro << 5u), 2));
                        w0 = make_uint4(a[0], a[1], a[2], a[3]);
                        w1 = make_uint4(b[0], b[1], b[2], b[3]);
                        sw = static_cast<std::uint32_t>(
                            __builtin_amdgcn_raw_buffer_load_b32(r_ws, static_cast<int>((col_u & ~1u) << 1u), static_cast<int>(ro << 1u), 0));
                    };
                    auto ld6 = [&](int bk, uint4 &p0v, uint2 &p1v, std::uint32_t &sw) __attribute__((always_inline)) {
                        const std::uint32_t ro = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(bk)) * p1_n;
                        const auto a = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>(col_u * 24u), static_cast<int>(ro * 24u), 2));
                        const auto b = __builtin_bit_cast(
                            u32x2, __builtin_amdgcn_raw_buffer_load_b64(r_wp, static_cast<int>(col_u * 24u + 16u), static_cast<int>(ro * 24u), 2));
                        p0v = make_uint4(a[0], a[1], a[2], a[3]);
                        p1v = make_uint2(b[0], b[1]);
                        sw = static_cast<std::uint32_t>(
                            __builtin_amdgcn_raw_buffer_load_b32(r_ws, static_cast<int>((col_u & ~1u) << 1u), static_cast<int>(ro << 1u), 2));
                    };

                    // OvlpLd0: stage all <= 16 Q8 rows + compact float scales + Q6_K LUT + prefetch block b0!
                    const int q8_u4 = live * 160;   // <= 2560 uint4s (3 passes x 1024)
                    const int meta_u4 = live * 40;  // <= 640 uint4s (2 float2s each -> 1 uint2 of .x scales)
                    uint4 v0{}, v1{}, v2{}, vm{};
                    const auto *sq = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(hc_sc.mixed_q8));
                    const auto *sm = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(hc_sc.mixed_meta));
                    if (tid < q8_u4) v0 = fast_cb::loadG4<false>(sq + tid);
                    if (tid + 1024 < q8_u4) v1 = fast_cb::loadG4<false>(sq + tid + 1024);
                    if (tid + 2048 < q8_u4) v2 = fast_cb::loadG4<false>(sq + tid + 2048);
                    if (tid < meta_u4) vm = fast_cb::loadG4<false>(sm + tid);

                    uint4 w0A{}, w1A{}, w0B{}, w1B{};
                    uint2 q6p1A{}, q6p1B{};
                    std::uint32_t sA = 0u, sB = 0u;
                    std::uint16_t rdf0 = 0u, rdf1 = 0u;
                    std::uint32_t sb0 = 0u;
                    bool two_sb = false;
                    if constexpr (QkvCB == 8)
                    {
                        initQ6KHighBitLut256(s_qh_lut, tid);
                        sb0 = (static_cast<std::uint32_t>(b0) + p1_up.sb_phase) >> 3u;
                        const std::uint32_t sb1 = (static_cast<std::uint32_t>(b0 + 4) + p1_up.sb_phase) >> 3u;
                        two_sb = (sb1 != sb0);
                        const auto r_wm = fast_cb::makeSlcBufferRsrc(p1_up.mins);
                        rdf0 = fast_cb::loadBufL1D16(r_wm, (sb0 * p1_n + col_u) << 1u);
                        if (two_sb)
                            rdf1 = fast_cb::loadBufL1D16(r_wm, (sb1 * p1_n + col_u) << 1u);
                    }
                    if (tid < q8_u4) reinterpret_cast<uint4 *>(lds_q8)[tid] = v0;
                    if (tid + 1024 < q8_u4) reinterpret_cast<uint4 *>(lds_q8)[tid + 1024] = v1;
                    if (tid + 2048 < q8_u4) reinterpret_cast<uint4 *>(lds_q8)[tid + 2048] = v2;
                    if (tid < meta_u4) reinterpret_cast<uint2 *>(lds_sc)[tid] = make_uint2(vm.x, vm.z);
                    if constexpr (QkvCB == 19)
                        ld8(b0, w0A, w1A, sA);
                    else
                        ld6(b0, w0A, q6p1A, sA);
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_q8);

                    // Pass 1: 60 CTAs x 64/64 FULL LANES = 3,840 cols at 1.00x HBM2 across all <= 16 rows!
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                    float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
                    float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;
                    if constexpr (QkvCB == 19)
                    {
                        auto dsc = [&](std::uint32_t sw) __attribute__((always_inline)) -> float {
                            return __half2float(__ushort_as_half(
                                odd_col ? static_cast<std::uint16_t>(sw >> 16u)
                                        : static_cast<std::uint16_t>(sw & 0xFFFFu)));
                        };
                        if (__builtin_expect(live == 16, 1))
                        {
#pragma unroll 1
                            for (int i = 0; i < 5; ++i)
                            {
                                if (i < 4)
                                    ld8(b0 + i + 1, w0B, w1B, sB);
                                accumQ8Row16Exact(b0 + i, 80, lds_q8_i4, lds_sc, w0A, w1A, dsc(sA),
                                                  a0, a1, a2, a3, a4, a5, a6, a7,
                                                  a8, a9, a10, a11, a12, a13, a14, a15);
                                w0A = w0B; w1A = w1B; sA = sB;
                            }
                        }
                        else
                        {
#pragma unroll 1
                            for (int i = 0; i < 5; ++i)
                            {
                                if (i < 4)
                                    ld8(b0 + i + 1, w0B, w1B, sB);
                                accumQ8RowN16Exact(b0 + i, 80, live, lds_q8_i4, lds_sc, w0A, w1A, dsc(sA),
                                                   a0, a1, a2, a3, a4, a5, a6, a7,
                                                   a8, a9, a10, a11, a12, a13, a14, a15);
                                w0A = w0B; w1A = w1B; sA = sB;
                            }
                        }
                    }
                    else
                    {
                        const float df0 = __half2float(__ushort_as_half(rdf0));
                        const float df1 = two_sb ? __half2float(__ushort_as_half(rdf1)) : df0;
                        auto decode6 = [&](int bk, const uint4 &p0v, const uint2 &p1v, std::uint32_t sw,
                                           std::int32_t &w0, std::int32_t &w1, std::int32_t &w2, std::int32_t &w3,
                                           std::int32_t &w4, std::int32_t &w5, std::int32_t &w6, std::int32_t &w7,
                                           float &s_lo, float &s_hi) __attribute__((always_inline)) {
                            const std::uint16_t cw = odd_col ? static_cast<std::uint16_t>(sw >> 16u)
                                                             : static_cast<std::uint16_t>(sw & 0xFFFFu);
                            w0 = static_cast<std::int32_t>((p0v.x & 0x0F0F0F0Fu) | s_qh_lut[p1v.x & 0xFFu]);
                            w1 = static_cast<std::int32_t>((p0v.y & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 8u) & 0xFFu]);
                            w2 = static_cast<std::int32_t>((p0v.z & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 16u) & 0xFFu]);
                            w3 = static_cast<std::int32_t>((p0v.w & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 24u) & 0xFFu]);
                            w4 = static_cast<std::int32_t>(((p0v.x >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[p1v.y & 0xFFu]);
                            w5 = static_cast<std::int32_t>(((p0v.y >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 8u) & 0xFFu]);
                            w6 = static_cast<std::int32_t>(((p0v.z >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 16u) & 0xFFu]);
                            w7 = static_cast<std::int32_t>(((p0v.w >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 24u) & 0xFFu]);
                            const float df = (((static_cast<std::uint32_t>(bk) + p1_up.sb_phase) >> 3u) == sb0) ? df0 : df1;
                            s_lo = device_fp32_contract::multiply(
                                df, static_cast<float>(::llaminar2::native_quantised_q6_scale::low(cw)));
                            s_hi = device_fp32_contract::multiply(
                                df, static_cast<float>(::llaminar2::native_quantised_q6_scale::high(cw)));
                        };
                        if (__builtin_expect(live == 16, 1))
                        {
                            auto cs6 = [&](int bk, const uint4 &p0v, const uint2 &p1v, std::uint32_t sw) __attribute__((always_inline)) {
                                std::int32_t w0, w1, w2, w3, w4, w5, w6, w7;
                                float s_lo, s_hi;
                                decode6(bk, p0v, p1v, sw, w0, w1, w2, w3, w4, w5, w6, w7, s_lo, s_hi);
                                accumQ6KRow16Exact(bk, 80, lds_q8_i4, lds_sc,
                                                   w0, w1, w2, w3, w4, w5, w6, w7, s_lo, s_hi,
                                                   a0, a1, a2, a3, a4, a5, a6, a7,
                                                   a8, a9, a10, a11, a12, a13, a14, a15);
                            };
#pragma unroll 1
                            for (int i = 0; i < 4; i += 2)
                            {
                                ld6(b0 + i + 1, w0B, q6p1B, sB);
                                cs6(b0 + i, w0A, q6p1A, sA);
                                ld6(b0 + i + 2, w0A, q6p1A, sA);
                                cs6(b0 + i + 1, w0B, q6p1B, sB);
                            }
                            cs6(b0 + 4, w0A, q6p1A, sA);
                        }
                        else
                        {
#pragma unroll 1
                            for (int i = 0; i < 5; ++i)
                            {
                                if (i < 4)
                                    ld6(b0 + i + 1, w0B, q6p1B, sB);
                                std::int32_t w0, w1, w2, w3, w4, w5, w6, w7;
                                float s_lo, s_hi;
                                decode6(b0 + i, w0A, q6p1A, sA, w0, w1, w2, w3, w4, w5, w6, w7, s_lo, s_hi);
                                accumQ6KRowN16Exact(b0 + i, 80, live, lds_q8_i4, lds_sc,
                                                    w0, w1, w2, w3, w4, w5, w6, w7, s_lo, s_hi,
                                                    a0, a1, a2, a3, a4, a5, a6, a7,
                                                    a8, a9, a10, a11, a12, a13, a14, a15);
                                w0A = w0B; q6p1A = q6p1B; sA = sB;
                            }
                        }
                    }

                    // 4-row micro-folds (rb = 0, 4, 8, 12) preserve lds_q8 + lds_sc + s_qh_lut intact for Pass 2!
                    auto fold4 = [&](int rb, float r0v, float r1v, float r2v, float r3v) __attribute__((always_inline)) {
                        if (rb >= live)
                            return;
                        if (rb > 0)
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        float *dst = lds_fold + wave * 64 + lane;
                        dst[0 * 1024] = r0v;
                        if (rb + 1 < live) dst[1 * 1024] = r1v;
                        if (rb + 2 < live) dst[2 * 1024] = r2v;
                        if (rb + 3 < live) dst[3 * 1024] = r3v;
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        const int out_r = rb + wave;
                        if (wave < 4 && out_r < live)
                        {
                            const float *fp = lds_fold + wave * 1024 + lane;
                            float sum = 0.0f;
#pragma unroll
                            for (int pi = 0; pi < 16; pi += 4)
                            {
                                float fv0 = fp[(pi + 0) * 64], fv1 = fp[(pi + 1) * 64];
                                float fv2 = fp[(pi + 2) * 64], fv3 = fp[(pi + 3) * 64];
                                asm volatile("" : "+v"(fv0), "+v"(fv1), "+v"(fv2), "+v"(fv3));
                                sum = device_fp32_contract::add(sum, fv0);
                                sum = device_fp32_contract::add(sum, fv1);
                                sum = device_fp32_contract::add(sum, fv2);
                                sum = device_fp32_contract::add(sum, fv3);
                            }
                            const int col = p1_c0 + lane;
                            if (p1_is_q)
                            {
                                const int head = col >> 9;
                                const int local = col & 511;
                                const std::size_t dst_off =
                                    static_cast<std::size_t>(out_r) * static_cast<std::size_t>(q_stride) +
                                    static_cast<std::size_t>(head) * 256u +
                                    static_cast<std::size_t>(local & 255);
                                if (local < 256)
                                    inv.Q_out[dst_off] = sum;
                                else
                                    inv.fa_gate_out[dst_off] = sum;
                            }
                            else
                            {
                                float *out_p = p1_is_k ? inv.K_out : inv.V_out;
                                out_p[static_cast<std::size_t>(out_r) * 512u + static_cast<std::size_t>(col)] = sum;
                            }
                        }
                    };
                    fold4(0, a0, a1, a2, a3);
                    fold4(4, a4, a5, a6, a7);
                    fold4(8, a8, a9, a10, a11);
                    fold4(12, a12, a13, a14, a15);
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    // Simultaneous 60-CU Pass 2 (`UltraSplit60`, 1.00x HBM2 across all <= 16 rows):
                    //   - CTAs  0..31: Wv[256..511] (8 cols/CTA, 2 rows/lane sharing 1 weight load, 8 KB 1-barrier fold)
                    //   - CTAs 32..59: all 128 BF16 qsa_key cols (16x5 + 12x4) w/ fused retain_output write!
                    fused_retain_16 = run_key && inv.has_retain_candidates;
                    float *ret_out = fused_retain_16 ? inv.retained_raw_key_out : nullptr;
                    if (bid < 32)
                    {
                        const int tc0 = 256 + (bid << 3);
                        const auto up_v = fast_cb::hoistUniformPlanes(inv.wv.quantised, 512u);
                        const int r_lo = lane >> 3; // 0..7
                        const int cl = lane & 7;    // 0..7
                        const int r_hi = r_lo + 8;  // 8..15
                        const bool has_hi = (r_hi < live);
                        if (r_lo < live)
                        {
                            const std::uint32_t vcu = static_cast<std::uint32_t>(tc0 + cl);
                            const bool vodd = (vcu & 1u) != 0u;
                            const auto vrwp = fast_cb::makeSlcBufferRsrc(up_v.payload);
                            const auto vrws = fast_cb::makeSlcBufferRsrc(up_v.scales);
                            float acc_lo = 0.0f;
                            float acc_hi = 0.0f;
                            if constexpr (QkvCB == 19)
                            {
                                auto ld = [&](int bk, uint4 &w0, uint4 &w1, std::uint32_t &sw) __attribute__((always_inline)) {
                                    const std::uint32_t ro = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(bk)) * 512u;
                                    const auto a = __builtin_bit_cast(
                                        u32x4, __builtin_amdgcn_raw_buffer_load_b128(vrwp, static_cast<int>(vcu << 5u), static_cast<int>(ro << 5u), 0));
                                    const auto b = __builtin_bit_cast(
                                        u32x4, __builtin_amdgcn_raw_buffer_load_b128(vrwp, static_cast<int>((vcu << 5u) | 16u), static_cast<int>(ro << 5u), 0));
                                    w0 = make_uint4(a[0], a[1], a[2], a[3]);
                                    w1 = make_uint4(b[0], b[1], b[2], b[3]);
                                    sw = static_cast<std::uint32_t>(
                                        __builtin_amdgcn_raw_buffer_load_b32(vrws, static_cast<int>((vcu & ~1u) << 1u), static_cast<int>(ro << 1u), 0));
                                };
                                auto cs = [&](int bk, const uint4 &w0, const uint4 &w1, std::uint32_t sw) __attribute__((always_inline)) {
                                    const float ws = __half2float(__ushort_as_half(
                                        vodd ? static_cast<std::uint16_t>(sw >> 16u)
                                             : static_cast<std::uint16_t>(sw & 0xFFFFu)));
                                    auto dotRow = [&](int rr, float &acc) __attribute__((always_inline)) {
                                        const int idx = rr * 80 + bk;
                                        const int4 x0 = lds_q8_i4[idx * 2], x1 = lds_q8_i4[idx * 2 + 1];
                                        int d0 = rocm_integer_contract::signedDot4(x0.x, static_cast<int>(w0.x), 0);
                                        int d1 = rocm_integer_contract::signedDot4(x1.x, static_cast<int>(w1.x), 0);
                                        d0 = rocm_integer_contract::signedDot4(x0.y, static_cast<int>(w0.y), d0);
                                        d1 = rocm_integer_contract::signedDot4(x1.y, static_cast<int>(w1.y), d1);
                                        d0 = rocm_integer_contract::signedDot4(x0.z, static_cast<int>(w0.z), d0);
                                        d1 = rocm_integer_contract::signedDot4(x1.z, static_cast<int>(w1.z), d1);
                                        d0 = rocm_integer_contract::signedDot4(x0.w, static_cast<int>(w0.w), d0);
                                        d1 = rocm_integer_contract::signedDot4(x1.w, static_cast<int>(w1.w), d1);
                                        acc = device_fp32_contract::add(
                                            acc, device_native_quantised_contract::singleScaleBlock(d0 + d1, ws, lds_sc[idx]));
                                    };
                                    dotRow(r_lo, acc_lo);
                                    if (has_hi)
                                        dotRow(r_hi, acc_hi);
                                };
                                uint4 wa0{}, wa1{}, wb0{}, wb1{};
                                std::uint32_t sa = 0u, sb = 0u;
                                ld(b0, wa0, wa1, sa);
#pragma unroll 1
                                for (int i = 0; i < 4; i += 2)
                                {
                                    ld(b0 + i + 1, wb0, wb1, sb); cs(b0 + i, wa0, wa1, sa);
                                    ld(b0 + i + 2, wa0, wa1, sa); cs(b0 + i + 1, wb0, wb1, sb);
                                }
                                cs(b0 + 4, wa0, wa1, sa);
                            }
                            else
                            {
                                const std::uint32_t vsb0 = (static_cast<std::uint32_t>(b0) + up_v.sb_phase) >> 3u;
                                const std::uint32_t vsb1 = (static_cast<std::uint32_t>(b0 + 4) + up_v.sb_phase) >> 3u;
                                const bool vtsb = (vsb1 != vsb0);
                                const auto vrwm = fast_cb::makeSlcBufferRsrc(up_v.mins);
                                const std::uint16_t vrd0 = fast_cb::loadBufL1D16(vrwm, (vsb0 * 512u + vcu) << 1u);
                                const std::uint16_t vrd1 = vtsb ? fast_cb::loadBufL1D16(vrwm, (vsb1 * 512u + vcu) << 1u) : 0u;
                                const float vd0 = __half2float(__ushort_as_half(vrd0));
                                const float vd1 = vtsb ? __half2float(__ushort_as_half(vrd1)) : vd0;
                                auto ld = [&](int bk, uint4 &p0v, uint2 &p1v, std::uint32_t &sw) __attribute__((always_inline)) {
                                    const std::uint32_t ro = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(bk)) * 512u;
                                    const auto a = __builtin_bit_cast(
                                        u32x4, __builtin_amdgcn_raw_buffer_load_b128(vrwp, static_cast<int>(vcu * 24u), static_cast<int>(ro * 24u), 0));
                                    const auto b = __builtin_bit_cast(
                                        u32x2, __builtin_amdgcn_raw_buffer_load_b64(vrwp, static_cast<int>(vcu * 24u + 16u), static_cast<int>(ro * 24u), 0));
                                    p0v = make_uint4(a[0], a[1], a[2], a[3]);
                                    p1v = make_uint2(b[0], b[1]);
                                    sw = static_cast<std::uint32_t>(
                                        __builtin_amdgcn_raw_buffer_load_b32(vrws, static_cast<int>((vcu & ~1u) << 1u), static_cast<int>(ro << 1u), 0));
                                };
                                auto cs = [&](int bk, const uint4 &p0v, const uint2 &p1v, std::uint32_t sw) __attribute__((always_inline)) {
                                    const std::uint16_t cw = vodd ? static_cast<std::uint16_t>(sw >> 16u)
                                                                  : static_cast<std::uint16_t>(sw & 0xFFFFu);
                                    const float df = (((static_cast<std::uint32_t>(bk) + up_v.sb_phase) >> 3u) == vsb0) ? vd0 : vd1;
                                    const float s_lo = device_fp32_contract::multiply(
                                        df, static_cast<float>(::llaminar2::native_quantised_q6_scale::low(cw)));
                                    const float s_hi = device_fp32_contract::multiply(
                                        df, static_cast<float>(::llaminar2::native_quantised_q6_scale::high(cw)));
                                    const std::int32_t w0 = static_cast<std::int32_t>((p0v.x & 0x0F0F0F0Fu) | s_qh_lut[p1v.x & 0xFFu]);
                                    const std::int32_t w1 = static_cast<std::int32_t>((p0v.y & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 8u) & 0xFFu]);
                                    const std::int32_t w2 = static_cast<std::int32_t>((p0v.z & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 16u) & 0xFFu]);
                                    const std::int32_t w3 = static_cast<std::int32_t>((p0v.w & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 24u) & 0xFFu]);
                                    const std::int32_t w4 = static_cast<std::int32_t>(((p0v.x >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[p1v.y & 0xFFu]);
                                    const std::int32_t w5 = static_cast<std::int32_t>(((p0v.y >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 8u) & 0xFFu]);
                                    const std::int32_t w6 = static_cast<std::int32_t>(((p0v.z >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 16u) & 0xFFu]);
                                    const std::int32_t w7 = static_cast<std::int32_t>(((p0v.w >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 24u) & 0xFFu]);
                                    auto dotRow = [&](int rr, float &acc) __attribute__((always_inline)) {
                                        const int idx = rr * 80 + bk;
                                        const int4 x0 = lds_q8_i4[idx * 2], x1 = lds_q8_i4[idx * 2 + 1];
                                        int d0 = rocm_integer_contract::signedDot4(x0.x, w0, 0);
                                        int d1 = rocm_integer_contract::signedDot4(x1.x, w4, 0);
                                        d0 = rocm_integer_contract::signedDot4(x0.y, w1, d0);
                                        d1 = rocm_integer_contract::signedDot4(x1.y, w5, d1);
                                        d0 = rocm_integer_contract::signedDot4(x0.z, w2, d0);
                                        d1 = rocm_integer_contract::signedDot4(x1.z, w6, d1);
                                        d0 = rocm_integer_contract::signedDot4(x0.w, w3, d0);
                                        d1 = rocm_integer_contract::signedDot4(x1.w, w7, d1);
                                        acc = device_fp32_contract::add(
                                            acc, device_native_quantised_contract::dualScaleBlock(d0, d1, s_lo, s_hi, lds_sc[idx]));
                                    };
                                    dotRow(r_lo, acc_lo);
                                    if (has_hi)
                                        dotRow(r_hi, acc_hi);
                                };
                                uint4 pa0{}, pb0{};
                                uint2 pa1{}, pb1{};
                                std::uint32_t sa = 0u, sb = 0u;
                                ld(b0, pa0, pa1, sa);
#pragma unroll 1
                                for (int i = 0; i < 4; i += 2)
                                {
                                    ld(b0 + i + 1, pb0, pb1, sb); cs(b0 + i, pa0, pa1, sa);
                                    ld(b0 + i + 2, pa0, pa1, sa); cs(b0 + i + 1, pb0, pb1, sb);
                                }
                                cs(b0 + 4, pa0, pa1, sa);
                            }
                            lds_fold[r_lo * 128 + wave * 8 + cl] = acc_lo;
                            if (has_hi)
                                lds_fold[r_hi * 128 + wave * 8 + cl] = acc_hi;
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        if (tid < live * 8)
                        {
                            const int rr = tid >> 3;
                            const int cl_o = tid & 7;
                            const float *fp = lds_fold + rr * 128 + cl_o;
                            float sum = 0.0f;
#pragma unroll
                            for (int pi = 0; pi < 16; pi += 4)
                            {
                                float fv0 = fp[(pi + 0) * 8], fv1 = fp[(pi + 1) * 8];
                                float fv2 = fp[(pi + 2) * 8], fv3 = fp[(pi + 3) * 8];
                                asm volatile("" : "+v"(fv0), "+v"(fv1), "+v"(fv2), "+v"(fv3));
                                sum = device_fp32_contract::add(sum, fv0);
                                sum = device_fp32_contract::add(sum, fv1);
                                sum = device_fp32_contract::add(sum, fv2);
                                sum = device_fp32_contract::add(sum, fv3);
                            }
                            inv.V_out[static_cast<std::size_t>(rr) * 512u + static_cast<std::size_t>(tc0 + cl_o)] = sum;
                        }
                    }
                    else if (run_key)
                    {
                        const int kb_id = bid - 32;
                        const int kc0 = __builtin_amdgcn_readfirstlane((kb_id * 128) / 28);
                        const int kc1 = __builtin_amdgcn_readfirstlane(((kb_id + 1) * 128) / 28);
                        floatingProjCols16RowsBF16<true>(
                            inv.qsa_key.floating_weights, 128, kc0, live,
                            inv.hc.mixed_out, inv.raw_key_out, shared.prefix, ret_out, kc1 - kc0);
                    }

                    if (__builtin_expect(run_query, 0))
                    {
                        // Balanced 2-wave 60-CTA partition: 32 CTAs x (5 + 4) + 28 CTAs x (4 + 4) = 512 cols!
                        // Eliminates the serialized 8-CTA 3rd wave (128 tasks / 60 CTAs = 2.13 -> 2.00 exact)!
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        const int qc0 = __builtin_amdgcn_readfirstlane((bid * 512) / 60);
                        const int qc1 = __builtin_amdgcn_readfirstlane(((bid + 1) * 512) / 60);
                        const int qn = qc1 - qc0; // 8 or 9
                        const int qn0 = (qn + 1) >> 1; // 4 or 5
                        if (qn0 == 5)
                        {
                            floatingProjCols16RowsBF16<true>(
                                inv.qsa_query.floating_weights, 512, qc0, live,
                                inv.hc.mixed_out, inv.query_out, shared.prefix, nullptr, 5);
                        }
                        else
                        {
                            floatingProjCols16RowsBF16<false>(
                                inv.qsa_query.floating_weights, 512, qc0, live,
                                inv.hc.mixed_out, inv.query_out, shared.prefix, nullptr, 4);
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        floatingProjCols16RowsBF16<false>(
                            inv.qsa_query.floating_weights, 512, qc0 + qn0, live,
                            inv.hc.mixed_out, inv.query_out, shared.prefix, nullptr, 4);
                    }
                }
            }
#endif
            if (!handled_fast_m16)
            {
            const int t_key_f = run_key ? 32 : 0;
            const int t_qry_f = run_query ? 128 : 0;
            const int t_bf = t_key_f + t_qry_f;

            const int n_tot = wq_n + 2 * kv_stride;
            constexpr int kMaxChunk = (QkvCB == 19) ? kBalancedMaxChunkColsQ8 : kBalancedMaxChunkColsQuant;
            int c_begin = (bid * n_tot) / gdim;
            int c_end = ((bid + 1) * n_tot) / gdim;
            if (gdim >= 3 && wq_n > 0 && kv_stride > 0)
            {
                // Matrix-aligned CTA split eliminates boundary-straddling chunks (e.g. 44 Q + 8 K + 8 V, or 54 Q + 3 K + 3 V)!
                int kv_ctas = (gdim * kv_stride + n_tot - 1) / n_tot;
                if (kv_ctas < 1) kv_ctas = 1;
                if (kv_ctas * 2 >= gdim) kv_ctas = (gdim - 1) >> 1;
                const int q_ctas = gdim - 2 * kv_ctas;
                if (bid < q_ctas)
                {
                    c_begin = (bid * wq_n) / q_ctas;
                    c_end = ((bid + 1) * wq_n) / q_ctas;
                }
                else if (bid < q_ctas + kv_ctas)
                {
                    const int kb = bid - q_ctas;
                    c_begin = wq_n + (kb * kv_stride) / kv_ctas;
                    c_end = wq_n + ((kb + 1) * kv_stride) / kv_ctas;
                }
                else
                {
                    const int vb = bid - q_ctas - kv_ctas;
                    c_begin = wq_n + kv_stride + (vb * kv_stride) / kv_ctas;
                    c_end = wq_n + kv_stride + ((vb + 1) * kv_stride) / kv_ctas;
                }
            }
            p4_wrote = (c_begin < c_end) || (t_bf > 0);
            auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
            auto *lds_fold = reinterpret_cast<float *>(lds_raw + kDense1024FoldOffBytes);
            if (live == 1)
            {
                std::int8_t *lds_q8 = nullptr;
                float2 *lds_meta = nullptr;
                stageActQ8Chunk1024(hc_sc.mixed_q8, hc_sc.mixed_meta, 0, 1, H, lds_raw, lds_q8, lds_meta);
                const int t_q = (wq_n + 63) >> 6;
                const int t_kv = (kv_stride + 63) >> 6;
                const int t_tot = t_q + 2 * t_kv;
                p4_wrote = (bid < t_tot) || (t_bf > 0);
#pragma unroll 1
                for (int t = bid; t < t_tot; t += gdim)
                {
                    const bool is_q = (t < t_q);
                    const bool is_k = (!is_q && t < t_q + t_kv);
                    const int local_t = is_q ? t : (is_k ? (t - t_q) : (t - t_q - t_kv));
                    const int my_n = is_q ? wq_n : kv_stride;
                    const auto up = fast_cb::hoistUniformPlanes(
                        is_q ? inv.wq.quantised : (is_k ? inv.wk.quantised : inv.wv.quantised),
                        static_cast<std::uint32_t>(my_n));
                    const int kp = is_q ? inv.wq.k_partitions : (is_k ? inv.wk.k_partitions : inv.wv.k_partitions);
                    const QSAQkvStore1024 st{
                        is_q ? inv.Q_out : (is_k ? inv.K_out : inv.V_out),
                        inv.fa_gate_out,
                        is_q ? q_stride : kv_stride,
                        is_q};
                    denseQuantisedProjSingleRow64Tile1024<QkvCB>(
                        up, kp, 0, local_t * 64, my_n, H, lds_q8, lds_meta, decoder, lds_fold, st);
                    if (t + gdim < t_tot)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
            else if (c_begin < c_end)
            {
                const int r_step = stageMaxRows1024(H);
#pragma unroll 1
                for (int r_base = 0; r_base < live; r_base += r_step)
                {
                    const int r_cnt = __builtin_amdgcn_readfirstlane(
                        (live - r_base < r_step) ? (live - r_base) : r_step);
                    std::int8_t *lds_q8 = nullptr;
                    float2 *lds_meta = nullptr;
                    stageActQ8Chunk1024(hc_sc.mixed_q8, hc_sc.mixed_meta, r_base, r_cnt, H, lds_raw, lds_q8, lds_meta);
                    int c_cur = c_begin;
#pragma unroll 1
                    while (c_cur < c_end)
                    {
                        const bool is_q = (c_cur < wq_n);
                        const bool is_k = (!is_q && c_cur < wq_n + kv_stride);
                        const int m_base = is_q ? 0 : (is_k ? wq_n : (wq_n + kv_stride));
                        const int m_end = is_q ? wq_n : (is_k ? (wq_n + kv_stride) : n_tot);
                        const int my_n = is_q ? wq_n : kv_stride;
                        const int seg_end = (c_end < m_end) ? c_end : m_end;
                        const int seg_len = seg_end - c_cur;
                        const int n_sub = (seg_len + kMaxChunk - 1) / kMaxChunk;
                        const int step = (seg_len + n_sub - 1) / n_sub;
                        const auto up = fast_cb::hoistUniformPlanes(
                            is_q ? inv.wq.quantised : (is_k ? inv.wk.quantised : inv.wv.quantised),
                            static_cast<std::uint32_t>(my_n));
                        const int kp = is_q ? inv.wq.k_partitions : (is_k ? inv.wk.k_partitions : inv.wv.k_partitions);
                        const QSAQkvStore1024 st{
                            is_q ? inv.Q_out : (is_k ? inv.K_out : inv.V_out),
                            inv.fa_gate_out,
                            is_q ? q_stride : kv_stride,
                            is_q};
#pragma unroll 1
                        for (int sc = c_cur; sc < seg_end; sc += step)
                        {
                            const int chunk_n = (seg_end - sc < step) ? (seg_end - sc) : step;
                            denseQuantisedProjStagedChunk1024<QkvCB>(
                                up, kp, sc - m_base, chunk_n, r_base, r_cnt, H,
                                lds_q8, lds_meta, decoder, lds_fold, st);
                            if (sc + step < seg_end || seg_end < c_end)
                                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        }
                        c_cur = seg_end;
                    }
                    if (r_base + r_step < live)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
            if (t_bf > 0)
            {
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                const int team4 = __builtin_amdgcn_readfirstlane(tid >> 8);
                const int t256 = tid & 255;
                float *team_lds = shared.prefix + team4 * 256;
                for (int bt = bid; bt < t_bf; bt += gdim)
                {
                    const bool is_key = (bt < t_key_f);
                    const auto &op = is_key ? inv.qsa_key : inv.qsa_query;
                    float *dst = is_key ? inv.raw_key_out : inv.query_out;
                    const int n_cols = is_key ? 128 : 512;
                    const int local_t = is_key ? bt : (bt - t_key_f);
                    const int c0 = local_t * 4;
                    if (__builtin_expect(op.encoding == WeightEncoding::BF16 && H == 2560, 1))
                    {
                        floatingProj4Cols8RowsBF161024(
                            op.floating_weights, n_cols, c0, live, inv.hc.mixed_out, dst, shared.prefix);
                    }
                    else
                    {
                        for (int r = 0; r < live; ++r)
                        {
                            floatingProj4TeamsTask1024(
                                op, r, c0 + team4, (c0 + team4 < n_cols),
                                inv.hc.mixed_out, dst, team_lds, t256);
                            if (r + 1 < live)
                                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        }
                    }
                    if (bt + gdim < t_bf)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
            }
        }
        const bool do_kv_append = inv.has_qsa_indexer || inv.has_dense_kv_append;
        const int orig_ring_head = do_kv_append ? __builtin_amdgcn_readfirstlane(*inv.d_ring_head) : 0;
        const int orig_cached_tokens = inv.has_dense_kv_append ? __builtin_amdgcn_readfirstlane(*inv.d_cached_tokens) : 0;
        gridBarrier1024(hc_sc.bar, grid_size, barrier_phase, p4_wrote);

        // =====================================================================
        // Phase 5: 60-CU-Wide Q/K RMSNorm + RoPE + FP16 KV Append + RetainCandidates
        // =====================================================================
        if (inv.has_dense_kv_append && bid == 0 && tid == 0)
        {
            const int cap = inv.kv_token_capacity;
            *inv.d_ring_head_mut = (orig_ring_head + live) % cap;
            const int next_cached = orig_cached_tokens + live;
            *inv.d_cached_tokens_mut = (next_cached > cap) ? cap : next_cached;
        }
        {
            const int total_q_heads = live * inv.local_q_heads;
            const int total_kv_heads = live * inv.local_kv_heads;
            const int total_heads = total_q_heads + total_kv_heads;
#if defined(__GFX9__)
            const int wave = __builtin_amdgcn_readfirstlane(tid >> 6); // 0..15
            const int lane = tid & 63;
            for (int base = 0; base < total_heads; base += gdim * 16)
            {
                const int task = base + wave * gdim + bid;
                if (task < total_heads)
                {
                    if (task < total_q_heads)
                    {
                        const int row = task / inv.local_q_heads;
                        const int h = task - row * inv.local_q_heads;
                        const int pos = inv.position_ids_device ? inv.position_ids_device[row] : (inv.first_position + row);
                        float *q_head = inv.Q_out +
                                        static_cast<std::size_t>(row) * static_cast<std::size_t>(q_stride) +
                                        static_cast<std::size_t>(h) * 256u;
                        qsaNormAndRoPE256Wave64(
                            q_head, inv.q_norm_gamma, inv.qk_norm_eps,
                            true, pos, inv.rotary_dim, inv.rope_neg_log_theta,
                            false, nullptr, lane);
                    }
                    else
                    {
                        const int kv_task = task - total_q_heads;
                        const int row = kv_task / inv.local_kv_heads;
                        const int kh = kv_task - row * inv.local_kv_heads;
                        const int pos = inv.position_ids_device ? inv.position_ids_device[row] : (inv.first_position + row);
                        const bool write_kv = do_kv_append;
                        std::size_t kv_off = 0u;
                        if (write_kv)
                        {
                            const int cap = __builtin_amdgcn_readfirstlane(inv.kv_token_capacity);
                            const int slot = (orig_ring_head + row) % cap;
                            kv_off =
                                static_cast<std::size_t>(slot) * inv.kv_token_stride_bytes +
                                static_cast<std::size_t>(kh) * inv.kv_head_stride_bytes;
                        }
                        float *k_head = inv.K_out +
                                        static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_stride) +
                                        static_cast<std::size_t>(kh) * 256u;
                        qsaNormAndRoPE256Wave64(
                            k_head, inv.k_norm_gamma, inv.qk_norm_eps,
                            !inv.skip_k_rope, pos, inv.rotary_dim, inv.rope_neg_log_theta,
                            write_kv, write_kv ? (static_cast<std::uint8_t *>(inv.kv_keys_data) + kv_off) : nullptr,
                            lane);
                        if (write_kv)
                        {
                            const float *v_head = inv.V_out +
                                                  static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_stride) +
                                                  static_cast<std::size_t>(kh) * 256u;
                            const float4 vv = *reinterpret_cast<const float4 *>(v_head + lane * 4);
                            auto *dst_v2 = reinterpret_cast<uint2 *>(
                                               static_cast<std::uint8_t *>(inv.kv_values_data) + kv_off) +
                                           lane;
                            *dst_v2 = make_uint2(packHalf2BitsExact(vv.x, vv.y), packHalf2BitsExact(vv.z, vv.w));
                        }
                    }
                }
            }
#else
            const int hslot = tid >> 6; // 0..15 (only 0..7 active for 8-head LDS)
            const int lane = tid & 63;
            for (int base = 0; base < total_heads; base += gdim * 8)
            {
                const int task = base + hslot * gdim + bid;
                const bool active = (hslot < 8) && (task < total_heads);
                const bool is_q = active && (task < total_q_heads);
                float *head_ptr = nullptr;
                const float *gamma = nullptr;
                bool do_rope = false;
                int pos = 0;
                bool write_kv = false;
                std::size_t kv_off = 0u;
                int kv_row = 0, kv_kh = 0;
                if (active)
                {
                    if (is_q)
                    {
                        const int row = task / inv.local_q_heads;
                        const int h = task - row * inv.local_q_heads;
                        pos = inv.position_ids_device ? inv.position_ids_device[row] : (inv.first_position + row);
                        head_ptr = inv.Q_out +
                                   static_cast<std::size_t>(row) * static_cast<std::size_t>(q_stride) +
                                   static_cast<std::size_t>(h) * 256u;
                        gamma = inv.q_norm_gamma;
                        do_rope = true;
                    }
                    else
                    {
                        const int kv_task = task - total_q_heads;
                        kv_row = kv_task / inv.local_kv_heads;
                        kv_kh = kv_task - kv_row * inv.local_kv_heads;
                        pos = inv.position_ids_device ? inv.position_ids_device[kv_row] : (inv.first_position + kv_row);
                        write_kv = do_kv_append;
                        if (write_kv)
                        {
                            const int cap = __builtin_amdgcn_readfirstlane(inv.kv_token_capacity);
                            const int slot = (orig_ring_head + kv_row) % cap;
                            kv_off =
                                static_cast<std::size_t>(slot) * inv.kv_token_stride_bytes +
                                static_cast<std::size_t>(kv_kh) * inv.kv_head_stride_bytes;
                        }
                        head_ptr = inv.K_out +
                                   static_cast<std::size_t>(kv_row) * static_cast<std::size_t>(kv_stride) +
                                   static_cast<std::size_t>(kv_kh) * 256u;
                        gamma = inv.k_norm_gamma;
                        do_rope = !inv.skip_k_rope;
                    }
                }
                const int safe_slot = (hslot < 8) ? hslot : 0;
                qsaNormAndRoPE256Slot(
                    active, head_ptr, gamma, inv.qk_norm_eps,
                    do_rope, pos, inv.rotary_dim, inv.rope_neg_log_theta,
                    shared.norm.head_buf[safe_slot], shared.norm.sg_sq[safe_slot],
                    write_kv, write_kv ? (static_cast<std::uint8_t *>(inv.kv_keys_data) + kv_off) : nullptr,
                    lane);
                if (active && !is_q && write_kv)
                {
                    const float *v_head = inv.V_out +
                                          static_cast<std::size_t>(kv_row) * static_cast<std::size_t>(kv_stride) +
                                          static_cast<std::size_t>(kv_kh) * 256u;
                    const float4 vv = *reinterpret_cast<const float4 *>(v_head + lane * 4);
                    auto *dst_v2 = reinterpret_cast<uint2 *>(
                                       static_cast<std::uint8_t *>(inv.kv_values_data) + kv_off) +
                                   lane;
                    *dst_v2 = make_uint2(packHalf2BitsExact(vv.x, vv.y), packHalf2BitsExact(vv.z, vv.w));
                }
            }
#endif
        }

        if (inv.has_retain_candidates)
        {
            const int total_floats = live * 128;
            if (!fused_retain_16)
            {
                for (int idx = bid * kThreads1024 + tid; idx < total_floats; idx += gdim * kThreads1024)
                    inv.retained_raw_key_out[idx] = inv.raw_key_out[idx];
            }
            if (bid == 0 && tid == 0)
            {
                const std::uint64_t bytes = static_cast<std::uint64_t>(total_floats) * sizeof(float);
                if (inv.retained_copied_bytes)
                    *inv.retained_copied_bytes = bytes;
                addWorkCounterChecked1024(
                    inv.retain_work_counters.control, inv.retain_work_counters.words,
                    qwen4exp::QwenSparseWorkCounter::CandidatePayload, bytes);
            }
        }
    }

    /**
     * @brief Single-launch 1024-thread (60 CTAs on MI50) persistent cooperative QSA Post-Attention
     *        megakernel: exact sigmoid fa_gate * attn + SingleQ8 -> 1.00x-HBM2 slc-only Wo projection.
     */
    template <int WoCB>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierQSAPost1024Kernel(GroupedVerifierQSAPostInvocation inv)
    {
        static_assert(fast_cb::kHasFastPath<WoCB>, "1024-thread fast QSA Post requires fast Wo codebook");
        __shared__ alignas(64) std::uint8_t lds_raw[kPrefix1024LdsFloats * sizeof(float)]; // 61,440 B <= 64 KB (1 CTA/CU)

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live == 0)
            return;

        auto *raw = static_cast<std::uint8_t *>(inv.scratch);
        auto *bar = reinterpret_cast<std::uint32_t *>(raw);
        std::size_t off = align64(kBarrierBytes);
        auto *attn_q8 = reinterpret_cast<std::int8_t *>(raw + off);
        off += align64(static_cast<std::size_t>(inv.row_capacity) *
                       static_cast<std::size_t>(inv.feature_dim) * sizeof(std::int8_t));
        auto *attn_meta = reinterpret_cast<float2 *>(raw + off);

        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int gdim = static_cast<int>(gridDim.x);
        const unsigned grid_size = gridDim.x;
        const int F = __builtin_amdgcn_readfirstlane(inv.feature_dim);
        const int H = __builtin_amdgcn_readfirstlane(inv.hidden);
        unsigned barrier_phase = 0u;

        // =====================================================================
        // Phase 1: 60-CU-Balanced sigmoid(fa_gate) * attn + SingleQ8
        // =====================================================================
        {
            const int blocks_per_row = F >> 5;
            const int total_blocks = live * blocks_per_row;
            const int sg = tid >> 5;
            const int lane = tid & 31;
            for (int base = 0; base < total_blocks; base += gdim * 32)
            {
                const int blk = base + sg * gdim + bid;
                if (blk < total_blocks)
                {
                    const std::size_t elem = static_cast<std::size_t>(blk) * 32u + static_cast<std::size_t>(lane);
                    const float sig = 1.0f / (1.0f + expf(-inv.fa_gate[elem]));
                    const float gated = sig * inv.attn_in_out[elem];
                    inv.attn_in_out[elem] = gated;
                    quantizeBlock32Exact(gated, attn_q8, attn_meta, elem, static_cast<std::size_t>(blk));
                }
            }
            gridBarrier1024(bar, grid_size, barrier_phase, bid < total_blocks);
        }

        // =====================================================================
        // Phase 2: 1024B/Wave Contiguous Q8_0 / Quant Wo [H, F]
        // =====================================================================
        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
        const int c_begin = (bid * H) / gdim;
        const int c_end = ((bid + 1) * H) / gdim;
        const int my_cols = c_end - c_begin;
        if (live == 1 && my_cols > 0)
        {
            const auto up_wo = fast_cb::hoistUniformPlanes(inv.wo.quantised, static_cast<std::uint32_t>(H));
            const DirectRowMajorStore st{inv.attn_proj_out, H};
            std::int8_t *lds_q8 = nullptr;
            float2 *lds_meta = nullptr;
            stageActQ8Chunk1024(attn_q8, attn_meta, 0, 1, F, lds_raw, lds_q8, lds_meta);
            auto *lds_fold = reinterpret_cast<float *>(lds_raw + kDense1024FoldOffBytes);
            // 60-CTA balanced 1-pass 64-col `M=1 Wo` (all 60/60 CUs active vs 40/60 tiles!).
            const int n_sub = (my_cols + 63) >> 6;
            const int step = (my_cols + n_sub - 1) / n_sub;
#pragma unroll 1
            for (int sc = c_begin; sc < c_end; sc += step)
            {
                const int end_c = (c_end < sc + step) ? c_end : (sc + step);
                denseQuantisedProjSingleRow64Tile1024<WoCB>(
                    up_wo, inv.wo.k_partitions, 0, sc, end_c, F,
                    lds_q8, lds_meta, decoder, lds_fold, st);
                if (sc + step < c_end)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }
        else if (live > 1 && my_cols > 0)
        {
            const auto up_wo = fast_cb::hoistUniformPlanes(inv.wo.quantised, static_cast<std::uint32_t>(H));
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (WoCB == 19 || WoCB == 8)
            {
                const bool fast_q6_ok = (WoCB == 19) || (up_wo.is_sb != 0u && up_wo.code_shift == 0u);
                if (__builtin_expect(live <= 16 && gdim == 60 && F == 1536 && H == 2560 &&
                                     inv.wo.k_partitions == 16 && fast_q6_ok, 1))
                {
                    using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));
                    using u32x2 = std::uint32_t __attribute__((ext_vector_type(2)));
                    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
                    const int lane = tid & 63;
                    const int wb = wave * 3;
                    const std::uint32_t col_u = static_cast<std::uint32_t>(c_begin + lane);
                    const bool odd = (col_u & 1u) != 0u;
                    const auto r_wp = fast_cb::makeSlcBufferRsrc(up_wo.payload);
                    const auto r_ws = fast_cb::makeSlcBufferRsrc(up_wo.scales);
                    // Exact 61,440 B LDS layout (0 B increase!):
                    //   [     0 .. 24,576): lds_q8   (16 x 1536 B)
                    //   [24,576 .. 27,648): lds_sc   (16 x 48 float scales)
                    //   [27,648 .. 28,672): s_qh_lut (256 x uint32 Q6_K high-2-bit LUT)
                    //   [28,672 .. 61,440): lds_fold (8 rows x 16 waves x 64 lanes x 4 B -> 2 micro-folds!)
                    auto *lds_q8 = reinterpret_cast<std::int8_t *>(lds_raw);
                    auto *lds_sc = reinterpret_cast<float *>(lds_raw + 24576u);
                    auto *s_qh_lut = reinterpret_cast<std::uint32_t *>(lds_raw + 27648u);
                    auto *lds_fold = reinterpret_cast<float *>(lds_raw + 28672u);

                    const int q8_u4 = live * 96;   // <= 1536 uint4s (2 passes x 1024)
                    const int meta_u4 = live * 24; // <= 384 uint4s (2 float2s each -> 1 uint2 of .x scales)
                    uint4 v0{}, v1{}, vm{};
                    const auto *sq = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(attn_q8));
                    const auto *sm = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(attn_meta));
                    if (tid < q8_u4) v0 = fast_cb::loadG4<false>(sq + tid);
                    if (tid + 1024 < q8_u4) v1 = fast_cb::loadG4<false>(sq + tid + 1024);
                    if (tid < meta_u4) vm = fast_cb::loadG4<false>(sm + tid);
                    if constexpr (WoCB == 8)
                        initQ6KHighBitLut256(s_qh_lut, tid);
                    if (tid < q8_u4) reinterpret_cast<uint4 *>(lds_q8)[tid] = v0;
                    if (tid + 1024 < q8_u4) reinterpret_cast<uint4 *>(lds_q8)[tid + 1024] = v1;
                    if (tid < meta_u4) reinterpret_cast<uint2 *>(lds_sc)[tid] = make_uint2(vm.x, vm.z);

                    auto ld8 = [&](int bk, uint4 &w0, uint4 &w1, std::uint32_t &sw) __attribute__((always_inline)) {
                        const std::uint32_t ro = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(bk)) * 2560u;
                        const auto a = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>(col_u << 5u), static_cast<int>(ro << 5u), 2));
                        const auto b = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>((col_u << 5u) | 16u), static_cast<int>(ro << 5u), 2));
                        w0 = make_uint4(a[0], a[1], a[2], a[3]);
                        w1 = make_uint4(b[0], b[1], b[2], b[3]);
                        sw = static_cast<std::uint32_t>(
                            __builtin_amdgcn_raw_buffer_load_b32(r_ws, static_cast<int>((col_u & ~1u) << 1u), static_cast<int>(ro << 1u), 0));
                    };
                    auto ld6 = [&](int bk, uint4 &p0v, uint2 &p1v, std::uint32_t &sw) __attribute__((always_inline)) {
                        const std::uint32_t ro = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(bk)) * 2560u;
                        const auto a = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>(col_u * 24u), static_cast<int>(ro * 24u), 2));
                        const auto b = __builtin_bit_cast(
                            u32x2, __builtin_amdgcn_raw_buffer_load_b64(r_wp, static_cast<int>(col_u * 24u + 16u), static_cast<int>(ro * 24u), 2));
                        p0v = make_uint4(a[0], a[1], a[2], a[3]);
                        p1v = make_uint2(b[0], b[1]);
                        sw = static_cast<std::uint32_t>(
                            __builtin_amdgcn_raw_buffer_load_b32(r_ws, static_cast<int>((col_u & ~1u) << 1u), static_cast<int>(ro << 1u), 2));
                    };

                    uint4 w0A{}, w1A{}, w0B{}, w1B{};
                    uint2 p1A{}, p1B{};
                    std::uint32_t sA = 0u, sB = 0u;
                    std::uint16_t rdf0 = 0u, rdf1 = 0u;
                    std::uint32_t sb0 = 0u;
                    bool two_sb = false;
                    if (lane < my_cols)
                    {
                        if constexpr (WoCB == 19)
                        {
                            ld8(wb, w0A, w1A, sA);
                        }
                        else
                        {
                            sb0 = (static_cast<std::uint32_t>(wb) + up_wo.sb_phase) >> 3u;
                            const std::uint32_t sb1 = (static_cast<std::uint32_t>(wb + 2) + up_wo.sb_phase) >> 3u;
                            two_sb = (sb1 != sb0);
                            const auto r_wm = fast_cb::makeSlcBufferRsrc(up_wo.mins);
                            rdf0 = fast_cb::loadBufL1D16(r_wm, (sb0 * 2560u + col_u) << 1u);
                            if (two_sb)
                                rdf1 = fast_cb::loadBufL1D16(r_wm, (sb1 * 2560u + col_u) << 1u);
                            ld6(wb, w0A, p1A, sA);
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                    float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
                    float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;
                    if (lane < my_cols)
                    {
                        const auto *q8i4 = reinterpret_cast<const int4 *>(lds_q8);
                        if constexpr (WoCB == 19)
                        {
                            auto dsc = [&](std::uint32_t sw) __attribute__((always_inline)) -> float {
                                return __half2float(__ushort_as_half(
                                    odd ? static_cast<std::uint16_t>(sw >> 16u)
                                        : static_cast<std::uint16_t>(sw & 0xFFFFu)));
                            };
                            if (__builtin_expect(live == 16, 1))
                            {
                                ld8(wb + 1, w0B, w1B, sB);
                                __builtin_amdgcn_sched_barrier(0);
                                accumQ8Row16Exact(wb, 48, q8i4, lds_sc, w0A, w1A, dsc(sA),
                                                  a0, a1, a2, a3, a4, a5, a6, a7,
                                                  a8, a9, a10, a11, a12, a13, a14, a15);
                                __builtin_amdgcn_sched_barrier(0);
                                ld8(wb + 2, w0A, w1A, sA);
                                __builtin_amdgcn_sched_barrier(0);
                                accumQ8Row16Exact(wb + 1, 48, q8i4, lds_sc, w0B, w1B, dsc(sB),
                                                  a0, a1, a2, a3, a4, a5, a6, a7,
                                                  a8, a9, a10, a11, a12, a13, a14, a15);
                                __builtin_amdgcn_sched_barrier(0);
                                accumQ8Row16Exact(wb + 2, 48, q8i4, lds_sc, w0A, w1A, dsc(sA),
                                                  a0, a1, a2, a3, a4, a5, a6, a7,
                                                  a8, a9, a10, a11, a12, a13, a14, a15);
                            }
                            else
                            {
                                ld8(wb + 1, w0B, w1B, sB);
                                __builtin_amdgcn_sched_barrier(0);
                                accumQ8RowN16Exact(wb, 48, live, q8i4, lds_sc, w0A, w1A, dsc(sA),
                                                   a0, a1, a2, a3, a4, a5, a6, a7,
                                                   a8, a9, a10, a11, a12, a13, a14, a15);
                                __builtin_amdgcn_sched_barrier(0);
                                ld8(wb + 2, w0A, w1A, sA);
                                __builtin_amdgcn_sched_barrier(0);
                                accumQ8RowN16Exact(wb + 1, 48, live, q8i4, lds_sc, w0B, w1B, dsc(sB),
                                                   a0, a1, a2, a3, a4, a5, a6, a7,
                                                   a8, a9, a10, a11, a12, a13, a14, a15);
                                __builtin_amdgcn_sched_barrier(0);
                                accumQ8RowN16Exact(wb + 2, 48, live, q8i4, lds_sc, w0A, w1A, dsc(sA),
                                                   a0, a1, a2, a3, a4, a5, a6, a7,
                                                   a8, a9, a10, a11, a12, a13, a14, a15);
                            }
                        }
                        else
                        {
                            const float df0 = __half2float(__ushort_as_half(rdf0));
                            const float df1 = two_sb ? __half2float(__ushort_as_half(rdf1)) : df0;
                            auto decode6 = [&](int bk, const uint4 &p0v, const uint2 &p1v, std::uint32_t sw,
                                               std::int32_t &w0, std::int32_t &w1, std::int32_t &w2, std::int32_t &w3,
                                               std::int32_t &w4, std::int32_t &w5, std::int32_t &w6, std::int32_t &w7,
                                               float &s_lo, float &s_hi) __attribute__((always_inline)) {
                                const std::uint16_t cw = odd ? static_cast<std::uint16_t>(sw >> 16u)
                                                             : static_cast<std::uint16_t>(sw & 0xFFFFu);
                                w0 = static_cast<std::int32_t>((p0v.x & 0x0F0F0F0Fu) | s_qh_lut[p1v.x & 0xFFu]);
                                w1 = static_cast<std::int32_t>((p0v.y & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 8u) & 0xFFu]);
                                w2 = static_cast<std::int32_t>((p0v.z & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 16u) & 0xFFu]);
                                w3 = static_cast<std::int32_t>((p0v.w & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 24u) & 0xFFu]);
                                w4 = static_cast<std::int32_t>(((p0v.x >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[p1v.y & 0xFFu]);
                                w5 = static_cast<std::int32_t>(((p0v.y >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 8u) & 0xFFu]);
                                w6 = static_cast<std::int32_t>(((p0v.z >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 16u) & 0xFFu]);
                                w7 = static_cast<std::int32_t>(((p0v.w >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 24u) & 0xFFu]);
                                const float df = (((static_cast<std::uint32_t>(bk) + up_wo.sb_phase) >> 3u) == sb0) ? df0 : df1;
                                s_lo = device_fp32_contract::multiply(
                                    df, static_cast<float>(::llaminar2::native_quantised_q6_scale::low(cw)));
                                s_hi = device_fp32_contract::multiply(
                                    df, static_cast<float>(::llaminar2::native_quantised_q6_scale::high(cw)));
                            };
                            if (__builtin_expect(live == 16, 1))
                            {
                                auto cs6 = [&](int bk, const uint4 &p0v, const uint2 &p1v, std::uint32_t sw) __attribute__((always_inline)) {
                                    std::int32_t w0, w1, w2, w3, w4, w5, w6, w7;
                                    float s_lo, s_hi;
                                    decode6(bk, p0v, p1v, sw, w0, w1, w2, w3, w4, w5, w6, w7, s_lo, s_hi);
                                    accumQ6KRow16Exact<false>(bk, 48, q8i4, lds_sc,
                                                              w0, w1, w2, w3, w4, w5, w6, w7, s_lo, s_hi,
                                                              a0, a1, a2, a3, a4, a5, a6, a7,
                                                              a8, a9, a10, a11, a12, a13, a14, a15);
                                };
                                ld6(wb + 1, w0B, p1B, sB);
                                __builtin_amdgcn_sched_barrier(0);
                                cs6(wb, w0A, p1A, sA);
                                __builtin_amdgcn_sched_barrier(0);
                                ld6(wb + 2, w0A, p1A, sA);
                                __builtin_amdgcn_sched_barrier(0);
                                cs6(wb + 1, w0B, p1B, sB);
                                __builtin_amdgcn_sched_barrier(0);
                                cs6(wb + 2, w0A, p1A, sA);
                            }
                            else
                            {
#pragma unroll 1
                                for (int i = 0; i < 3; ++i)
                                {
                                    if (i < 2)
                                        ld6(wb + i + 1, w0B, p1B, sB);
                                    std::int32_t w0, w1, w2, w3, w4, w5, w6, w7;
                                    float s_lo, s_hi;
                                    decode6(wb + i, w0A, p1A, sA, w0, w1, w2, w3, w4, w5, w6, w7, s_lo, s_hi);
                                    accumQ6KRowN16Exact(wb + i, 48, live, q8i4, lds_sc,
                                                        w0, w1, w2, w3, w4, w5, w6, w7, s_lo, s_hi,
                                                        a0, a1, a2, a3, a4, a5, a6, a7,
                                                        a8, a9, a10, a11, a12, a13, a14, a15);
                                    w0A = w0B; p1A = p1B; sA = sB;
                                }
                            }
                        }
                    }

                    // 2 x 8-row micro-folds (32 KB lds_fold) in strict ascending K-partition order 0..15!
                    auto fold8 = [&](int rb,
                                     float r0v, float r1v, float r2v, float r3v,
                                     float r4v, float r5v, float r6v, float r7v) __attribute__((always_inline)) {
                        if (rb > 0)
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        if (lane < my_cols)
                        {
                            float *dst = lds_fold + wave * 64 + lane;
                            dst[0 * 1024] = r0v;
                            if (rb + 1 < live) dst[1 * 1024] = r1v;
                            if (rb + 2 < live) dst[2 * 1024] = r2v;
                            if (rb + 3 < live) dst[3 * 1024] = r3v;
                            if (rb + 4 < live) dst[4 * 1024] = r4v;
                            if (rb + 5 < live) dst[5 * 1024] = r5v;
                            if (rb + 6 < live) dst[6 * 1024] = r6v;
                            if (rb + 7 < live) dst[7 * 1024] = r7v;
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        const int out_dr = tid >> 6; // 0..15 (only 0..7 active)
                        const int out_lc = tid & 63;
                        const int out_r = rb + out_dr;
                        if (out_dr < 8 && out_r < live && out_lc < my_cols)
                        {
                            const float *fp = lds_fold + out_dr * 1024 + out_lc;
                            float sum = 0.0f;
#pragma unroll
                            for (int pi = 0; pi < 16; pi += 4)
                            {
                                float fv0 = fp[(pi + 0) * 64], fv1 = fp[(pi + 1) * 64];
                                float fv2 = fp[(pi + 2) * 64], fv3 = fp[(pi + 3) * 64];
                                asm volatile("" : "+v"(fv0), "+v"(fv1), "+v"(fv2), "+v"(fv3));
                                sum = device_fp32_contract::add(sum, fv0);
                                sum = device_fp32_contract::add(sum, fv1);
                                sum = device_fp32_contract::add(sum, fv2);
                                sum = device_fp32_contract::add(sum, fv3);
                            }
                            inv.attn_proj_out[static_cast<std::size_t>(out_r) * 2560u +
                                              static_cast<std::size_t>(c_begin + out_lc)] = sum;
                        }
                    };
                    fold8(0, a0, a1, a2, a3, a4, a5, a6, a7);
                    if (live > 8)
                        fold8(8, a8, a9, a10, a11, a12, a13, a14, a15);
                    return;
                }
            }
#endif
            const DirectRowMajorStore st{inv.attn_proj_out, H};
            const int max_chunk = denseBalancedMaxChunkCols<WoCB>(F, inv.wo.k_partitions);
            const int n_sub = (my_cols + max_chunk - 1) / max_chunk;
            const int step = (my_cols + n_sub - 1) / n_sub;
            auto *lds_fold = reinterpret_cast<float *>(lds_raw + kDense1024FoldOffBytes);
            const int r_step = stageMaxRows1024(F);
#pragma unroll 1
            for (int r_base = 0; r_base < live; r_base += r_step)
            {
                const int r_cnt = __builtin_amdgcn_readfirstlane(
                    (live - r_base < r_step) ? (live - r_base) : r_step);
                std::int8_t *lds_q8 = nullptr;
                float2 *lds_meta = nullptr;
                stageActQ8Chunk1024(attn_q8, attn_meta, r_base, r_cnt, F, lds_raw, lds_q8, lds_meta);
#pragma unroll 1
                for (int sc = c_begin; sc < c_end; sc += step)
                {
                    const int chunk_n = (c_end - sc < step) ? (c_end - sc) : step;
                    denseQuantisedProjStagedChunk1024<WoCB>(
                        up_wo, inv.wo.k_partitions, sc, chunk_n, r_base, r_cnt, F,
                        lds_q8, lds_meta, decoder, lds_fold, st);
                    if (sc + step < c_end)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
                if (r_base + r_step < live)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }
    }

    /**
     * @brief L1I-compact (<= 32 KB), 4-barrier, 1.000x-HBM2 `glc|slc` MI50 QSA Pre megakernel for
     *        canonical grouped verification (`M <= 8`, `H = 2560`, `R = 320`, `gdim = 60`, `BF16` indexer).
     */
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    /**
     * @brief Single-site Step-0 replay + optional snapshotPrior emitter for `QSAPreCompact8`.
     *
     * Uses volatile `address_space(4)` `phaseKernargField` loads so Step-0 pointers never stay live
     * in SGPRs across Phases 1..4. For `live > 0`, runs on idle waves `12..13` of CTA `0` during
     * Phase 5 (`0 us` barrier skew before HC Prefix); for `live == 0`, runs immediately before return.
     */
    __device__ __forceinline__ void qsaEmitStep0Replay1024(int live, int local_tid) noexcept
    {
        using Inv = GroupedVerifierQSAPreInvocation;
        const auto *d_cached0 = phaseKernargField<Inv, const std::int32_t *, offsetof(Inv, d_cached_tokens)>();
        const auto *d_ring0 = phaseKernargField<Inv, const std::int32_t *, offsetof(Inv, d_ring_head)>();
        const int cap0 = __builtin_amdgcn_readfirstlane(
            phaseKernargField<Inv, int, offsetof(Inv, kv_token_capacity)>());
        const int row_cap0 = __builtin_amdgcn_readfirstlane(
            phaseKernargField<Inv, int, offsetof(Inv, row_capacity)>());
        const auto *pos_dev0 = phaseKernargField<Inv, const std::int32_t *, offsetof(Inv, position_ids_device)>();
        const int first_pos0 = phaseKernargField<Inv, int, offsetof(Inv, first_position)>();
        const int prefix0 = __builtin_amdgcn_readfirstlane(*d_cached0);
        const int ring_head0 = __builtin_amdgcn_readfirstlane(*d_ring0);
        const int first_pos = pos_dev0 ? pos_dev0[0] : first_pos0;
        if (ring_head0 < 0 || ring_head0 >= cap0 || prefix0 < 0 || prefix0 > cap0 ||
            live < 0 || live > row_cap0 ||
            static_cast<long long>(prefix0) + live > cap0 ||
            first_pos < prefix0 ||
            static_cast<long long>(first_pos) + live > 0x7fffffffLL)
        {
            __builtin_trap();
        }
        const int origin = (ring_head0 >= prefix0) ? (ring_head0 - prefix0) : (ring_head0 - prefix0 + cap0);
        if (local_tid == 0)
        {
            auto *replay_out0 = phaseKernargField<Inv, qwen4exp::QwenSparseReplay *, offsetof(Inv, replay_out)>();
            *replay_out0 = {prefix0, live, first_pos - prefix0};
        }
        if (local_tid < row_cap0)
        {
            auto *rp_out0 = phaseKernargField<Inv, attention::AttentionDeviceParams *, offsetof(Inv, row_params_out)>();
            if (local_tid >= live)
            {
                rp_out0[local_tid] = {};
            }
            else
            {
                if (pos_dev0 && pos_dev0[local_tid] != first_pos + local_tid)
                    __builtin_trap();
                rp_out0[local_tid] = {prefix0 + local_tid + 1, cap0, first_pos + local_tid, 0, origin, cap0};
            }
        }
        if (phaseKernargField<Inv, bool, offsetof(Inv, has_snapshot_prior)>())
        {
            const int prior_rows = live ? (prefix0 % 4) : 0;
            auto *tx_prior0 = phaseKernargField<
                Inv, qwen4exp::QwenSparseTransactionPrior *, offsetof(Inv, transaction_prior)>();
            if (local_tid < 128)
            {
                const auto *acc_part0 = phaseKernargField<Inv, const float *, offsetof(Inv, accepted_partial)>();
                for (int r = 0; r < prior_rows; ++r)
                    tx_prior0->partial[r * 128 + local_tid] = acc_part0[r * 128 + local_tid];
            }
            if (local_tid == 0)
            {
                tx_prior0->replay = {prefix0, live, first_pos - prefix0};
                tx_prior0->row_capacity = row_cap0;
                auto *pt0 = phaseKernargField<Inv, qwen4exp::QwenSparsePriorTraffic *, offsetof(Inv, prior_traffic)>();
                *pt0 = {16u, static_cast<std::uint32_t>(prior_rows * 128 * sizeof(float))};
                const auto pwc_ctrl = phaseKernargField<
                    Inv, decltype(qwen4exp::QwenSparseWorkCounterRow::control),
                    offsetof(Inv, prior_work_counters) + offsetof(qwen4exp::QwenSparseWorkCounterRow, control)>();
                const auto pwc_words = phaseKernargField<
                    Inv, decltype(qwen4exp::QwenSparseWorkCounterRow::words),
                    offsetof(Inv, prior_work_counters) + offsetof(qwen4exp::QwenSparseWorkCounterRow, words)>();
                addWorkCounterChecked1024(pwc_ctrl, pwc_words, qwen4exp::QwenSparseWorkCounter::PriorHeader, 16u);
                addWorkCounterChecked1024(
                    pwc_ctrl, pwc_words, qwen4exp::QwenSparseWorkCounter::PriorPayload,
                    static_cast<std::uint64_t>(prior_rows) * 128u * sizeof(float));
            }
        }
        if (live == 0 && phaseKernargField<Inv, bool, offsetof(Inv, has_retain_candidates)>() && local_tid == 0)
        {
            auto *ret_bytes0 = phaseKernargField<Inv, std::uint64_t *, offsetof(Inv, retained_copied_bytes)>();
            if (ret_bytes0)
                *ret_bytes0 = 0u;
        }
    }
#endif

    template <int HcCB, int QkvCB>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierQSAPreCompact8Kernel(GroupedVerifierQSAPreInvocation inv)
    {
        static_assert(HcCB == 19, "Compact8 QSA Pre requires Q8_0 HC prefix");
        static_assert(fast_cb::kHasFastPath<QkvCB>, "Compact8 QSA Pre requires fast QKV codebook");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int R = 320;
        constexpr int kGrid = 60;
        using Inv = GroupedVerifierQSAPreInvocation;
        __shared__ VerifierQSA1024Shared shared;

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;

        if (__builtin_expect(live > 0, 1))
        {
            std::size_t tail_off = 0;
            const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, inv.row_capacity, H, R, tail_off);
            unsigned barrier_phase = 0u;

            // Phases 1-3: 100%-0-ULP Compact8 HC Prefix -> mixed_out + mixed_q8
            //             (FP32 Injection deferred to Phase 5 idle waves 4..7; Step-0 replay/snapshot
            //              deferred to Phase 5 idle waves 12..13 of CTA 0 -> 0 us barrier skew!)
            executeVerifierHCPrefix1024Compact8<true, false, true>(inv.hc, hc_sc, live, shared.prefix, barrier_phase);

            // Phase 4: Q/K/V + BF16 Indexer Key (and optional Query when ranking active)
            const int q_stride = __builtin_amdgcn_readfirstlane(inv.local_q_heads * 256);
            const int kv_stride = __builtin_amdgcn_readfirstlane(inv.local_kv_heads * 256);
            const int wq_n = __builtin_amdgcn_readfirstlane(inv.wq.n);
            auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
            auto *lds_fold = reinterpret_cast<float *>(lds_raw + kDense1024FoldOffBytes);
            auto *s_qh_lut = reinterpret_cast<std::uint32_t *>(lds_raw + 25600u); // inside 1 KB pad before 26,624!

            if constexpr (QkvCB == 19 || QkvCB == 8)
            {
                const bool is_fast_4096 =
                    (wq_n == 3072 && kv_stride == 512 &&
                     inv.wq.k_partitions == 16 && inv.wk.k_partitions == 16 && inv.wv.k_partitions == 16);
                if (__builtin_expect(is_fast_4096, 1))
                {
                    using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));
                    using u32x2 = std::uint32_t __attribute__((ext_vector_type(2)));
                    auto *lds_q8 = reinterpret_cast<std::int8_t *>(lds_raw);
                    auto *lds_meta = reinterpret_cast<float2 *>(lds_raw + align64(static_cast<std::size_t>(live) * H));

                    const bool p1_is_q = (bid < 48);
                    const bool p1_is_k = (!p1_is_q && bid < 56);
                    const int p1_c0 = p1_is_q ? (bid << 6) : (p1_is_k ? ((bid - 48) << 6) : ((bid - 56) << 6));
                    const std::uint32_t p1_n = p1_is_q ? 3072u : 512u;
                    const auto p1_up = fast_cb::hoistUniformPlanes(
                        p1_is_q ? inv.wq.quantised : (p1_is_k ? inv.wk.quantised : inv.wv.quantised), p1_n);
                    const int b0 = wave * 5;
                    const std::uint32_t col_u = static_cast<std::uint32_t>(p1_c0 + lane);
                    const bool odd_col = (col_u & 1u) != 0u;
                    const bool fast_q6 = (QkvCB == 8) && (p1_up.is_sb != 0u) && (p1_up.code_shift == 0u);
                    const auto r_wp = fast_cb::makeSlcBufferRsrc(p1_up.payload);
                    const auto r_ws = fast_cb::makeSlcBufferRsrc(p1_up.scales);

                    auto ld8 = [&](int bk, uint4 &w0, uint4 &w1, std::uint32_t &sw) __attribute__((always_inline)) {
                        const std::uint32_t ro = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(bk)) * p1_n;
                        const auto a = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>(col_u << 5u), static_cast<int>(ro << 5u), 2));
                        const auto b = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>((col_u << 5u) | 16u), static_cast<int>(ro << 5u), 2));
                        w0 = make_uint4(a[0], a[1], a[2], a[3]);
                        w1 = make_uint4(b[0], b[1], b[2], b[3]);
                        sw = static_cast<std::uint32_t>(
                            __builtin_amdgcn_raw_buffer_load_b32(r_ws, static_cast<int>((col_u & ~1u) << 1u), static_cast<int>(ro << 1u), 0));
                    };
                    auto ld6 = [&](int bk, uint4 &p0v, uint2 &p1v, std::uint32_t &sw) __attribute__((always_inline)) {
                        const std::uint32_t ro = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(bk)) * p1_n;
                        const auto a = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>(col_u * 24u), static_cast<int>(ro * 24u), 2));
                        const auto b = __builtin_bit_cast(
                            u32x2, __builtin_amdgcn_raw_buffer_load_b64(r_wp, static_cast<int>(col_u * 24u + 16u), static_cast<int>(ro * 24u), 2));
                        p0v = make_uint4(a[0], a[1], a[2], a[3]);
                        p1v = make_uint2(b[0], b[1]);
                        sw = static_cast<std::uint32_t>(
                            __builtin_amdgcn_raw_buffer_load_b32(r_ws, static_cast<int>((col_u & ~1u) << 1u), static_cast<int>(ro << 1u), 2));
                    };

                    // OvlpLd0: stage mixed_q8/meta + init Q6_K high-bit LUT + prefetch df0/df1 & block b0!
                    const int q8_u4 = (live * H) >> 4;
                    const int meta_u4 = (live * 80) >> 1;
                    uint4 v0{}, v1{}, vm{};
                    const auto *sq = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(hc_sc.mixed_q8));
                    const auto *sm = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(hc_sc.mixed_meta));
                    if (tid < q8_u4) v0 = fast_cb::loadG4<false>(sq + tid);
                    if (tid + 1024 < q8_u4) v1 = fast_cb::loadG4<false>(sq + tid + 1024);
                    if (tid < meta_u4) vm = fast_cb::loadG4<false>(sm + tid);

                    uint4 w0A{}, w1A{}, w0B{}, w1B{};
                    uint2 q6p1A{}, q6p1B{};
                    std::uint32_t sA = 0u, sB = 0u;
                    std::uint16_t rdf0 = 0u, rdf1 = 0u;
                    std::uint32_t sb0 = 0u;
                    bool two_sb = false;
                    if constexpr (QkvCB == 8)
                    {
                        initQ6KHighBitLut256(s_qh_lut, tid);
                        if (__builtin_expect(fast_q6, 1))
                        {
                            sb0 = (static_cast<std::uint32_t>(b0) + p1_up.sb_phase) >> 3u;
                            const std::uint32_t sb1 = (static_cast<std::uint32_t>(b0 + 4) + p1_up.sb_phase) >> 3u;
                            two_sb = (sb1 != sb0);
                            const auto r_wm = fast_cb::makeSlcBufferRsrc(p1_up.mins);
                            rdf0 = fast_cb::loadBufL1D16(r_wm, (sb0 * p1_n + col_u) << 1u);
                            if (two_sb)
                                rdf1 = fast_cb::loadBufL1D16(r_wm, (sb1 * p1_n + col_u) << 1u);
                        }
                    }
                    if (tid < q8_u4) reinterpret_cast<uint4 *>(lds_q8)[tid] = v0;
                    if (tid + 1024 < q8_u4) reinterpret_cast<uint4 *>(lds_q8)[tid + 1024] = v1;
                    if (tid < meta_u4) reinterpret_cast<uint4 *>(lds_meta)[tid] = vm;
                    if constexpr (QkvCB == 19)
                    {
                        if (__builtin_expect(live == 8, 1))
                            ld8(b0, w0A, w1A, sA);
                    }
                    else
                    {
                        if (__builtin_expect(live == 8 && fast_q6, 1))
                            ld6(b0, w0A, q6p1A, sA);
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_q8);

                    // Pass 1: 60 CTAs x 64/64 FULL LANES = 3,840 cols (TruePP2 + Row8 cross-row LDS prefetch)
                    {
                        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                        if constexpr (QkvCB == 19)
                        {
                            auto dsc = [&](std::uint32_t sw) __attribute__((always_inline)) -> float {
                                return __half2float(__ushort_as_half(
                                    odd_col ? static_cast<std::uint16_t>(sw >> 16u) : static_cast<std::uint16_t>(sw & 0xFFFFu)));
                            };
                            if (__builtin_expect(live == 8, 1))
                            {
#pragma unroll 1
                                for (int i = 0; i < 4; i += 2)
                                {
                                    ld8(b0 + i + 1, w0B, w1B, sB);
                                    accumQ8Row8Exact(b0 + i, 80, lds_q8_i4, lds_meta, w0A, w1A, dsc(sA),
                                                     a0, a1, a2, a3, a4, a5, a6, a7);
                                    ld8(b0 + i + 2, w0A, w1A, sA);
                                    accumQ8Row8Exact(b0 + i + 1, 80, lds_q8_i4, lds_meta, w0B, w1B, dsc(sB),
                                                     a0, a1, a2, a3, a4, a5, a6, a7);
                                }
                                accumQ8Row8Exact(b0 + 4, 80, lds_q8_i4, lds_meta, w0A, w1A, dsc(sA),
                                                 a0, a1, a2, a3, a4, a5, a6, a7);
                            }
                            else
                            {
#pragma unroll 1
                                for (int bk = b0; bk < b0 + 5; ++bk)
                                {
                                    ld8(bk, w0A, w1A, sA);
                                    const float wsf = dsc(sA);
                                    auto doR = [&](int r, float &acc) __attribute__((always_inline)) {
                                        if (r >= live) return;
                                        const int idx = r * 80 + bk;
                                        const int4 x0 = lds_q8_i4[idx * 2], x1 = lds_q8_i4[idx * 2 + 1];
                                        int d0 = rocm_integer_contract::signedDot4(x0.x, static_cast<int>(w0A.x), 0);
                                        int d1 = rocm_integer_contract::signedDot4(x1.x, static_cast<int>(w1A.x), 0);
                                        d0 = rocm_integer_contract::signedDot4(x0.y, static_cast<int>(w0A.y), d0);
                                        d1 = rocm_integer_contract::signedDot4(x1.y, static_cast<int>(w1A.y), d1);
                                        d0 = rocm_integer_contract::signedDot4(x0.z, static_cast<int>(w0A.z), d0);
                                        d1 = rocm_integer_contract::signedDot4(x1.z, static_cast<int>(w1A.z), d1);
                                        d0 = rocm_integer_contract::signedDot4(x0.w, static_cast<int>(w0A.w), d0);
                                        d1 = rocm_integer_contract::signedDot4(x1.w, static_cast<int>(w1A.w), d1);
                                        acc = device_fp32_contract::add(
                                            acc, device_native_quantised_contract::singleScaleBlock(d0 + d1, wsf, lds_meta[idx].x));
                                    };
                                    doR(0, a0); doR(1, a1); doR(2, a2); doR(3, a3);
                                    doR(4, a4); doR(5, a5); doR(6, a6); doR(7, a7);
                                }
                            }
                        }
                        else if (__builtin_expect(fast_q6, 1))
                        {
                            const float df0 = __half2float(__ushort_as_half(rdf0));
                            const float df1 = two_sb ? __half2float(__ushort_as_half(rdf1)) : df0;
                            auto decode6 = [&](int bk, const uint4 &p0v, const uint2 &p1v, std::uint32_t sw,
                                               std::int32_t &w0, std::int32_t &w1, std::int32_t &w2, std::int32_t &w3,
                                               std::int32_t &w4, std::int32_t &w5, std::int32_t &w6, std::int32_t &w7,
                                               float &s_lo, float &s_hi) __attribute__((always_inline)) {
                                const std::uint16_t cw = odd_col ? static_cast<std::uint16_t>(sw >> 16u)
                                                                 : static_cast<std::uint16_t>(sw & 0xFFFFu);
                                w0 = static_cast<std::int32_t>((p0v.x & 0x0F0F0F0Fu) | s_qh_lut[p1v.x & 0xFFu]);
                                w1 = static_cast<std::int32_t>((p0v.y & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 8u) & 0xFFu]);
                                w2 = static_cast<std::int32_t>((p0v.z & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 16u) & 0xFFu]);
                                w3 = static_cast<std::int32_t>((p0v.w & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 24u) & 0xFFu]);
                                w4 = static_cast<std::int32_t>(((p0v.x >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[p1v.y & 0xFFu]);
                                w5 = static_cast<std::int32_t>(((p0v.y >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 8u) & 0xFFu]);
                                w6 = static_cast<std::int32_t>(((p0v.z >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 16u) & 0xFFu]);
                                w7 = static_cast<std::int32_t>(((p0v.w >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 24u) & 0xFFu]);
                                const float df = (((static_cast<std::uint32_t>(bk) + p1_up.sb_phase) >> 3u) == sb0) ? df0 : df1;
                                s_lo = device_fp32_contract::multiply(
                                    df, static_cast<float>(::llaminar2::native_quantised_q6_scale::low(cw)));
                                s_hi = device_fp32_contract::multiply(
                                    df, static_cast<float>(::llaminar2::native_quantised_q6_scale::high(cw)));
                            };
                            if (__builtin_expect(live == 8, 1))
                            {
                                auto cs6 = [&](int bk, const uint4 &p0v, const uint2 &p1v, std::uint32_t sw) __attribute__((always_inline)) {
                                    std::int32_t w0, w1, w2, w3, w4, w5, w6, w7;
                                    float s_lo, s_hi;
                                    decode6(bk, p0v, p1v, sw, w0, w1, w2, w3, w4, w5, w6, w7, s_lo, s_hi);
                                    accumQ6KRow8Exact(bk, 80, lds_q8_i4, lds_meta,
                                                      w0, w1, w2, w3, w4, w5, w6, w7, s_lo, s_hi,
                                                      a0, a1, a2, a3, a4, a5, a6, a7);
                                };
#pragma unroll 1
                                for (int i = 0; i < 4; i += 2)
                                {
                                    ld6(b0 + i + 1, w0B, q6p1B, sB);
                                    cs6(b0 + i, w0A, q6p1A, sA);
                                    ld6(b0 + i + 2, w0A, q6p1A, sA);
                                    cs6(b0 + i + 1, w0B, q6p1B, sB);
                                }
                                cs6(b0 + 4, w0A, q6p1A, sA);
                            }
                            else
                            {
#pragma unroll 1
                                for (int bk = b0; bk < b0 + 5; ++bk)
                                {
                                    ld6(bk, w0A, q6p1A, sA);
                                    std::int32_t w0, w1, w2, w3, w4, w5, w6, w7;
                                    float s_lo, s_hi;
                                    decode6(bk, w0A, q6p1A, sA, w0, w1, w2, w3, w4, w5, w6, w7, s_lo, s_hi);
                                    auto doR = [&](int r, float &acc) __attribute__((always_inline)) {
                                        if (r >= live) return;
                                        const int idx = r * 80 + bk;
                                        const int4 x0 = lds_q8_i4[idx * 2], x1 = lds_q8_i4[idx * 2 + 1];
                                        int d0 = rocm_integer_contract::signedDot4(x0.x, w0, 0);
                                        int d1 = rocm_integer_contract::signedDot4(x1.x, w4, 0);
                                        d0 = rocm_integer_contract::signedDot4(x0.y, w1, d0);
                                        d1 = rocm_integer_contract::signedDot4(x1.y, w5, d1);
                                        d0 = rocm_integer_contract::signedDot4(x0.z, w2, d0);
                                        d1 = rocm_integer_contract::signedDot4(x1.z, w6, d1);
                                        d0 = rocm_integer_contract::signedDot4(x0.w, w3, d0);
                                        d1 = rocm_integer_contract::signedDot4(x1.w, w7, d1);
                                        acc = device_fp32_contract::add(
                                            acc, device_native_quantised_contract::dualScaleBlock(d0, d1, s_lo, s_hi, lds_meta[idx].x));
                                    };
                                    doR(0, a0); doR(1, a1); doR(2, a2); doR(3, a3);
                                    doR(4, a4); doR(5, a5); doR(6, a6); doR(7, a7);
                                }
                            }
                        }
                        else
                        {
                            const NativeEmbeddingIQTables empty_iq{};
                            rocm_q8_residual::NativeDecoder dec(empty_iq);
                            const fast_cb::HoistedSuperblock dummy{};
#pragma unroll 1
                            for (int bk = b0; bk < b0 + 5; ++bk)
                            {
                                const auto raw = fast_cb::prefetchFastBlock<8, true, 0>(p1_up, static_cast<std::uint32_t>(bk), col_u);
                                std::int32_t w[8];
                                float s_lo = 0.0f, s_hi = 0.0f;
                                fast_cb::decodeFastBlock<8, 0>(
                                    raw, p1_up, static_cast<std::uint32_t>(bk) * p1_n + col_u, dec, nullptr, nullptr,
                                    w, s_lo, s_hi, static_cast<std::uint32_t>(bk), dummy);
                                auto doR = [&](int r, float &acc) __attribute__((always_inline)) {
                                    if (r >= live) return;
                                    const int idx = r * 80 + bk;
                                    acc = fast_cb::accumulateFastBlockSingleRow<8>(
                                        acc, w, s_lo, s_hi, lds_q8_i4[idx * 2], lds_q8_i4[idx * 2 + 1], lds_meta[idx]);
                                };
                                doR(0, a0); doR(1, a1); doR(2, a2); doR(3, a3);
                                doR(4, a4); doR(5, a5); doR(6, a6); doR(7, a7);
                            }
                        }
                        float *dst = lds_fold + wave * 64 + lane;
                        if (0 < live) dst[0 * 1024] = a0;
                        if (1 < live) dst[1 * 1024] = a1;
                        if (2 < live) dst[2 * 1024] = a2;
                        if (3 < live) dst[3 * 1024] = a3;
                        if (4 < live) dst[4 * 1024] = a4;
                        if (5 < live) dst[5 * 1024] = a5;
                        if (6 < live) dst[6 * 1024] = a6;
                        if (7 < live) dst[7 * 1024] = a7;
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }

                    // Pass 1 ascending K-partition fold (`0..15`)
                    if (wave < live)
                    {
                        const float *fp = lds_fold + wave * 1024 + lane;
                        float sum = 0.0f;
#pragma unroll
                        for (int pi = 0; pi < 16; pi += 4)
                        {
                            float fv0 = fp[(pi + 0) * 64], fv1 = fp[(pi + 1) * 64];
                            float fv2 = fp[(pi + 2) * 64], fv3 = fp[(pi + 3) * 64];
                            asm volatile("" : "+v"(fv0), "+v"(fv1), "+v"(fv2), "+v"(fv3));
                            sum = device_fp32_contract::add(sum, fv0);
                            sum = device_fp32_contract::add(sum, fv1);
                            sum = device_fp32_contract::add(sum, fv2);
                            sum = device_fp32_contract::add(sum, fv3);
                        }
                        const int col = p1_c0 + lane;
                        if (p1_is_q)
                        {
                            const int head = col >> 9;
                            const int local = col & 511;
                            const std::size_t dst_off =
                                static_cast<std::size_t>(wave) * static_cast<std::size_t>(q_stride) +
                                static_cast<std::size_t>(head) * 256u +
                                static_cast<std::size_t>(local & 255);
                            if (local < 256)
                                inv.Q_out[dst_off] = sum;
                            else
                                inv.fa_gate_out[dst_off] = sum;
                        }
                        else
                        {
                            float *dst = p1_is_k ? inv.K_out : inv.V_out;
                            dst[static_cast<std::size_t>(wave) * 512u + static_cast<std::size_t>(col)] = sum;
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    // Simultaneous 60-CU Pass 2 (`UltraSplit60`, 0 extra LDS = 61,440 B!):
                    //   - CTAs 0..31  compute remainder V (`256` cols = `8` cols/CTA exact, `64/64` full lanes:
                    //     `8 rows x 8 cols = 64`), then CTAs 0..3 compute tail `qsa_key` cols `112..127`.
                    //   - CTAs 32..59 compute `qsa_key` cols `0..111` (`28 x 4` cols) in parallel!
                    //   - Both fuse optional `retained_raw_key_out` write directly with `raw_key_out`.
                    float *ret_out = phaseKernargField<Inv, bool, offsetof(Inv, has_retain_candidates)>()
                        ? phaseKernargField<Inv, float *, offsetof(Inv, retained_raw_key_out)>()
                        : nullptr;
                    if (bid < 32)
                    {
                        const int tc0 = 256 + (bid << 3);
                        const auto up_v = fast_cb::hoistUniformPlanes(inv.wv.quantised, 512u);
                        const int r = lane >> 3;
                        const int cl = lane & 7;
                        if (r < live)
                        {
                            const std::uint32_t vcu = static_cast<std::uint32_t>(tc0 + cl);
                            const bool vodd = (vcu & 1u) != 0u;
                            const auto vrwp = fast_cb::makeSlcBufferRsrc(up_v.payload);
                            const auto vrws = fast_cb::makeSlcBufferRsrc(up_v.scales);
                            float acc = 0.0f;
                            if constexpr (QkvCB == 19)
                            {
                                auto ld = [&](int bk, uint4 &w0, uint4 &w1, std::uint32_t &sw) __attribute__((always_inline)) {
                                    const std::uint32_t ro = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(bk)) * 512u;
                                    const auto a = __builtin_bit_cast(
                                        u32x4, __builtin_amdgcn_raw_buffer_load_b128(vrwp, static_cast<int>(vcu << 5u), static_cast<int>(ro << 5u), 0));
                                    const auto b = __builtin_bit_cast(
                                        u32x4, __builtin_amdgcn_raw_buffer_load_b128(vrwp, static_cast<int>((vcu << 5u) | 16u), static_cast<int>(ro << 5u), 0));
                                    w0 = make_uint4(a[0], a[1], a[2], a[3]);
                                    w1 = make_uint4(b[0], b[1], b[2], b[3]);
                                    sw = static_cast<std::uint32_t>(
                                        __builtin_amdgcn_raw_buffer_load_b32(vrws, static_cast<int>((vcu & ~1u) << 1u), static_cast<int>(ro << 1u), 0));
                                };
                                auto cs = [&](int bk, const uint4 &w0, const uint4 &w1, std::uint32_t sw) __attribute__((always_inline)) {
                                    const int idx = r * 80 + bk;
                                    const int4 x0 = lds_q8_i4[idx * 2], x1 = lds_q8_i4[idx * 2 + 1];
                                    int d0 = rocm_integer_contract::signedDot4(x0.x, static_cast<int>(w0.x), 0);
                                    int d1 = rocm_integer_contract::signedDot4(x1.x, static_cast<int>(w1.x), 0);
                                    d0 = rocm_integer_contract::signedDot4(x0.y, static_cast<int>(w0.y), d0);
                                    d1 = rocm_integer_contract::signedDot4(x1.y, static_cast<int>(w1.y), d1);
                                    d0 = rocm_integer_contract::signedDot4(x0.z, static_cast<int>(w0.z), d0);
                                    d1 = rocm_integer_contract::signedDot4(x1.z, static_cast<int>(w1.z), d1);
                                    d0 = rocm_integer_contract::signedDot4(x0.w, static_cast<int>(w0.w), d0);
                                    d1 = rocm_integer_contract::signedDot4(x1.w, static_cast<int>(w1.w), d1);
                                    const float ws = __half2float(__ushort_as_half(
                                        vodd ? static_cast<std::uint16_t>(sw >> 16u) : static_cast<std::uint16_t>(sw & 0xFFFFu)));
                                    acc = device_fp32_contract::add(
                                        acc, device_native_quantised_contract::singleScaleBlock(d0 + d1, ws, lds_meta[idx].x));
                                };
                                uint4 wa0{}, wa1{}, wb0{}, wb1{};
                                std::uint32_t sa = 0u, sb = 0u;
                                ld(b0, wa0, wa1, sa);
#pragma unroll 1
                                for (int i = 0; i < 4; i += 2)
                                {
                                    ld(b0 + i + 1, wb0, wb1, sb); cs(b0 + i, wa0, wa1, sa);
                                    ld(b0 + i + 2, wa0, wa1, sa); cs(b0 + i + 1, wb0, wb1, sb);
                                }
                                cs(b0 + 4, wa0, wa1, sa);
                            }
                            else if (__builtin_expect(up_v.is_sb != 0u && up_v.code_shift == 0u, 1))
                            {
                                const std::uint32_t vsb0 = (static_cast<std::uint32_t>(b0) + up_v.sb_phase) >> 3u;
                                const std::uint32_t vsb1 = (static_cast<std::uint32_t>(b0 + 4) + up_v.sb_phase) >> 3u;
                                const bool vtsb = (vsb1 != vsb0);
                                const auto vrwm = fast_cb::makeSlcBufferRsrc(up_v.mins);
                                const std::uint16_t vrd0 = fast_cb::loadBufL1D16(vrwm, (vsb0 * 512u + vcu) << 1u);
                                const std::uint16_t vrd1 = vtsb ? fast_cb::loadBufL1D16(vrwm, (vsb1 * 512u + vcu) << 1u) : 0u;
                                const float vd0 = __half2float(__ushort_as_half(vrd0));
                                const float vd1 = vtsb ? __half2float(__ushort_as_half(vrd1)) : vd0;
#pragma unroll 1
                                for (int bk = b0; bk < b0 + 5; ++bk)
                                {
                                    const std::uint32_t ro = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(bk)) * 512u;
                                    const auto p0 = __builtin_bit_cast(
                                        u32x4, __builtin_amdgcn_raw_buffer_load_b128(vrwp, static_cast<int>(vcu * 24u), static_cast<int>(ro * 24u), 0));
                                    const auto p1 = __builtin_bit_cast(
                                        u32x2, __builtin_amdgcn_raw_buffer_load_b64(vrwp, static_cast<int>(vcu * 24u + 16u), static_cast<int>(ro * 24u), 0));
                                    const auto sw = static_cast<std::uint32_t>(
                                        __builtin_amdgcn_raw_buffer_load_b32(vrws, static_cast<int>((vcu & ~1u) << 1u), static_cast<int>(ro << 1u), 0));
                                    const std::uint16_t cw = vodd ? static_cast<std::uint16_t>(sw >> 16u)
                                                                  : static_cast<std::uint16_t>(sw & 0xFFFFu);
                                    const float df = (((static_cast<std::uint32_t>(bk) + up_v.sb_phase) >> 3u) == vsb0) ? vd0 : vd1;
                                    const float s_lo = device_fp32_contract::multiply(
                                        df, static_cast<float>(::llaminar2::native_quantised_q6_scale::low(cw)));
                                    const float s_hi = device_fp32_contract::multiply(
                                        df, static_cast<float>(::llaminar2::native_quantised_q6_scale::high(cw)));
                                    const int idx = r * 80 + bk;
                                    const int4 x0 = lds_q8_i4[idx * 2], x1 = lds_q8_i4[idx * 2 + 1];
                                    int d0 = rocm_integer_contract::signedDot4(x0.x, static_cast<int>((p0[0] & 0x0F0F0F0Fu) | s_qh_lut[p1[0] & 0xFFu]), 0);
                                    int d1 = rocm_integer_contract::signedDot4(x1.x, static_cast<int>(((p0[0] >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[p1[1] & 0xFFu]), 0);
                                    d0 = rocm_integer_contract::signedDot4(x0.y, static_cast<int>((p0[1] & 0x0F0F0F0Fu) | s_qh_lut[(p1[0] >> 8u) & 0xFFu]), d0);
                                    d1 = rocm_integer_contract::signedDot4(x1.y, static_cast<int>(((p0[1] >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1[1] >> 8u) & 0xFFu]), d1);
                                    d0 = rocm_integer_contract::signedDot4(x0.z, static_cast<int>((p0[2] & 0x0F0F0F0Fu) | s_qh_lut[(p1[0] >> 16u) & 0xFFu]), d0);
                                    d1 = rocm_integer_contract::signedDot4(x1.z, static_cast<int>(((p0[2] >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1[1] >> 16u) & 0xFFu]), d1);
                                    d0 = rocm_integer_contract::signedDot4(x0.w, static_cast<int>((p0[3] & 0x0F0F0F0Fu) | s_qh_lut[(p1[0] >> 24u) & 0xFFu]), d0);
                                    d1 = rocm_integer_contract::signedDot4(x1.w, static_cast<int>(((p0[3] >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1[1] >> 24u) & 0xFFu]), d1);
                                    acc = device_fp32_contract::add(
                                        acc, device_native_quantised_contract::dualScaleBlock(d0, d1, s_lo, s_hi, lds_meta[idx].x));
                                }
                            }
                            else
                            {
                                const NativeEmbeddingIQTables empty_iq{};
                                rocm_q8_residual::NativeDecoder dec(empty_iq);
                                const fast_cb::HoistedSuperblock dummy{};
#pragma unroll 1
                                for (int bk = b0; bk < b0 + 5; ++bk)
                                {
                                    const auto raw = fast_cb::prefetchFastBlock<8, true, 0>(up_v, static_cast<std::uint32_t>(bk), vcu);
                                    std::int32_t w[8];
                                    float s_lo = 0.0f, s_hi = 0.0f;
                                    fast_cb::decodeFastBlock<8, 0>(
                                        raw, up_v, static_cast<std::uint32_t>(bk) * 512u + vcu, dec, nullptr, nullptr,
                                        w, s_lo, s_hi, static_cast<std::uint32_t>(bk), dummy);
                                    const int idx = r * 80 + bk;
                                    acc = fast_cb::accumulateFastBlockSingleRow<8>(
                                        acc, w, s_lo, s_hi, lds_q8_i4[idx * 2], lds_q8_i4[idx * 2 + 1], lds_meta[idx]);
                                }
                            }
                            lds_fold[r * 128 + wave * 8 + cl] = acc;
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        if (tid < live * 8)
                        {
                            const int rr = tid >> 3;
                            const int cl = tid & 7;
                            const float *fp = lds_fold + rr * 128 + cl;
                            float sum = 0.0f;
#pragma unroll
                            for (int pi = 0; pi < 16; pi += 4)
                            {
                                float fv0 = fp[(pi + 0) * 8], fv1 = fp[(pi + 1) * 8];
                                float fv2 = fp[(pi + 2) * 8], fv3 = fp[(pi + 3) * 8];
                                asm volatile("" : "+v"(fv0), "+v"(fv1), "+v"(fv2), "+v"(fv3));
                                sum = device_fp32_contract::add(sum, fv0);
                                sum = device_fp32_contract::add(sum, fv1);
                                sum = device_fp32_contract::add(sum, fv2);
                                sum = device_fp32_contract::add(sum, fv3);
                            }
                            inv.V_out[static_cast<std::size_t>(rr) * 512u + static_cast<std::size_t>(tc0 + cl)] = sum;
                        }
                    }
                    else
                    {
                        // 28 CTAs (bid 32..59) cover all 128 qsa_key cols in ONE simultaneous pass
                        // (16 CTAs x 5 cols + 12 CTAs x 4 cols = 128), eliminating the serial tail on CTAs 0..3!
                        static_assert(sizeof(shared.prefix) >= 5u * 8u * 256u * sizeof(float),
                                      "5-col BF16 reduction requires 40 KiB shared.prefix");
                        const int kb_id = bid - 32;
                        const int kc0 = __builtin_amdgcn_readfirstlane((kb_id * 128) / 28);
                        const int kc1 = __builtin_amdgcn_readfirstlane(((kb_id + 1) * 128) / 28);
                        floatingProj4Cols8RowsBF16Compact8(
                            inv.qsa_key.floating_weights, 128, kc0, live,
                            inv.hc.mixed_out, inv.raw_key_out, shared.prefix, ret_out, kc1 - kc0);
                    }

                    const bool run_query =
                        inv.has_query_proj &&
                        (!inv.query_ranking_only_guard ||
                         (__builtin_amdgcn_readfirstlane(*inv.d_cached_tokens) + live >
                          qwen4exp::QwenSparseFirstRankingLogicalRow));
                    if (__builtin_expect(run_query, 0))
                    {
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        for (int bt = bid; bt < 128; bt += kGrid)
                        {
                            floatingProj4Cols8RowsBF16Compact8(
                                inv.qsa_query.floating_weights, 512, bt << 2, live,
                                inv.hc.mixed_out, inv.query_out, shared.prefix);
                            if (bt + kGrid < 128)
                                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        }
                    }
                }
                else
                {
                    // L1I-compact general-shape path (arbitrary TP width, k_partitions = 1..16, n_tot <= 5120)
                    std::int8_t *lds_q8 = nullptr;
                    float2 *lds_meta = nullptr;
                    stageActQ8Chunk1024(hc_sc.mixed_q8, hc_sc.mixed_meta, 0, live, H, lds_raw, lds_q8, lds_meta);
                    const auto *q8i4 = reinterpret_cast<const int4 *>(lds_q8);
                    const NativeEmbeddingIQTables empty_iq{};
                    rocm_q8_residual::NativeDecoder dec(empty_iq);
                    const fast_cb::HoistedSuperblock dummy{};
                    const int n_tot = wq_n + (kv_stride << 1);
                    const int c0 = __builtin_amdgcn_readfirstlane((bid * n_tot) / kGrid);
                    const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * n_tot) / kGrid);
#pragma unroll 1
                    for (int gc = c0; gc < c1; ++gc)
                    {
                        const bool is_q = (gc < wq_n);
                        const bool is_k = (!is_q && gc < wq_n + kv_stride);
                        const int col = is_q ? gc : (is_k ? (gc - wq_n) : (gc - wq_n - kv_stride));
                        const int my_n = is_q ? wq_n : kv_stride;
                        const auto &op = is_q ? inv.wq : (is_k ? inv.wk : inv.wv);
                        const auto up = fast_cb::hoistUniformPlanes(op.quantised, static_cast<std::uint32_t>(my_n));
                        const int kb = __builtin_amdgcn_readfirstlane(
                            (op.k_partitions > 0) ? ((op.k_partitions > 80) ? 80 : op.k_partitions) : 1);
                        const int bpp = __builtin_amdgcn_readfirstlane((80 + kb - 1) / kb);
                        const int actual_parts = __builtin_amdgcn_readfirstlane((80 + bpp - 1) / bpp);
                        if (wave < actual_parts && lane < live)
                        {
                            const int b0_g = wave * bpp;
                            const int b1_g = (b0_g + bpp < 80) ? (b0_g + bpp) : 80;
                            float acc = 0.0f;
#pragma unroll 1
                            for (int b = b0_g; b < b1_g; ++b)
                            {
                                const auto raw = fast_cb::prefetchFastBlock<QkvCB, true, 0>(
                                    up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                                std::int32_t w[8];
                                float s_lo = 0.0f, s_hi = 0.0f;
                                fast_cb::decodeFastBlock<QkvCB, 0>(
                                    raw, up, static_cast<std::uint32_t>(b) * static_cast<std::uint32_t>(my_n) +
                                    static_cast<std::uint32_t>(col),
                                    dec, nullptr, nullptr, w, s_lo, s_hi, static_cast<std::uint32_t>(b), dummy);
                                const int idx = lane * 80 + b;
                                acc = fast_cb::accumulateFastBlockSingleRow<QkvCB>(
                                    acc, w, s_lo, s_hi, q8i4[idx * 2], q8i4[idx * 2 + 1], lds_meta[idx]);
                            }
                            lds_fold[lane * 16 + wave] = acc;
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        if (tid < live)
                        {
                            float sum = 0.0f;
                            for (int pi = 0; pi < actual_parts; ++pi)
                                sum = device_fp32_contract::add(sum, lds_fold[tid * 16 + pi]);
                            if (is_q)
                            {
                                const int head = col >> 9;
                                const int local = col & 511;
                                const std::size_t dst_off =
                                    static_cast<std::size_t>(tid) * static_cast<std::size_t>(q_stride) +
                                    static_cast<std::size_t>(head) * 256u +
                                    static_cast<std::size_t>(local & 255);
                                if (local < 256)
                                    inv.Q_out[dst_off] = sum;
                                else
                                    inv.fa_gate_out[dst_off] = sum;
                            }
                            else
                            {
                                float *dst = is_k ? inv.K_out : inv.V_out;
                                dst[static_cast<std::size_t>(tid) * static_cast<std::size_t>(kv_stride) +
                                    static_cast<std::size_t>(col)] = sum;
                            }
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                    const bool run_query =
                        inv.has_query_proj &&
                        (!inv.query_ranking_only_guard ||
                         (__builtin_amdgcn_readfirstlane(*inv.d_cached_tokens) + live >
                          qwen4exp::QwenSparseFirstRankingLogicalRow));
                    const int t_bf = 32 + (run_query ? 128 : 0);
                    float *ret_out = phaseKernargField<Inv, bool, offsetof(Inv, has_retain_candidates)>()
                        ? phaseKernargField<Inv, float *, offsetof(Inv, retained_raw_key_out)>()
                        : nullptr;
                    for (int bt = bid; bt < t_bf; bt += kGrid)
                    {
                        const bool is_key = (bt < 32);
                        floatingProj4Cols8RowsBF16Compact8(
                            is_key ? inv.qsa_key.floating_weights : inv.qsa_query.floating_weights,
                            is_key ? 128 : 512, (is_key ? bt : (bt - 32)) << 2, live,
                            inv.hc.mixed_out, is_key ? inv.raw_key_out : inv.query_out,
                            shared.prefix, is_key ? ret_out : nullptr);
                        if (bt + kGrid < t_bf)
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                }
            }
            else
            {
                constexpr bool kNeedsIQ = (QkvCB == 12 || QkvCB == 13);
                const NativeEmbeddingIQTables empty_iq{};
                rocm_q8_residual::NativeDecoder decoder(kNeedsIQ ? inv.iq_tables : empty_iq);
                std::int8_t *lds_q8 = nullptr;
                float2 *lds_meta = nullptr;
                stageActQ8Chunk1024(hc_sc.mixed_q8, hc_sc.mixed_meta, 0, live, H, lds_raw, lds_q8, lds_meta);

                const int n_tot = wq_n + (kv_stride << 1);
                const int g_q_est = __builtin_amdgcn_readfirstlane((120 * wq_n + (n_tot >> 1)) / n_tot);
                const int g_kv = __builtin_amdgcn_readfirstlane((120 - g_q_est) >> 1);
                const int g_q = 120 - (g_kv << 1);

                const int grp = __builtin_amdgcn_readfirstlane(wave >> 3); // 0..1
                const int my_gid = (bid << 1) | grp;
                const bool is_q = (my_gid < g_q);
                const bool is_k = (!is_q && my_gid < g_q + g_kv);
                const int my_n = is_q ? wq_n : kv_stride;
                const int local_g = is_q ? my_gid : (is_k ? (my_gid - g_q) : (my_gid - g_q - g_kv));
                const int g_den = is_q ? g_q : g_kv;
                const int c0 = __builtin_amdgcn_readfirstlane((local_g * my_n) / g_den);
                const int c1 = __builtin_amdgcn_readfirstlane(((local_g + 1) * my_n) / g_den);
                fast_cb::UniformMatrixPlanes up{};
                int kp = 1;
                if (is_q)
                {
                    up = fast_cb::hoistUniformPlanes(inv.wq.quantised, static_cast<std::uint32_t>(my_n));
                    kp = __builtin_amdgcn_readfirstlane(inv.wq.k_partitions);
                }
                else if (is_k)
                {
                    up = fast_cb::hoistUniformPlanes(inv.wk.quantised, static_cast<std::uint32_t>(my_n));
                    kp = __builtin_amdgcn_readfirstlane(inv.wk.k_partitions);
                }
                else
                {
                    up = fast_cb::hoistUniformPlanes(inv.wv.quantised, static_cast<std::uint32_t>(my_n));
                    kp = __builtin_amdgcn_readfirstlane(inv.wv.k_partitions);
                }
                auto store_qkv = [&](int row, int col, float val) __attribute__((always_inline)) {
                    if (is_q)
                    {
                        const int head = col >> 9;
                        const int local = col & 511;
                        const std::size_t dst_off =
                            static_cast<std::size_t>(row) * static_cast<std::size_t>(q_stride) +
                            static_cast<std::size_t>(head) * 256u +
                            static_cast<std::size_t>(local & 255);
                        if (local < 256)
                            inv.Q_out[dst_off] = val;
                        else
                            inv.fa_gate_out[dst_off] = val;
                    }
                    else
                    {
                        float *dst = is_k ? inv.K_out : inv.V_out;
                        dst[static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_stride) +
                            static_cast<std::size_t>(col)] = val;
                    }
                };
                denseQuantisedProj2x8Compact8<QkvCB>(
                    up, kp, c0, c1 - c0, live, H, lds_q8, lds_meta, decoder, lds_fold, store_qkv);

                const bool run_query =
                    inv.has_query_proj &&
                    (!inv.query_ranking_only_guard ||
                     (__builtin_amdgcn_readfirstlane(*inv.d_cached_tokens) + live >
                      qwen4exp::QwenSparseFirstRankingLogicalRow));
                const int t_bf = 32 + (run_query ? 128 : 0);
                float *ret_out = phaseKernargField<Inv, bool, offsetof(Inv, has_retain_candidates)>()
                    ? phaseKernargField<Inv, float *, offsetof(Inv, retained_raw_key_out)>()
                    : nullptr;
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                for (int bt = bid; bt < t_bf; bt += kGrid)
                {
                    const bool is_key = (bt < 32);
                    const void *fw = is_key ? inv.qsa_key.floating_weights : inv.qsa_query.floating_weights;
                    float *dst = is_key ? inv.raw_key_out : inv.query_out;
                    const int n_cols = is_key ? 128 : 512;
                    const int bc0 = (is_key ? bt : (bt - 32)) << 2;
                    floatingProj4Cols8RowsBF16Compact8(
                        fw, n_cols, bc0, live, inv.hc.mixed_out, dst, shared.prefix, is_key ? ret_out : nullptr);
                    if (bt + kGrid < t_bf)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }

            if (tid == 0)
                reinterpret_cast<std::uint32_t *>(shared.prefix + 256)[0] = 0u;
            gridBarrier1024<false>(hc_sc.bar, kGrid, barrier_phase, true);

            // Phase 5: 60-CU-Wide Wave64 Q/K RMSNorm + RoPE + FP16 KV Append
            //          || Deferred 4-Wave FP32 Injection (waves 4..7, exclusive use of shared.prefix)
            //          || Deferred Step-0 Replay + SnapshotPrior (CTA 0, waves 12..13, zero LDS)!
            runDeferredFP32Injection4Wave1024(inv.hc, live, shared.prefix);
            {
                const int lqh = __builtin_amdgcn_readfirstlane(
                    phaseKernargField<Inv, int, offsetof(Inv, local_q_heads)>());
                const int lkvh = __builtin_amdgcn_readfirstlane(
                    phaseKernargField<Inv, int, offsetof(Inv, local_kv_heads)>());
                const int total_q_heads = live * lqh;
                const int total_kv_heads = live * lkvh;
                const int total_heads = total_q_heads + total_kv_heads;
                const int ring_head = __builtin_amdgcn_readfirstlane(
                    *phaseKernargField<Inv, const std::int32_t *, offsetof(Inv, d_ring_head)>());
                const int kv_cap = __builtin_amdgcn_readfirstlane(
                    phaseKernargField<Inv, int, offsetof(Inv, kv_token_capacity)>());
                if (ring_head < 0 || ring_head >= kv_cap)
                    __builtin_trap();
                const int q_st = lqh * 256;
                const int kv_st = lkvh * 256;
                for (int base = 0; base < total_heads; base += kGrid * 16)
                {
                    const int task = base + wave * kGrid + bid;
                    if (task < total_heads)
                    {
                        const auto *pos_dev = phaseKernargField<Inv, const std::int32_t *, offsetof(Inv, position_ids_device)>();
                        const int first_pos = phaseKernargField<Inv, int, offsetof(Inv, first_position)>();
                        const float qk_eps = phaseKernargField<Inv, float, offsetof(Inv, qk_norm_eps)>();
                        const int rdim = phaseKernargField<Inv, int, offsetof(Inv, rotary_dim)>();
                        const float neg_log_theta = phaseKernargField<Inv, float, offsetof(Inv, rope_neg_log_theta)>();
                        if (task < total_q_heads)
                        {
                            const int row = task / lqh;
                            const int h = task - row * lqh;
                            const int pos = pos_dev ? pos_dev[row] : (first_pos + row);
                            float *q_head = phaseKernargField<Inv, float *, offsetof(Inv, Q_out)>() +
                                            static_cast<std::size_t>(row) * static_cast<std::size_t>(q_st) +
                                            static_cast<std::size_t>(h) * 256u;
                            qsaNormAndRoPE256Wave64(
                                q_head, phaseKernargField<Inv, const float *, offsetof(Inv, q_norm_gamma)>(),
                                qk_eps, true, pos, rdim, neg_log_theta, false, nullptr, lane);
                        }
                        else
                        {
                            const int kv_task = task - total_q_heads;
                            const int row = kv_task / lkvh;
                            const int kh = kv_task - row * lkvh;
                            const int pos = pos_dev ? pos_dev[row] : (first_pos + row);
                            const int slot = (ring_head + row) % kv_cap;
                            const std::size_t kv_off =
                                static_cast<std::size_t>(slot) *
                                    phaseKernargField<Inv, std::size_t, offsetof(Inv, kv_token_stride_bytes)>() +
                                static_cast<std::size_t>(kh) *
                                    phaseKernargField<Inv, std::size_t, offsetof(Inv, kv_head_stride_bytes)>();
                            float *k_head = phaseKernargField<Inv, float *, offsetof(Inv, K_out)>() +
                                            static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_st) +
                                            static_cast<std::size_t>(kh) * 256u;
                            qsaNormAndRoPE256Wave64(
                                k_head, phaseKernargField<Inv, const float *, offsetof(Inv, k_norm_gamma)>(),
                                qk_eps, !phaseKernargField<Inv, bool, offsetof(Inv, skip_k_rope)>(),
                                pos, rdim, neg_log_theta, true,
                                static_cast<std::uint8_t *>(phaseKernargField<Inv, void *, offsetof(Inv, kv_keys_data)>()) + kv_off,
                                lane);
                            const float *v_head = phaseKernargField<Inv, float *, offsetof(Inv, V_out)>() +
                                                  static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_st) +
                                                  static_cast<std::size_t>(kh) * 256u;
                            const float4 vv = *reinterpret_cast<const float4 *>(v_head + lane * 4);
                            auto *dst_v2 = reinterpret_cast<uint2 *>(
                                               static_cast<std::uint8_t *>(
                                                   phaseKernargField<Inv, void *, offsetof(Inv, kv_values_data)>()) +
                                               kv_off) +
                                           lane;
                            *dst_v2 = make_uint2(packHalf2BitsExact(vv.x, vv.y), packHalf2BitsExact(vv.z, vv.w));
                        }
                    }
                }
            }

            if (bid == 0 && tid == 0 && phaseKernargField<Inv, bool, offsetof(Inv, has_retain_candidates)>())
            {
                const std::uint64_t bytes = static_cast<std::uint64_t>(live * 128) * sizeof(float);
                auto *rcb = phaseKernargField<Inv, std::uint64_t *, offsetof(Inv, retained_copied_bytes)>();
                if (rcb)
                    *rcb = bytes;
                const auto rwc_ctrl = phaseKernargField<
                    Inv, decltype(qwen4exp::QwenSparseWorkCounterRow::control),
                    offsetof(Inv, retain_work_counters) + offsetof(qwen4exp::QwenSparseWorkCounterRow, control)>();
                const auto rwc_words = phaseKernargField<
                    Inv, decltype(qwen4exp::QwenSparseWorkCounterRow::words),
                    offsetof(Inv, retain_work_counters) + offsetof(qwen4exp::QwenSparseWorkCounterRow, words)>();
                addWorkCounterChecked1024(
                    rwc_ctrl, rwc_words, qwen4exp::QwenSparseWorkCounter::CandidatePayload, bytes);
            }
        }
        // Single Step-0 call site (executes immediately when live == 0; overlapped in Phase 5 when live > 0).
        if (__builtin_expect(bid == 0 && wave >= 12 && wave < 14, 0))
            qsaEmitStep0Replay1024(live, tid - 12 * 64);
#else
        (void)inv;
        __builtin_trap();
#endif
    }

    /**
     * @brief L1I-compact MI50 QSA Post megakernel (`M <= 8`, `H = 2560`, `F <= 2560`, `gdim = 60`).
     *
     * Preserves exact in-place `inv.attn_in_out` gating and serial-M1 `0-ULP` ascending fold.
     * Specializes canonical `M = 8, F = 1536, kp = 16` `Q8_0`/`Q6_K` with `OvlpLd0` activation
     * staging, 1 KB `Q6_K` high-bit LDS LUT, uniform SGPR `soff` `TruePP2`, and `accum*Row8Exact`.
     */
    template <int WoCB>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierQSAPostCompact8Kernel(GroupedVerifierQSAPostInvocation inv)
    {
        static_assert(fast_cb::kHasFastPath<WoCB>, "Compact8 QSA Post requires fast Wo codebook");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int kGrid = 60;
        __shared__ alignas(64) std::uint8_t lds_raw[kPrefix1024LdsFloats * sizeof(float)];

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live == 0)
            return;

        auto *raw = static_cast<std::uint8_t *>(inv.scratch);
        auto *bar = reinterpret_cast<std::uint32_t *>(raw);
        std::size_t off = align64(kBarrierBytes);
        auto *attn_q8 = reinterpret_cast<std::int8_t *>(raw + off);
        off += align64(static_cast<std::size_t>(inv.row_capacity) *
                       static_cast<std::size_t>(inv.feature_dim) * sizeof(std::int8_t));
        auto *attn_meta = reinterpret_cast<float2 *>(raw + off);

        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int F = __builtin_amdgcn_readfirstlane(inv.feature_dim);
        unsigned barrier_phase = 0u;

        // Phase 1: 60-CU-Balanced sigmoid(fa_gate) * attn + SingleQ8 (in-place attn_in_out preserved)
        {
            const int total_blocks = live * (F >> 5);
            const int sg = tid >> 5;
            const int wl = tid & 31;
            for (int base = 0; base < total_blocks; base += kGrid * 32)
            {
                const int blk = base + sg * kGrid + bid;
                if (blk < total_blocks)
                {
                    const std::size_t elem = static_cast<std::size_t>(blk) * 32u + static_cast<std::size_t>(wl);
                    const float sig = 1.0f / (1.0f + expf(-inv.fa_gate[elem]));
                    const float gated = sig * inv.attn_in_out[elem];
                    inv.attn_in_out[elem] = gated;
                    quantizeBlock32Exact(gated, attn_q8, attn_meta, elem, static_cast<std::size_t>(blk));
                }
            }
            gridBarrier1024<false>(bar, kGrid, barrier_phase, bid < total_blocks);
        }

        // Phase 2: Single-Pass 1x16w Balanced 42..43 col/CTA Wo [2560, F]
        {
            const int c0 = __builtin_amdgcn_readfirstlane((bid * H) / kGrid);
            const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / kGrid);
            const int cn = c1 - c0;
            const auto up_wo = fast_cb::hoistUniformPlanes(inv.wo.quantised, static_cast<std::uint32_t>(H));
            auto *lds_fold = reinterpret_cast<float *>(lds_raw + kDense1024FoldOffBytes);

            if constexpr (WoCB == 19 || WoCB == 8)
            {
                const bool fast_q6_ok = (WoCB == 19) || (up_wo.is_sb != 0u && up_wo.code_shift == 0u);
                if (__builtin_expect(live == 8 && F == 1536 && inv.wo.k_partitions == 16 && fast_q6_ok, 1))
                {
                    using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));
                    using u32x2 = std::uint32_t __attribute__((ext_vector_type(2)));
                    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
                    const int lane = tid & 63;
                    const int wb = wave * 3;
                    const std::uint32_t col_u = static_cast<std::uint32_t>(c0 + lane);
                    const bool odd = (col_u & 1u) != 0u;
                    const auto r_wp = fast_cb::makeSlcBufferRsrc(up_wo.payload);
                    const auto r_ws = fast_cb::makeSlcBufferRsrc(up_wo.scales);
                    auto *lds_q8 = reinterpret_cast<std::int8_t *>(lds_raw);
                    auto *lds_meta = reinterpret_cast<float2 *>(lds_raw + align64(8u * 1536u));
                    auto *s_qh_lut = reinterpret_cast<std::uint32_t *>(lds_raw + 25600u);

                    constexpr int q8_u4 = (8 * 1536) >> 4;
                    constexpr int meta_u4 = (8 * 48) >> 1;
                    uint4 v0{}, vm{};
                    const auto *sq = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(attn_q8));
                    const auto *sm = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(attn_meta));
                    if (tid < q8_u4) v0 = fast_cb::loadG4<false>(sq + tid);
                    if (tid < meta_u4) vm = fast_cb::loadG4<false>(sm + tid);
                    if constexpr (WoCB == 8)
                        initQ6KHighBitLut256(s_qh_lut, tid);
                    if (tid < q8_u4) reinterpret_cast<uint4 *>(lds_q8)[tid] = v0;
                    if (tid < meta_u4) reinterpret_cast<uint4 *>(lds_meta)[tid] = vm;

                    auto ld8 = [&](int bk, uint4 &w0, uint4 &w1, std::uint32_t &sw) __attribute__((always_inline)) {
                        const std::uint32_t ro = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(bk)) * static_cast<std::uint32_t>(H);
                        const auto a = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>(col_u << 5u), static_cast<int>(ro << 5u), 2));
                        const auto b = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>((col_u << 5u) | 16u), static_cast<int>(ro << 5u), 2));
                        w0 = make_uint4(a[0], a[1], a[2], a[3]);
                        w1 = make_uint4(b[0], b[1], b[2], b[3]);
                        sw = static_cast<std::uint32_t>(
                            __builtin_amdgcn_raw_buffer_load_b32(r_ws, static_cast<int>((col_u & ~1u) << 1u), static_cast<int>(ro << 1u), 0));
                    };
                    auto ld6 = [&](int bk, uint4 &p0v, uint2 &p1v, std::uint32_t &sw) __attribute__((always_inline)) {
                        const std::uint32_t ro = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(bk)) * static_cast<std::uint32_t>(H);
                        const auto a = __builtin_bit_cast(
                            u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>(col_u * 24u), static_cast<int>(ro * 24u), 2));
                        const auto b = __builtin_bit_cast(
                            u32x2, __builtin_amdgcn_raw_buffer_load_b64(r_wp, static_cast<int>(col_u * 24u + 16u), static_cast<int>(ro * 24u), 2));
                        p0v = make_uint4(a[0], a[1], a[2], a[3]);
                        p1v = make_uint2(b[0], b[1]);
                        sw = static_cast<std::uint32_t>(
                            __builtin_amdgcn_raw_buffer_load_b32(r_ws, static_cast<int>((col_u & ~1u) << 1u), static_cast<int>(ro << 1u), 2));
                    };

                    uint4 w0A{}, w1A{}, w0B{}, w1B{};
                    uint2 p1A{}, p1B{};
                    std::uint32_t sA = 0u, sB = 0u;
                    std::uint16_t rdf0 = 0u, rdf1 = 0u;
                    std::uint32_t sb0 = 0u;
                    bool two_sb = false;
                    if (lane < cn)
                    {
                        if constexpr (WoCB == 19)
                        {
                            ld8(wb, w0A, w1A, sA);
                        }
                        else
                        {
                            sb0 = (static_cast<std::uint32_t>(wb) + up_wo.sb_phase) >> 3u;
                            const std::uint32_t sb1 = (static_cast<std::uint32_t>(wb + 2) + up_wo.sb_phase) >> 3u;
                            two_sb = (sb1 != sb0);
                            const auto r_wm = fast_cb::makeSlcBufferRsrc(up_wo.mins);
                            rdf0 = fast_cb::loadBufL1D16(r_wm, (sb0 * static_cast<std::uint32_t>(H) + col_u) << 1u);
                            if (two_sb)
                                rdf1 = fast_cb::loadBufL1D16(r_wm, (sb1 * static_cast<std::uint32_t>(H) + col_u) << 1u);
                            ld6(wb, w0A, p1A, sA);
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    if (lane < cn)
                    {
                        const auto *q8i4 = reinterpret_cast<const int4 *>(lds_q8);
                        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                        if constexpr (WoCB == 19)
                        {
                            auto dsc = [&](std::uint32_t sw) __attribute__((always_inline)) -> float {
                                return __half2float(__ushort_as_half(
                                    odd ? static_cast<std::uint16_t>(sw >> 16u) : static_cast<std::uint16_t>(sw & 0xFFFFu)));
                            };
                            ld8(wb + 1, w0B, w1B, sB);
                            accumQ8Row8Exact(wb, 48, q8i4, lds_meta, w0A, w1A, dsc(sA), a0, a1, a2, a3, a4, a5, a6, a7);
                            ld8(wb + 2, w0A, w1A, sA);
                            accumQ8Row8Exact(wb + 1, 48, q8i4, lds_meta, w0B, w1B, dsc(sB), a0, a1, a2, a3, a4, a5, a6, a7);
                            accumQ8Row8Exact(wb + 2, 48, q8i4, lds_meta, w0A, w1A, dsc(sA), a0, a1, a2, a3, a4, a5, a6, a7);
                        }
                        else
                        {
                            const float df0 = __half2float(__ushort_as_half(rdf0));
                            const float df1 = two_sb ? __half2float(__ushort_as_half(rdf1)) : df0;
                            auto cs6 = [&](int bk, const uint4 &p0v, const uint2 &p1v, std::uint32_t sw) __attribute__((always_inline)) {
                                const std::uint16_t cw = odd ? static_cast<std::uint16_t>(sw >> 16u)
                                                             : static_cast<std::uint16_t>(sw & 0xFFFFu);
                                const std::int32_t w0 = static_cast<std::int32_t>((p0v.x & 0x0F0F0F0Fu) | s_qh_lut[p1v.x & 0xFFu]);
                                const std::int32_t w1 = static_cast<std::int32_t>((p0v.y & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 8u) & 0xFFu]);
                                const std::int32_t w2 = static_cast<std::int32_t>((p0v.z & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 16u) & 0xFFu]);
                                const std::int32_t w3 = static_cast<std::int32_t>((p0v.w & 0x0F0F0F0Fu) | s_qh_lut[(p1v.x >> 24u) & 0xFFu]);
                                const std::int32_t w4 = static_cast<std::int32_t>(((p0v.x >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[p1v.y & 0xFFu]);
                                const std::int32_t w5 = static_cast<std::int32_t>(((p0v.y >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 8u) & 0xFFu]);
                                const std::int32_t w6 = static_cast<std::int32_t>(((p0v.z >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 16u) & 0xFFu]);
                                const std::int32_t w7 = static_cast<std::int32_t>(((p0v.w >> 4u) & 0x0F0F0F0Fu) | s_qh_lut[(p1v.y >> 24u) & 0xFFu]);
                                const float df = (((static_cast<std::uint32_t>(bk) + up_wo.sb_phase) >> 3u) == sb0) ? df0 : df1;
                                const float s_lo = device_fp32_contract::multiply(
                                    df, static_cast<float>(::llaminar2::native_quantised_q6_scale::low(cw)));
                                const float s_hi = device_fp32_contract::multiply(
                                    df, static_cast<float>(::llaminar2::native_quantised_q6_scale::high(cw)));
                                accumQ6KRow8Exact(bk, 48, q8i4, lds_meta,
                                                  w0, w1, w2, w3, w4, w5, w6, w7, s_lo, s_hi,
                                                  a0, a1, a2, a3, a4, a5, a6, a7);
                            };
                            ld6(wb + 1, w0B, p1B, sB); cs6(wb, w0A, p1A, sA);
                            ld6(wb + 2, w0A, p1A, sA); cs6(wb + 1, w0B, p1B, sB);
                            cs6(wb + 2, w0A, p1A, sA);
                        }
                        float *dst = lds_fold + wave * 64 + lane;
                        dst[0 * 1024] = a0; dst[1 * 1024] = a1; dst[2 * 1024] = a2; dst[3 * 1024] = a3;
                        dst[4 * 1024] = a4; dst[5 * 1024] = a5; dst[6 * 1024] = a6; dst[7 * 1024] = a7;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const int out_r = tid >> 6;
                    const int out_lc = tid & 63;
                    if (out_r < 8 && out_lc < cn)
                    {
                        const float *fp = lds_fold + out_r * 1024 + out_lc;
                        float sum = 0.0f;
#pragma unroll
                        for (int pi = 0; pi < 16; pi += 4)
                        {
                            float fv0 = fp[(pi + 0) * 64], fv1 = fp[(pi + 1) * 64];
                            float fv2 = fp[(pi + 2) * 64], fv3 = fp[(pi + 3) * 64];
                            asm volatile("" : "+v"(fv0), "+v"(fv1), "+v"(fv2), "+v"(fv3));
                            sum = device_fp32_contract::add(sum, fv0);
                            sum = device_fp32_contract::add(sum, fv1);
                            sum = device_fp32_contract::add(sum, fv2);
                            sum = device_fp32_contract::add(sum, fv3);
                        }
                        inv.attn_proj_out[static_cast<std::size_t>(out_r) * H + static_cast<std::size_t>(c0 + out_lc)] = sum;
                    }
                    return;
                }
            }

            constexpr bool kNeedsIQ = (WoCB == 12 || WoCB == 13);
            const NativeEmbeddingIQTables empty_iq{};
            rocm_q8_residual::NativeDecoder decoder(kNeedsIQ ? inv.iq_tables : empty_iq);
            const DirectRowMajorStore st{inv.attn_proj_out, H};
            std::int8_t *lds_q8 = nullptr;
            float2 *lds_meta = nullptr;
            stageActQ8Chunk1024(attn_q8, attn_meta, 0, live, F, lds_raw, lds_q8, lds_meta);
            denseQuantisedProj1x16Compact8<WoCB>(
                up_wo, inv.wo.k_partitions, c0, cn, live, F,
                lds_q8, lds_meta, decoder, lds_fold, st);
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    /** @brief L1D+L2-cached 128-bit raw buffer load with uniform SGPR scalar offset (`aux = 0`). */
    __device__ __forceinline__ uint4 loadBufL1D4Soff(
        __amdgpu_buffer_rsrc_t rsrc, std::uint32_t voff, std::uint32_t soff = 0u) noexcept
    {
        using i32x4 = int __attribute__((ext_vector_type(4)));
        const i32x4 v = __builtin_amdgcn_raw_buffer_load_b128(
            rsrc, static_cast<int>(voff), static_cast<int>(soff), 0);
        return make_uint4(
            static_cast<std::uint32_t>(v[0]), static_cast<std::uint32_t>(v[1]),
            static_cast<std::uint32_t>(v[2]), static_cast<std::uint32_t>(v[3]));
    }

    /** @brief L1D+L2-cached 32-bit raw buffer load with uniform SGPR scalar offset (`aux = 0`). */
    __device__ __forceinline__ std::uint32_t loadBufL1D32Soff(
        __amdgpu_buffer_rsrc_t rsrc, std::uint32_t voff, std::uint32_t soff = 0u) noexcept
    {
        return static_cast<std::uint32_t>(__builtin_amdgcn_raw_buffer_load_b32(
            rsrc, static_cast<int>(voff), static_cast<int>(soff), 0));
    }

    /**
     * @brief Uniform 128-bit constant-address-space (`address_space(4)`) scalar load (`s_load_dwordx4`).
     *
     * Caller MUST execute `s_dcache_inv` after any same-kernel global writes and thread `uniform_base`
     * through an inline-asm `"+s"` operand on that barrier so LLVM cannot hoist the constant load.
     */
    __device__ __forceinline__ int4 loadConstSmemI4(
        std::uintptr_t uniform_base, std::uint32_t uniform_byte_off) noexcept
    {
        using i32x4 = int __attribute__((ext_vector_type(4)));
        const auto *p = reinterpret_cast<const i32x4 __attribute__((address_space(4))) *>(
            uniform_base + static_cast<std::uintptr_t>(uniform_byte_off));
        const i32x4 v = *p;
        return make_int4(v[0], v[1], v[2], v[3]);
    }

    /** @brief Uniform 32-bit constant-address-space (`address_space(4)`) scalar FP32 load (`s_load_dword`). */
    __device__ __forceinline__ float loadConstSmemF32(
        std::uintptr_t uniform_base, std::uint32_t uniform_byte_off) noexcept
    {
        const auto *p = reinterpret_cast<const float __attribute__((address_space(4))) *>(
            uniform_base + static_cast<std::uintptr_t>(uniform_byte_off));
        return *p;
    }
#endif

    /**
     * @brief L1I-resident (< 20 KB) M=1 DenseFA Pre megakernel for QFN MTP0 (`blk.48`, `row_capacity == 1`,
     *        `!has_qsa_indexer`, `H = 2560`, `R = 320`, `Q8_0` HC_Down/Up/QKV, `Absent`/`Q8_0`/`FP32` injection).
     *
     * Eliminates the 60 KB grouped-verifier L1I thrash and broken 1-lane Q8 injection by running:
     *   - P1: 4-CTA BranchRMSNorm (deferred `trunk_out`/`normalized_out` across Bar 1)
     *   - P2: 15-wave 5x3 Split-P `Pipe=3` `HC_Down` (`M=1` single-row 5.9 KB LDS)
     *   - P3a: 10-CTA `down_partials` fold || 100%-parallel 16-wave `Q8_0` (or 4-wave `FP32`) Injection on CTAs 10..13
     *   - P3b: 80-block Q8-aligned 8-wave `Pipe=3` `HC_Up` + `ResidualRead` + fused register-direct `MixedQ8`
     *   - P4: 120-group (`90` Q+gate + `15` K + `15` V) continuous 10-block `Pipe=2` `QKV`
     *   - P5: 8-CTA wave-0 Q/K RMSNorm + RoPE (0-ULP bit-identical to `groupedVerifierQSAPre1024Kernel<19,19>`).
     */
    /** @brief Shared Phases 1-5 body of 60x1024 M=1 Q8_0 DenseFA Pre (with optional inline FP16 KV append). */
    __device__ __forceinline__ void runGroupedVerifierDenseFAM1Body(
        const GroupedVerifierQSAPreInvocation &inv,
        const VerifierHCScratch &hc_sc,
        VerifierQSA1024Shared &shared,
        unsigned &bp,
        int bid,
        int tid,
        int wave,
        int lane) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int kGrid = 60;

        // Phase 1: 4-CTA Immediate-Flush BranchRMSNorm (FlushInP1)
        const bool do_norm = (bid < 4);
        if (do_norm)
        {
            const std::size_t norm_base = static_cast<std::size_t>(bid) * 2560u;
            const float *bg = fast_cb::uniformPtr(inv.hc.norm_gain + norm_base);
            float *lds_vals = shared.prefix + 256;
            auto *lds_vals4 = reinterpret_cast<float4 *>(lds_vals);
            float4 my_g4{};
            float4 p4{};
            if (tid < 640)
            {
                const uint4 gu = fast_cb::loadG4<false>(bg + (tid << 2));
                my_g4 = make_float4(__uint_as_float(gu.x), __uint_as_float(gu.y),
                                    __uint_as_float(gu.z), __uint_as_float(gu.w));
                if (inv.hc.has_previous_write)
                {
                    const float *rb = fast_cb::uniformPtr(inv.hc.prev_write_residual + norm_base);
                    const float *bb = fast_cb::uniformPtr(inv.hc.prev_write_block);
                    const uint4 rvu = fast_cb::loadG4<false>(rb + (tid << 2));
                    const uint4 bvu = fast_cb::loadG4<false>(bb + (tid << 2));
                    const float gate = qwen4exp::branch_norm_native::residualGate(
                        __uint_as_float(__builtin_amdgcn_readfirstlane(
                            fast_cb::loadG32<false>(inv.hc.prev_write_gates + bid))));
                    p4.x = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.x), gate, __uint_as_float(bvu.x));
                    p4.y = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.y), gate, __uint_as_float(bvu.y));
                    p4.z = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.z), gate, __uint_as_float(bvu.z));
                    p4.w = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.w), gate, __uint_as_float(bvu.w));
                    reinterpret_cast<float4 *>(inv.hc.trunk_out + norm_base)[tid] = p4;
                }
                else
                {
                    const uint4 svu = fast_cb::loadG4<false>(fast_cb::uniformPtr(inv.hc.trunk_out + norm_base) + (tid << 2));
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
                partial, shared.prefix, static_cast<unsigned>(tid), tid < 256);
            if (tid < 640)
            {
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(
                    shared.prefix[0], 2560, inv.hc.hc_eps);
                float4 n4{};
                n4.x = qwen4exp::branch_norm_native::normalizedElement(p4.x, inv_rms, my_g4.x);
                n4.y = qwen4exp::branch_norm_native::normalizedElement(p4.y, inv_rms, my_g4.y);
                n4.z = qwen4exp::branch_norm_native::normalizedElement(p4.z, inv_rms, my_g4.z);
                n4.w = qwen4exp::branch_norm_native::normalizedElement(p4.w, inv_rms, my_g4.w);
                reinterpret_cast<float4 *>(inv.hc.normalized_out + norm_base)[tid] = n4;
                quantizeQuad8LaneExact(
                    n4, hc_sc.normQ8() + norm_base + static_cast<std::size_t>(tid << 2),
                    hc_sc.normMeta(), (norm_base >> 5) + static_cast<std::size_t>(tid >> 3), tid & 7);
            }
        }
        gridBarrier1024<false>(hc_sc.bar, kGrid, bp, do_norm);

        // Phase 2: 15-wave 5x3 Split-P Pipe=3 S32-Scale HC_Down.
        {
            constexpr int kDownStride = 87;
            const int pc0 = __builtin_amdgcn_readfirstlane((bid * 5120) / kGrid);
            const int pc1 = __builtin_amdgcn_readfirstlane(((bid + 1) * 5120) / kGrid);
            const int pc_cnt = pc1 - pc0;
            const int p_min = __builtin_amdgcn_readfirstlane(pc0 / 320);
            const int p_max = __builtin_amdgcn_readfirstlane((pc1 - 1) / 320);
            const int blk_base = p_min * 20;
            const int blk_cnt = (p_max - p_min + 1) * 20;
            auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
            auto *lds_q8_u4 = reinterpret_cast<uint4 *>(lds_raw);
            const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_raw);
            float *lds_sc = reinterpret_cast<float *>(lds_raw + 2048u);
            float *lds_terms = reinterpret_cast<float *>(lds_raw + 2560u);
            if (tid < (blk_cnt << 1))
                lds_q8_u4[tid] = fast_cb::loadG4<false>(
                    reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(hc_sc.normQ8())) + (blk_base << 1) + tid);
            if (tid < blk_cnt)
                lds_sc[tid] = __uint_as_float(
                    fast_cb::loadG32<false>(&fast_cb::uniformPtr(hc_sc.normMeta())[blk_base + tid].x));
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            const int lc = lane >> 1;
            const int hp = lane & 1;
            const int wg = __builtin_amdgcn_readfirstlane(wave / 3);
            const int wc = __builtin_amdgcn_readfirstlane(wave % 3);
            const int pc_loc = (wc << 5) + lc;
            if (wave < 15 && pc_loc < pc_cnt)
            {
                const int pc = pc0 + pc_loc;
                const int part = pc / 320;
                const int col = pc - part * 320;
                const int b_off = (part - p_min) * 20 + (wg << 2);
                const int g_blk0 = part * 20 + (wg << 2);
                const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_down.quantised.payload));
                const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_down.quantised.scales));
                auto ld = [&](int j, uint4 &wv, std::uint16_t &sv) __attribute__((always_inline)) {
                    const std::uint32_t lin = static_cast<std::uint32_t>(g_blk0 + j) * 320u + static_cast<std::uint32_t>(col);
                    wv = loadBufL1D4Soff(r_wp, (lin << 5u) | (static_cast<std::uint32_t>(hp) << 4u));
                    const std::uint32_t s32 = loadBufL1D32Soff(r_ws, (lin & ~1u) << 1u);
                    sv = (lin & 1u) ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                };
                float acc = 0.0f;
                auto cs = [&](int j, const uint4 &wv, std::uint16_t sv) __attribute__((always_inline)) {
                    const int4 a0 = lds_q8_i4[((b_off + j) << 1) + hp];
                    int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(wv.x), 0);
                    d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(wv.y), d);
                    d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(wv.z), d);
                    d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(wv.w), d);
                    const int dm = pairSumXor1Prefix(d);
                    if (hp == 0)
                    {
                        const float term = device_native_quantised_contract::singleScaleBlock(
                            dm, __half2float(__ushort_as_half(sv)), lds_sc[b_off + j]);
                        if (wg == 0)
                            acc = device_fp32_contract::add(acc, term);
                        else
                            lds_terms[((wg << 2) + j - 3) * kDownStride + pc_loc] = term;
                    }
                };
                uint4 w0{}, w1{}, w2{};
                std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u;
                ld(0, w0, s0); ld(1, w1, s1); ld(2, w2, s2);
                cs(0, w0, s0); ld(3, w0, s0);
                cs(1, w1, s1); cs(2, w2, s2); cs(3, w0, s0);
                if (wg == 0 && hp == 0)
                    lds_terms[pc_loc] = acc;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < pc_cnt)
            {
                const float *fp = lds_terms + tid;
                float s = fp[0];
#pragma unroll 1
                for (int k = 1; k < 17; k += 4)
                {
                    float v0 = fp[(k + 0) * kDownStride], v1 = fp[(k + 1) * kDownStride];
                    float v2 = fp[(k + 2) * kDownStride], v3 = fp[(k + 3) * kDownStride];
                    asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
                    s = device_fp32_contract::add(s, v0); s = device_fp32_contract::add(s, v1);
                    s = device_fp32_contract::add(s, v2); s = device_fp32_contract::add(s, v3);
                }
                hc_sc.hcDownPartials()[pc0 + tid] = s;
            }
        }
        gridBarrier1024<false>(hc_sc.bar, kGrid, bp, true);

        // Phase 3 (ZERO Bar 3!): In-CTA L2-hot 20 KB fold + /4-SiLU + TwoTermQ8 ->
        //                        balanced 42..43 ch/CTA 4-wave 1-lane/col S32 Pipe=2 HC_Up + ResidualRead!
        //                        (Q8_0/FP32 Injection overlapped on Phase 5 free CTAs 40..43 -> 0.00 us!)
        {
            auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
            auto *lds_p = reinterpret_cast<std::int8_t *>(lds_raw);
            auto *lds_r = reinterpret_cast<std::int8_t *>(lds_raw + 320u);
            const auto *lds_p_i4 = reinterpret_cast<const int4 *>(lds_raw);
            const auto *lds_r_i4 = reinterpret_cast<const int4 *>(lds_raw + 320u);
            float *lds_ps = reinterpret_cast<float *>(lds_raw + 640u);
            float *lds_rs = reinterpret_cast<float *>(lds_raw + 704u);
            float *lds_logits = reinterpret_cast<float *>(lds_raw + 768u);

            const int sg0 = tid >> 5;
            const int wl0 = tid & 31;
            if (sg0 < 10)
            {
                const int col = (sg0 << 5) | wl0;
                const float *dp = fast_cb::uniformPtr(hc_sc.hcDownPartials()) + col;
                float raw = 0.0f;
#pragma unroll 1
                for (int pi = 0; pi < 16; pi += 4)
                {
                    float v0 = __uint_as_float(fast_cb::loadG32<false>(dp + (pi + 0) * 320));
                    float v1 = __uint_as_float(fast_cb::loadG32<false>(dp + (pi + 1) * 320));
                    float v2 = __uint_as_float(fast_cb::loadG32<false>(dp + (pi + 2) * 320));
                    float v3 = __uint_as_float(fast_cb::loadG32<false>(dp + (pi + 3) * 320));
                    asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
                    raw = device_fp32_contract::add(raw, v0); raw = device_fp32_contract::add(raw, v1);
                    raw = device_fp32_contract::add(raw, v2); raw = device_fp32_contract::add(raw, v3);
                }
                if (bid == 0 && inv.hc.raw_down_out != nullptr)
                    inv.hc.raw_down_out[col] = raw;
                const float scaled = raw * 0.25f;
                const float val = scaled * (1.0f / (1.0f + expf(-scaled)));
                if (__builtin_expect(!isfinite(val), 0))
                    __builtin_trap();
                if (bid == 0 && inv.hc.activated_down_out != nullptr)
                    inv.hc.activated_down_out[col] = val;
                quantizeTwoTermBlock32ToLds(val, lds_p, lds_ps, lds_r, lds_rs, sg0, wl0);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            const int ch0 = __builtin_amdgcn_readfirstlane((bid * H) / kGrid);
            const int ch1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / kGrid);
            const int n_ch = ch1 - ch0; // 42 or 43 (ZERO bid%3==0 2.00x skew!)
            if (wave < 4 && lane < n_ch)
            {
                const int br = wave;
                const int col = br * H + ch0 + lane;
                const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_up.quantised.payload));
                const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_up.quantised.scales));
                const std::uint32_t col_u = static_cast<std::uint32_t>(col);
                const std::uint32_t pv0 = col_u << 5u;
                const std::uint32_t sv0 = (col_u & ~1u) << 1u;
                const bool odd = (col_u & 1u) != 0u;
                auto ld = [&](int bk, uint4 &w0, uint4 &w1, std::uint16_t &sv) __attribute__((always_inline)) {
                    const std::uint32_t bku = static_cast<std::uint32_t>(bk);
                    w0 = loadBufL1D4Soff(r_wp, pv0, bku * (10240u << 5u));
                    w1 = loadBufL1D4Soff(r_wp, pv0 | 16u, bku * (10240u << 5u));
                    const std::uint32_t s32 = loadBufL1D32Soff(r_ws, sv0, bku * (10240u << 1u));
                    sv = odd ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                };
                float sp = 0.0f, sr = 0.0f;
                auto cs = [&](int bk, const uint4 &w0, const uint4 &w1, std::uint16_t sv) __attribute__((always_inline)) {
                    const float wsf = __half2float(__ushort_as_half(sv));
                    const int4 pa0 = lds_p_i4[bk << 1], pa1 = lds_p_i4[(bk << 1) | 1];
                    int dp = rocm_integer_contract::signedDot4(pa0.x, static_cast<int>(w0.x), 0);
                    dp = rocm_integer_contract::signedDot4(pa0.y, static_cast<int>(w0.y), dp);
                    dp = rocm_integer_contract::signedDot4(pa0.z, static_cast<int>(w0.z), dp);
                    dp = rocm_integer_contract::signedDot4(pa0.w, static_cast<int>(w0.w), dp);
                    dp = rocm_integer_contract::signedDot4(pa1.x, static_cast<int>(w1.x), dp);
                    dp = rocm_integer_contract::signedDot4(pa1.y, static_cast<int>(w1.y), dp);
                    dp = rocm_integer_contract::signedDot4(pa1.z, static_cast<int>(w1.z), dp);
                    dp = rocm_integer_contract::signedDot4(pa1.w, static_cast<int>(w1.w), dp);
                    sp = device_fp32_contract::add(sp, device_native_quantised_contract::singleScaleBlock(dp, wsf, lds_ps[bk]));
                    const int4 ra0 = lds_r_i4[bk << 1], ra1 = lds_r_i4[(bk << 1) | 1];
                    int dq = rocm_integer_contract::signedDot4(ra0.x, static_cast<int>(w0.x), 0);
                    dq = rocm_integer_contract::signedDot4(ra0.y, static_cast<int>(w0.y), dq);
                    dq = rocm_integer_contract::signedDot4(ra0.z, static_cast<int>(w0.z), dq);
                    dq = rocm_integer_contract::signedDot4(ra0.w, static_cast<int>(w0.w), dq);
                    dq = rocm_integer_contract::signedDot4(ra1.x, static_cast<int>(w1.x), dq);
                    dq = rocm_integer_contract::signedDot4(ra1.y, static_cast<int>(w1.y), dq);
                    dq = rocm_integer_contract::signedDot4(ra1.z, static_cast<int>(w1.z), dq);
                    dq = rocm_integer_contract::signedDot4(ra1.w, static_cast<int>(w1.w), dq);
                    sr = device_fp32_contract::add(sr, device_native_quantised_contract::singleScaleBlock(dq, wsf, lds_rs[bk]));
                };
                // 4-wave unrolled Pipe=3 HC_Up across b = 0..9 in exact ascending FP32 order (avoids
                // the cross-wave LDS dump/fold regression of 16-wave split-K while hiding HBM2 latency).
                uint4 w0A{}, w1A{}, w0B{}, w1B{}, w0C{}, w1C{};
                std::uint16_t sA = 0u, sB = 0u, sC = 0u;
                ld(0, w0A, w1A, sA);
                ld(1, w0B, w1B, sB);
                ld(2, w0C, w1C, sC);
                cs(0, w0A, w1A, sA); ld(3, w0A, w1A, sA);
                cs(1, w0B, w1B, sB); ld(4, w0B, w1B, sB);
                cs(2, w0C, w1C, sC); ld(5, w0C, w1C, sC);
                cs(3, w0A, w1A, sA); ld(6, w0A, w1A, sA);
                cs(4, w0B, w1B, sB); ld(7, w0B, w1B, sB);
                cs(5, w0C, w1C, sC); ld(8, w0C, w1C, sC);
                cs(6, w0A, w1A, sA); ld(9, w0A, w1A, sA);
                cs(7, w0B, w1B, sB);
                cs(8, w0C, w1C, sC);
                cs(9, w0A, w1A, sA);
                const float lg_v = device_fp32_contract::add(sp, sr);
                lds_logits[br * 44 + lane] = lg_v;
                if (inv.hc.read_logits_out != nullptr)
                    inv.hc.read_logits_out[col] = lg_v;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < n_ch)
            {
                const int ch = ch0 + tid;
                const float *nr = inv.hc.normalized_out + ch;
                float n0 = __uint_as_float(fast_cb::loadG32<false>(nr));
                float n1 = __uint_as_float(fast_cb::loadG32<false>(nr + 2560));
                float n2 = __uint_as_float(fast_cb::loadG32<false>(nr + 5120));
                float n3 = __uint_as_float(fast_cb::loadG32<false>(nr + 7680));
                asm volatile("" : "+v"(n0), "+v"(n1), "+v"(n2), "+v"(n3));
                float m = 0.0f;
                m = appendReadBranch0ULP(m, lds_logits[0 * 44 + tid], n0);
                m = appendReadBranch0ULP(m, lds_logits[1 * 44 + tid], n1);
                m = appendReadBranch0ULP(m, lds_logits[2 * 44 + tid], n2);
                m = appendReadBranch0ULP(m, lds_logits[3 * 44 + tid], n3);
                inv.hc.mixed_out[ch] = m * 0.25f;
            }
            gridBarrier1024<false>(hc_sc.bar, kGrid, bp, true);
        }

        // Phase 4: In-CTA LDS MixedQ8 (10 KB L2-hot -> 0.3 us, ZERO s_dcache_inv!) +
        //          100%-64-Lane-Full 1-Lane/Col S32 Pipe=3 QKV (ZERO pairSumXor1, ZERO w0=w1 vmcnt(0)!).
        {
            auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
            auto *lds_q8 = reinterpret_cast<std::int8_t *>(lds_raw);           // 2,560 B
            const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_raw);
            float *lds_sc = reinterpret_cast<float *>(lds_raw + 2560u);        // 320 B
            float *lds_fold = reinterpret_cast<float *>(lds_raw + 3072u);      // up to 16,384 B
            {
                // Vectorized float4 in-CTA MixedQ8 quantization (640 threads x 4 floats = 2560, 3 XORs/block).
                if (tid < 640)
                {
                    const uint4 vu = fast_cb::loadG4<false>(
                        reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(inv.hc.mixed_out)) + tid);
                    const float4 v4{
                        __uint_as_float(vu.x), __uint_as_float(vu.y),
                        __uint_as_float(vu.z), __uint_as_float(vu.w)};
                    float mx = fmaxf(fmaxf(fabsf(v4.x), fabsf(v4.y)), fmaxf(fabsf(v4.z), fabsf(v4.w)));
                    mx = fmaxf(mx, swizzleXorFloat1024<4>(mx));
                    mx = fmaxf(mx, swizzleXorFloat1024<2>(mx));
                    mx = fmaxf(mx, swizzleXorFloat1024<1>(mx));
                    const float sc = fastCanonicalQ8Scale(mx);
                    const float inv_s = 1.0f / sc;
                    const unsigned q0 = static_cast<unsigned>(rocm::decode_equivalent::quantizeQ8(v4.x, inv_s)) & 0xFFu;
                    const unsigned q1 = static_cast<unsigned>(rocm::decode_equivalent::quantizeQ8(v4.y, inv_s)) & 0xFFu;
                    const unsigned q2 = static_cast<unsigned>(rocm::decode_equivalent::quantizeQ8(v4.z, inv_s)) & 0xFFu;
                    const unsigned q3 = static_cast<unsigned>(rocm::decode_equivalent::quantizeQ8(v4.w, inv_s)) & 0xFFu;
                    *reinterpret_cast<unsigned *>(lds_q8 + (tid << 2)) =
                        q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
                    if ((tid & 7) == 0)
                        lds_sc[tid >> 3] = sc;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }

            auto run5BlksPipe3S32 = [&](
                const fast_cb::UniformMatrixPlanes &up,
                int col,
                int b0) __attribute__((always_inline)) -> float {
                const auto r_wp = fast_cb::makeSlcBufferRsrc(up.payload);
                const auto r_ws = fast_cb::makeSlcBufferRsrc(up.scales);
                const std::uint32_t col_u = static_cast<std::uint32_t>(col);
                const std::uint32_t pv0 = col_u << 5u;
                const std::uint32_t sv0 = (col_u & ~1u) << 1u;
                const bool odd = (col_u & 1u) != 0u;
                const std::uint32_t p_step = up.n << 5u;
                const std::uint32_t s_step = up.n << 1u;
                auto ld = [&](int bk, uint4 &w0, uint4 &w1, std::uint16_t &sv) __attribute__((always_inline)) {
                    const std::uint32_t bku = static_cast<std::uint32_t>(bk);
                    w0 = fast_cb::loadBufSlc4(r_wp, pv0, bku * p_step);
                    w1 = fast_cb::loadBufSlc4(r_wp, pv0 | 16u, bku * p_step);
                    const std::uint32_t s32 = fast_cb::loadBufSlc32(r_ws, sv0 + bku * s_step);
                    sv = odd ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                };
                float acc = 0.0f;
                auto cs = [&](int bk, const uint4 &w0, const uint4 &w1, std::uint16_t sv) __attribute__((always_inline)) {
                    const int4 a0 = lds_q8_i4[bk << 1], a1 = lds_q8_i4[(bk << 1) | 1];
                    int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
                    d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                    d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                    d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                    d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                    d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                    d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                    d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                    acc = device_fp32_contract::add(
                        acc, device_native_quantised_contract::singleScaleBlock(
                                 d, __half2float(__ushort_as_half(sv)), lds_sc[bk]));
                };
                uint4 w0A{}, w1A{}, w0B{}, w1B{}, w0C{}, w1C{};
                std::uint16_t sA = 0u, sB = 0u, sC = 0u;
                ld(b0 + 0, w0A, w1A, sA);
                ld(b0 + 1, w0B, w1B, sB);
                ld(b0 + 2, w0C, w1C, sC);
                cs(b0 + 0, w0A, w1A, sA); ld(b0 + 3, w0A, w1A, sA);
                cs(b0 + 1, w0B, w1B, sB); ld(b0 + 4, w0B, w1B, sB);
                cs(b0 + 2, w0C, w1C, sC);
                cs(b0 + 3, w0A, w1A, sA);
                cs(b0 + 4, w0B, w1B, sB);
                return acc;
            };

            const int wq_n = __builtin_amdgcn_readfirstlane(inv.wq.n);
            const int kv_stride = __builtin_amdgcn_readfirstlane(inv.local_kv_heads * 256);
            if (__builtin_expect(wq_n == 3072 && kv_stride == 512, 1))
            {
                // TP=4 Fast Path (N_total = 4096): Pass 1 computes 3,840 cols across 60/60 CTAs x 64/64 FULL lanes
                // x 16/16 FULL waves (zero 1.5x skew!); Pass 2 packs the remaining 256 V cols into 2 waves!
                {
                    const bool is_q = (bid < 48);
                    const bool is_k = (!is_q && bid < 56);
                    const int col = (is_q ? (bid << 6) : (is_k ? ((bid - 48) << 6) : ((bid - 56) << 6))) + lane;
                    const auto up = is_q ? fast_cb::hoistUniformPlanes(inv.wq.quantised, 3072u)
                                         : (is_k ? fast_cb::hoistUniformPlanes(inv.wk.quantised, 512u)
                                                 : fast_cb::hoistUniformPlanes(inv.wv.quantised, 512u));
                    lds_fold[wave * 64 + lane] = run5BlksPipe3S32(up, col, wave * 5);
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (wave == 0)
                    {
                        float sum = 0.0f;
#pragma unroll
                        for (int pi = 0; pi < 16; ++pi)
                            sum = device_fp32_contract::add(sum, lds_fold[pi * 64 + lane]);
                        if (is_q)
                        {
                            const int head = col >> 9;
                            const int local = col & 511;
                            const std::size_t off = static_cast<std::size_t>(head) * 256u + static_cast<std::size_t>(local & 255);
                            if (local < 256) inv.Q_out[off] = sum;
                            else inv.fa_gate_out[off] = sum;
                        }
                        else
                        {
                            (is_k ? inv.K_out : inv.V_out)[col] = sum;
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
                // Pass 2: remaining 256 cols of V[256..511] (4..5 cols/CTA x 16 uniform K-waves -> ZERO waterfall loop!)
                {
                    const int tc0 = __builtin_amdgcn_readfirstlane(256 + (bid * 256) / kGrid);
                    const int tc1 = __builtin_amdgcn_readfirstlane(256 + ((bid + 1) * 256) / kGrid);
                    const int tnc = tc1 - tc0;
                    if (lane < tnc)
                    {
                        const auto up_v = fast_cb::hoistUniformPlanes(inv.wv.quantised, 512u);
                        lds_fold[wave * 8 + lane] = run5BlksPipe3S32(up_v, tc0 + lane, wave * 5);
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (tid < tnc)
                    {
                        float sum = 0.0f;
#pragma unroll
                        for (int pi = 0; pi < 16; ++pi)
                            sum = device_fp32_contract::add(sum, lds_fold[pi * 8 + tid]);
                        inv.V_out[tc0 + tid] = sum;
                    }
                }
            }
            else
            {
                // Balanced 32-col/tile path (blk.48 TP=1 wq_n=12288, kv_stride=512 -> 416 tiles = 6..7/CTA,
                // eliminating the 1.33x 3-vs-4 skew of 208 64-col tiles):
                //   - All 16/16 waves active with wave-uniform K-partition `pi = wave` (`b0 = wave * 5`),
                //     eliminating both idle `grp 7` and the half-wave `soffset` waterfall loop.
                //   - 2-lane/col (`c32 = lane >> 1`, `hp = lane & 1`) issues 100%-contiguous 1024B-aligned
                //     `buffer_load_dwordx4` (exact int32 `pairSumXor1Prefix` + ascending FP32 fold -> 0-ULP).
                //   - Preloads each wave's 5 activation halves (`pa[0..4]`, `psc[0..4]`) once before the tile loop.
                //   - Wave-staggers tile visit order `(it + wave) % cnt` so all 16 waves spread across all
                //     `cnt` tiles (24..28 of 32 MI50 HBM2 channels) instead of camping on 4 channels when
                //     `p_step` (`wq_n * 32 = 384 KB`) is an exact multiple of the 8 KB channel interleave.
                static_assert(3072u + 8u * 16u * 32u * sizeof(float) <= sizeof(VerifierQSA1024Shared));
                const int n_q_tiles = __builtin_amdgcn_readfirstlane(wq_n >> 5);
                const int n_kv_tiles = __builtin_amdgcn_readfirstlane(kv_stride >> 5);
                const int tot_tiles = __builtin_amdgcn_readfirstlane(n_q_tiles + (n_kv_tiles << 1));
                const int t0 = __builtin_amdgcn_readfirstlane((bid * tot_tiles) / kGrid);
                const int t1 = __builtin_amdgcn_readfirstlane(((bid + 1) * tot_tiles) / kGrid);
                const int c32 = lane >> 1;
                const int hp = lane & 1;
                const int b0 = __builtin_amdgcn_readfirstlane(wave * 5);

                int4 pa[5];
                float psc[5];
#pragma unroll
                for (int j = 0; j < 5; ++j)
                {
                    pa[j] = lds_q8_i4[((b0 + j) << 1) + hp];
                    psc[j] = lds_sc[b0 + j];
                }

                for (int base_t = t0; base_t < t1; base_t += 8)
                {
                    const int cnt = __builtin_amdgcn_readfirstlane((t1 - base_t < 8) ? (t1 - base_t) : 8);
#pragma unroll 1
                    for (int it = 0; it < cnt; ++it)
                    {
                        const int tl = __builtin_amdgcn_readfirstlane((it + wave) % cnt);
                        const int ti = __builtin_amdgcn_readfirstlane(base_t + tl);
                        const bool is_q = (ti < n_q_tiles);
                        const bool is_k = (!is_q && ti < n_q_tiles + n_kv_tiles);
                        const int lt = is_q ? ti : (is_k ? (ti - n_q_tiles) : (ti - n_q_tiles - n_kv_tiles));
                        const auto up = is_q
                            ? fast_cb::hoistUniformPlanes(inv.wq.quantised, static_cast<std::uint32_t>(wq_n))
                            : (is_k ? fast_cb::hoistUniformPlanes(inv.wk.quantised, static_cast<std::uint32_t>(kv_stride))
                                    : fast_cb::hoistUniformPlanes(inv.wv.quantised, static_cast<std::uint32_t>(kv_stride)));
                        const auto r_wp = fast_cb::makeSlcBufferRsrc(up.payload);
                        const auto r_ws = fast_cb::makeSlcBufferRsrc(up.scales);
                        const std::uint32_t col_u = static_cast<std::uint32_t>((lt << 5) + c32);
                        const std::uint32_t pv0 = (col_u << 5u) | (static_cast<std::uint32_t>(hp) << 4u);
                        const std::uint32_t sv0 = (col_u & ~1u) << 1u;
                        const bool odd = (col_u & 1u) != 0u;
                        const std::uint32_t p_step = up.n << 5u;
                        const std::uint32_t s_step = up.n << 1u;
                        auto ld2 = [&](int j, uint4 &wv, std::uint16_t &sv) __attribute__((always_inline)) {
                            const std::uint32_t bku = static_cast<std::uint32_t>(b0 + j);
                            wv = loadBufL1D4Soff(r_wp, pv0, bku * p_step);
                            const std::uint32_t s32 = loadBufL1D32Soff(r_ws, sv0, bku * s_step);
                            sv = odd ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                        };
                        float acc = 0.0f;
                        auto cs2 = [&](int j, const uint4 &wv, std::uint16_t sv) __attribute__((always_inline)) {
                            int d = rocm_integer_contract::signedDot4(pa[j].x, static_cast<int>(wv.x), 0);
                            d = rocm_integer_contract::signedDot4(pa[j].y, static_cast<int>(wv.y), d);
                            d = rocm_integer_contract::signedDot4(pa[j].z, static_cast<int>(wv.z), d);
                            d = rocm_integer_contract::signedDot4(pa[j].w, static_cast<int>(wv.w), d);
                            const int dm = pairSumXor1Prefix(d);
                            if (hp == 0)
                            {
                                acc = device_fp32_contract::add(
                                    acc, device_native_quantised_contract::singleScaleBlock(
                                             dm, __half2float(__ushort_as_half(sv)), psc[j]));
                            }
                        };
                        uint4 wA{}, wB{}, wC{};
                        std::uint16_t sA = 0u, sB = 0u, sC = 0u;
                        ld2(0, wA, sA);
                        ld2(1, wB, sB);
                        ld2(2, wC, sC);
                        cs2(0, wA, sA); ld2(3, wA, sA);
                        cs2(1, wB, sB); ld2(4, wB, sB);
                        cs2(2, wC, sC);
                        cs2(3, wA, sA);
                        cs2(4, wB, sB);
                        if (hp == 0)
                            lds_fold[(tl * 16 + wave) * 32 + c32] = acc;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (tid < cnt * 32)
                    {
                        const int tl = tid >> 5;
                        const int c = tid & 31;
                        const int ti = base_t + tl;
                        const bool is_q = (ti < n_q_tiles);
                        const bool is_k = (!is_q && ti < n_q_tiles + n_kv_tiles);
                        const int lt = is_q ? ti : (is_k ? (ti - n_q_tiles) : (ti - n_q_tiles - n_kv_tiles));
                        const int col = (lt << 5) + c;
                        const float *fp = lds_fold + tl * 512 + c;
                        float sum = 0.0f;
#pragma unroll
                        for (int pi = 0; pi < 16; ++pi)
                            sum = device_fp32_contract::add(sum, fp[pi * 32]);
                        if (is_q)
                        {
                            const int head = col >> 9;
                            const int local = col & 511;
                            const std::size_t off = static_cast<std::size_t>(head) * 256u + static_cast<std::size_t>(local & 255);
                            if (local < 256) inv.Q_out[off] = sum;
                            else inv.fa_gate_out[off] = sum;
                        }
                        else
                        {
                            (is_k ? inv.K_out : inv.V_out)[col] = sum;
                        }
                    }
                    if (base_t + 8 < t1)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
        }
        const int orig_ring_head = inv.has_dense_kv_append ? __builtin_amdgcn_readfirstlane(*inv.d_ring_head) : 0;
        const int orig_cached_tokens = inv.has_dense_kv_append ? __builtin_amdgcn_readfirstlane(*inv.d_cached_tokens) : 0;
        gridBarrier1024<false>(hc_sc.bar, kGrid, bp, true);

        // Phase 5: Q/K RMSNorm + RoPE + optional inline FP16 KV append (bid < local_q_heads + local_kv_heads <= 26)
        //          || 100%-overlapped Q8_0 / FP32 Injection on free CTAs 40..43 (0.00 us!).
        if (inv.has_dense_kv_append && bid == 0 && tid == 0)
        {
            const int cap = inv.kv_token_capacity;
            *inv.d_ring_head_mut = (orig_ring_head + 1) % cap;
            const int next_cached = orig_cached_tokens + 1;
            *inv.d_cached_tokens_mut = (next_cached > cap) ? cap : next_cached;
        }
        if (wave == 0 && bid < inv.local_q_heads + inv.local_kv_heads)
        {
            const int pos = inv.position_ids_device ? inv.position_ids_device[0] : inv.first_position;
            if (bid < inv.local_q_heads)
            {
                qsaNormAndRoPE256Wave64(
                    inv.Q_out + static_cast<std::size_t>(bid) * 256u, inv.q_norm_gamma, inv.qk_norm_eps,
                    true, pos, inv.rotary_dim, inv.rope_neg_log_theta, false, nullptr, lane);
            }
            else
            {
                const int kh = bid - inv.local_q_heads;
                std::size_t kv_off = 0u;
                if (inv.has_dense_kv_append)
                {
                    kv_off = static_cast<std::size_t>(orig_ring_head) * inv.kv_token_stride_bytes +
                             static_cast<std::size_t>(kh) * inv.kv_head_stride_bytes;
                }
                qsaNormAndRoPE256Wave64(
                    inv.K_out + static_cast<std::size_t>(kh) * 256u, inv.k_norm_gamma, inv.qk_norm_eps,
                    !inv.skip_k_rope, pos, inv.rotary_dim, inv.rope_neg_log_theta,
                    inv.has_dense_kv_append,
                    inv.has_dense_kv_append ? (static_cast<std::uint8_t *>(inv.kv_keys_data) + kv_off) : nullptr,
                    lane);
                if (inv.has_dense_kv_append)
                {
                    const float *v_head = inv.V_out + static_cast<std::size_t>(kh) * 256u;
                    const float4 vv = *reinterpret_cast<const float4 *>(v_head + lane * 4);
                    auto *dst_v2 = reinterpret_cast<uint2 *>(
                                       static_cast<std::uint8_t *>(inv.kv_values_data) + kv_off) +
                                   lane;
                    *dst_v2 = make_uint2(packHalf2BitsExact(vv.x, vv.y), packHalf2BitsExact(vv.z, vv.w));
                }
            }
        }
        else if (bid >= 40 && bid < 44 && inv.hc.injection_out != nullptr)
        {
            const int col = bid - 40;
            if (inv.hc.injection.encoding == WeightEncoding::NativeQuantised)
            {
                const auto up_i = fast_cb::hoistUniformPlanes(inv.hc.injection.quantised, 4u);
                float b_term = 0.0f;
                if (lane < 20)
                {
                    const int b = wave * 20 + lane;
                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * 4u + static_cast<std::uint32_t>(col);
                    const uint4 w0 = fast_cb::loadG4<false>(up_i.payload + static_cast<std::size_t>(lin) * 32u);
                    const uint4 w1 = fast_cb::loadG4<false>(up_i.payload + static_cast<std::size_t>(lin) * 32u + 16u);
                    const float ws = __half2float(__ushort_as_half(
                        fast_cb::loadG16<false>(static_cast<const std::uint16_t *>(up_i.scales) + lin)));
                    const int4 a0 = fast_cb::loadActInt4(hc_sc.normQ8() + static_cast<std::size_t>(b) * 32u);
                    const int4 a1 = fast_cb::loadActInt4(hc_sc.normQ8() + static_cast<std::size_t>(b) * 32u + 16u);
                    int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
                    d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                    d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                    d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                    d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                    d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                    d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                    d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                    const float as = fast_cb::uniformPtr(hc_sc.normMeta())[b].x;
                    b_term = device_native_quantised_contract::singleScaleBlock(d, ws, as);
                }
                if (lane < 20)
                    shared.prefix[wave * 20 + lane] = b_term;
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < 16)
                {
                    float psum = 0.0f;
                    const float *bp_ptr = shared.prefix + tid * 20;
                    for (int j = 0; j < 20; ++j)
                        psum = device_fp32_contract::add(psum, bp_ptr[j]);
                    shared.prefix[320 + tid] = psum;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid == 0)
                {
                    float tot = 0.0f;
                    for (int pi = 0; pi < 16; ++pi)
                        tot = device_fp32_contract::add(tot, shared.prefix[320 + pi]);
                    inv.hc.injection_out[col] = tot;
                }
            }
            else if (inv.hc.injection.encoding == WeightEncoding::FP32)
            {
                if (tid < 256)
                {
                    const float *x_g = fast_cb::uniformPtr(inv.hc.normalized_out);
                    const float *w_g = fast_cb::uniformPtr(
                        static_cast<const float *>(inv.hc.injection.floating_weights) +
                        static_cast<std::size_t>(col) * 10240u);
                    float partial = 0.0f;
#pragma unroll 1
                    for (int base = 0; base < 10240; base += 2048)
                    {
                        float xv[8], wv[8];
#pragma unroll
                        for (int p = 0; p < 8; ++p)
                        {
                            const int idx = base + p * 256 + tid;
                            xv[p] = __uint_as_float(fast_cb::loadG32<false>(x_g + idx));
                            wv[p] = __uint_as_float(fast_cb::loadG32<false>(w_g + idx));
                        }
#pragma unroll
                        for (int p = 0; p < 8; ++p)
                            partial += xv[p] * wv[p];
                    }
                    shared.prefix[tid] = partial;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (wave == 0)
                {
                    float v = (shared.prefix[lane] + shared.prefix[lane + 128]) +
                              (shared.prefix[lane + 64] + shared.prefix[lane + 192]);
#pragma unroll
                    for (unsigned stride = 32u; stride > 0u; stride >>= 1u)
                    {
                        const float partner = __shfl_down(v, stride, 64);
                        if (static_cast<unsigned>(lane) < stride)
                            v += partner;
                    }
                    if (lane == 0)
                        inv.hc.injection_out[col] = v;
                }
            }
        }
#else
        (void)inv; (void)hc_sc; (void)shared; (void)bp; (void)bid; (void)tid; (void)wave; (void)lane;
        __builtin_trap();
#endif
    }

    __global__ __launch_bounds__(1024, 1)
    void groupedVerifierDenseFAM1Kernel(GroupedVerifierQSAPreInvocation inv)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int R = 320;
        __shared__ VerifierQSA1024Shared shared;

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live == 0)
            return;

        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;

        std::size_t tail_off = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, inv.row_capacity, H, R, tail_off);
        unsigned bp = 0u;
        runGroupedVerifierDenseFAM1Body(inv, hc_sc, shared, bp, bid, tid, wave, lane);
#else
        (void)inv;
        __builtin_trap();
#endif
    }

    /**
     * @brief L1I-resident (< 4 KB) 60x1024 balanced 42..43-col/CTA M=1 DenseFA Post megakernel
     *        (`o_proj`, `H = 2560`, `F in {1536, 6144}`, `Q8_0`, `kp = 16`, 1 CTA/CU on 60-CU GFX9).
     *
     * Eliminates the 80x512 2.0x CU imbalance (`37.51 -> ~26 us`, `-11.5 us x 7 = -80 us/step`)
     * while keeping Phase 1 -> `gridBarrier1024<false>` + `s_dcache_inv` 100% race-free on in-place
     * `inv.attn_in_out` and 0-ULP bit-identical to serial M=1.
     */
    __global__ __launch_bounds__(1024, 1)
    void groupedVerifierDenseFAPostM1Kernel(GroupedVerifierQSAPostInvocation inv)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int kGrid = 60;
        __shared__ float lds_fold[16 * 44]; // 2,816 B

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live == 0)
            return;

        const int F = __builtin_amdgcn_readfirstlane(inv.feature_dim);
        const int f_blks = __builtin_amdgcn_readfirstlane(F >> 5);
        const int bpp = __builtin_amdgcn_readfirstlane(f_blks >> 4); // 12 for F=6144, 3 for F=1536

        auto *raw = static_cast<std::uint8_t *>(inv.scratch);
        auto *bar = reinterpret_cast<std::uint32_t *>(raw);
        std::size_t off = align64(kBarrierBytes);
        auto *attn_q8 = reinterpret_cast<std::int8_t *>(raw + off);
        off += align64(static_cast<std::size_t>(inv.row_capacity) * static_cast<std::size_t>(F) * sizeof(std::int8_t));
        auto *attn_meta = reinterpret_cast<float2 *>(raw + off);

        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;
        unsigned bp = 0u;

        // Phase 1: 60-CU-balanced subwarp sigmoid(fa_gate) * attn + SingleQ8 (`192` or `48` blocks, <= 4 blks/CTA).
        const int sg = tid >> 5;
        const int wl = tid & 31;
        const int blk_idx = bid + sg * kGrid;
        if (blk_idx < f_blks)
        {
            const std::size_t elem = static_cast<std::size_t>(blk_idx) * 32u + static_cast<std::size_t>(wl);
            const float sig = 1.0f / (1.0f + expf(-inv.fa_gate[elem]));
            const float gated = sig * inv.attn_in_out[elem];
            inv.attn_in_out[elem] = gated;
            quantizeBlock32Exact(gated, attn_q8, attn_meta, elem, static_cast<std::size_t>(blk_idx));
        }
        gridBarrier1024<false>(bar, kGrid, bp, bid < f_blks);
        // Invalidate scalar K-cache and thread uniform activation bases through the barrier so LLVM
        // emits true `s_load_dwordx4` (`address_space(4)`) strictly AFTER `s_dcache_inv` (replacing
        // the 15x `flat_load_dwordx4`/`flat_load_dword` stalls caused by generic non-const scratch ptrs).
        std::uintptr_t aq_addr = reinterpret_cast<std::uintptr_t>(fast_cb::uniformPtr(attn_q8));
        std::uintptr_t am_addr = reinterpret_cast<std::uintptr_t>(fast_cb::uniformPtr(attn_meta));
        __asm__ volatile("s_dcache_inv\n\ts_waitcnt lgkmcnt(0)"
                         : "+s"(aq_addr), "+s"(am_addr)
                         :
                         : "memory");

        // Phase 2: 60x1024 Balanced 42..43-col/CTA True-SMEM-A 1-lane/col S32 Pipe=2 Wo [2560, F] (16 waves = 16 K-parts).
        const int c0 = __builtin_amdgcn_readfirstlane((bid * 2560) / kGrid);
        const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * 2560) / kGrid);
        const int nc = c1 - c0; // 42 or 43
        const auto up_wo = fast_cb::hoistUniformPlanes(inv.wo.quantised, 2560u);
        const auto r_wp = fast_cb::makeSlcBufferRsrc(up_wo.payload);
        const auto r_ws = fast_cb::makeSlcBufferRsrc(up_wo.scales);
        if (lane < nc)
        {
            const std::uint32_t col_u = static_cast<std::uint32_t>(c0 + lane);
            const std::uint32_t pv0 = col_u << 5u;
            const std::uint32_t sv0 = (col_u & ~1u) << 1u;
            const bool odd = (col_u & 1u) != 0u;
            const int b0 = __builtin_amdgcn_readfirstlane(wave * bpp);
            auto ld = [&](int k, uint4 &w0, uint4 &w1, std::uint16_t &sv) __attribute__((always_inline)) {
                const std::uint32_t bk = static_cast<std::uint32_t>(b0 + k);
                w0 = loadBufL1D4Soff(r_wp, pv0, bk * (2560u << 5u));
                w1 = loadBufL1D4Soff(r_wp, pv0 | 16u, bk * (2560u << 5u));
                const std::uint32_t s32 = loadBufL1D32Soff(r_ws, sv0, bk * (2560u << 1u));
                sv = odd ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
            };
            float acc = 0.0f;
            auto cs = [&](int k, const uint4 &w0, const uint4 &w1, std::uint16_t sv) __attribute__((always_inline)) {
                const std::uint32_t bk = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(b0 + k));
                const int4 a0 = loadConstSmemI4(aq_addr, bk << 5u);
                const int4 a1 = loadConstSmemI4(aq_addr, (bk << 5u) | 16u);
                const float asc = loadConstSmemF32(am_addr, bk << 3u);
                int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
                d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                acc = device_fp32_contract::add(
                    acc, device_native_quantised_contract::singleScaleBlock(
                             d, __half2float(__ushort_as_half(sv)), asc));
            };
            uint4 w0A{}, w1A{}, w0B{}, w1B{};
            std::uint16_t sA = 0u, sB = 0u;
            ld(0, w0A, w1A, sA);
#pragma unroll 1
            for (int k = 0; k + 2 < bpp; k += 2)
            {
                ld(k + 1, w0B, w1B, sB); cs(k + 0, w0A, w1A, sA);
                ld(k + 2, w0A, w1A, sA); cs(k + 1, w0B, w1B, sB);
            }
            if ((bpp & 1) == 0)
            {
                ld(bpp - 1, w0B, w1B, sB);
                cs(bpp - 2, w0A, w1A, sA);
                cs(bpp - 1, w0B, w1B, sB);
            }
            else
            {
                cs(bpp - 1, w0A, w1A, sA);
            }
            lds_fold[wave * 44 + lane] = acc;
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (tid < nc)
        {
            float s = 0.0f;
#pragma unroll
            for (int pi = 0; pi < 16; ++pi)
                s = device_fp32_contract::add(s, lds_fold[pi * 44 + tid]);
            inv.attn_proj_out[c0 + tid] = s;
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }

} // namespace llaminar2::rocm::grouped_verifier_qsa::detail

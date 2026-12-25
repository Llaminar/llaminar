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
#include "kernels/rocm/qwen4exp/ROCmInlinePeerPushP4Small.cuh"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifier1024Dense.cuh"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierGDNQSAScalarK.cuh"
#include "kernels/rocm/common/ROCmKernargField.h"
#include "kernels/qwen4exp/QwenSparseMath.h"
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

    /** @brief Exact round-toward-+Inf FP16 encoder for non-negative finite floats (bit-exact with QwenSparseGPU.cuh). */
    __device__ __forceinline__ std::uint16_t qsaEncodeFP16RoundUp1024(float x) noexcept
    {
        if (!isfinite(x))
            return 0x7c00u;
        if (x <= 0.0f)
            return 0u;
        if (x > 65504.0f)
            return 0x7c00u;
        std::uint16_t h = __half_as_ushort(__float2half_rn(x));
        if (h < 0x7c00u && __half2float(__ushort_as_half(h)) < x)
            ++h;
        return h;
    }

    /**
     * @brief Zero-barrier single-Wave64 0-ULP ProvenNoRanking pool block prep (`rotary_dim == 64`, `M == 1`).
     *
     * Executes on idle CTA `kGrid - 2` in Phase 5 concurrently with Q/K RMSNorm + RoPE + KV append.
     */
    __device__ __forceinline__ void qsaPreparePoolBlockWave64Exact(
        const qwen4exp::QwenSparseIndexer &p,
        int prefix_tokens,
        int position_origin,
        unsigned tid) noexcept
    {
        if (tid >= 64u)
            return;
        namespace qsa_detail = llaminar2::qwen4exp::detail;
        const int block = prefix_tokens >> 2;
        if (block >= ((prefix_tokens + 1) >> 2))
            return;
        const int position = position_origin + (block << 2);
        if (position < 0 ||
            (p.rotary_source == qwen4exp::QwenSparseRotarySource::TablePlanes && position >= p.position_capacity) ||
            block >= p.block_capacity)
        {
            __builtin_trap();
        }
        const int part_base = block << 2;
        auto load_elem = [&](int member, unsigned idx) __attribute__((always_inline)) -> float {
            const int token = part_base + member;
            return (token < prefix_tokens)
                ? p.partial_keys[static_cast<std::size_t>(token - part_base) * 128u + idx]
                : p.raw_keys[static_cast<std::size_t>(token - prefix_tokens) * 128u + idx];
        };
        auto wave64_sum_exact = [](float acc) __attribute__((always_inline)) -> float {
            acc += __shfl_down(acc, 32, 64);
            acc += __shfl_down(acc, 16, 64);
            acc += __shfl_down(acc, 8, 64);
            acc += __shfl_down(acc, 4, 64);
            acc += __shfl_down(acc, 2, 64);
            acc += __shfl_down(acc, 1, 64);
            return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, acc), 0));
        };
        auto pool_avg = [&](unsigned idx) __attribute__((always_inline)) -> float {
            float pooled = qsa_detail::roundRepresentation(load_elem(0, idx), p.representation);
            pooled = pooled + qsa_detail::roundRepresentation(load_elem(1, idx), p.representation);
            pooled = pooled + qsa_detail::roundRepresentation(load_elem(2, idx), p.representation);
            pooled = pooled + qsa_detail::roundRepresentation(load_elem(3, idx), p.representation);
            return qsa_detail::roundRepresentation(
                qsa_detail::roundRepresentation(pooled * 0.25f, p.representation), p.representation);
        };
        const float v0 = pool_avg(tid);
        const float v1 = pool_avg(tid + 64u);
        const float kn0 = p.key_norm[tid];
        const float kn1 = p.key_norm[tid + 64u];
        const float sum_sq = wave64_sum_exact(v0 * v0 + v1 * v1);
        const float inverse = 1.0f / sqrtf(sum_sq / 128.0f + p.norm_epsilon);
        const float norm0 = qsa_detail::roundRepresentation((v0 * inverse) * kn0, p.representation);
        const float norm1 = qsa_detail::roundRepresentation((v1 * inverse) * kn1, p.representation);

        const float shfl_p = __shfl_xor(norm0, 32, 64);
        const int pair = static_cast<int>(tid & 31u);
        float nativeCosine = 0.0f, nativeSine = 0.0f;
        qsa_detail::rotaryFactors(
            p.rotary_source, p.cosine, p.sine, position, pair,
            64, p.rope_theta, nativeCosine, nativeSine,
            reinterpret_cast<const float *>(&p.inverse_frequencies));
        const float cosine = qsa_detail::roundRepresentation(nativeCosine, p.representation);
        const float sine = qsa_detail::roundRepresentation(nativeSine, p.representation);
        const float partner = (tid < 32u) ? -shfl_p : shfl_p;
        const float first = qsa_detail::roundRepresentation(norm0 * cosine, p.representation);
        const float second = qsa_detail::roundRepresentation(partner * sine, p.representation);
        const float res0 = qsa_detail::roundRepresentation(first + second, p.representation);
        const float res1 = norm1;
        if (!(isfinite(res0) && isfinite(res1)))
            __builtin_trap();
        const std::size_t out_base = static_cast<std::size_t>(block) * 128u;
        p.pooled_keys[out_base + tid] = res0;
        p.pooled_keys[out_base + tid + 64u] = res1;

        if (p.pooled_keys_q8 != nullptr)
        {
            float max_abs = fmaxf(fabsf(res0), fabsf(res1));
            max_abs = fmaxf(max_abs, __shfl_down(max_abs, 32, 64));
            max_abs = fmaxf(max_abs, __shfl_down(max_abs, 16, 64));
            max_abs = fmaxf(max_abs, __shfl_down(max_abs, 8, 64));
            max_abs = fmaxf(max_abs, __shfl_down(max_abs, 4, 64));
            max_abs = fmaxf(max_abs, __shfl_down(max_abs, 2, 64));
            max_abs = fmaxf(max_abs, __shfl_down(max_abs, 1, 64));
            max_abs = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, max_abs), 0));
            const float scale = max_abs * (1.0f / 127.0f);
            const bool bad = !isfinite(max_abs) || !isfinite(scale) ||
                             (max_abs != 0.0f && (scale < 1.0e-34f || scale > 1.0e34f));
            auto *rec = p.pooled_keys_q8 + block;
            if (bad || max_abs == 0.0f)
            {
                rec->codes[tid] = 0;
                rec->codes[tid + 64u] = 0;
                if (tid == 0u)
                {
                    rec->scale = 0.0f;
                    const std::uint16_t sentinel = bad ? 0x7c00u : 0u;
                    rec->residual_l2_hi = sentinel;
                    rec->proxy_l2_hi = sentinel;
                }
            }
            else
            {
                const float inv_s = 1.0f / scale;
                auto quant_one = [&](float pv, unsigned idx, float &e2_out, float &q2_out) __attribute__((always_inline)) {
                    const float scaled = fminf(127.0f, fmaxf(-127.0f, pv * inv_s));
                    const int qi = static_cast<int>(rintf(scaled));
                    rec->codes[idx] = static_cast<std::int8_t>(qi);
                    const float qval = static_cast<float>(qi) * scale;
                    const float err = fmaf(-static_cast<float>(qi), scale, pv);
                    float e2 = err * err;
                    if (err != 0.0f && !(e2 > 0.0f))
                        e2 = 1.0e-30f;
                    float q2 = qval * qval;
                    if (qval != 0.0f && !(q2 > 0.0f))
                        q2 = 1.0e-30f;
                    e2_out = e2;
                    q2_out = q2;
                };
                float e2_0 = 0.0f, q2_0 = 0.0f, e2_1 = 0.0f, q2_1 = 0.0f;
                quant_one(res0, tid, e2_0, q2_0);
                quant_one(res1, tid + 64u, e2_1, q2_1);
                const float sum_e2 = wave64_sum_exact(e2_0 + e2_1);
                const float sum_q2 = wave64_sum_exact(q2_0 + q2_1);
                if (tid == 0u)
                {
                    rec->scale = scale;
                    rec->residual_l2_hi = qsaEncodeFP16RoundUp1024(sqrtf(sum_e2) * 1.00001f);
                    rec->proxy_l2_hi = qsaEncodeFP16RoundUp1024(sqrtf(sum_q2) * 1.00001f);
                }
            }
        }
    }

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
                    return fast_cb::loadBufL1D16(w_rsrc, off);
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

    /**
     * @brief Zero-LDS wave64 canonical Always-On Hadamard forward transform + Q8_1Block store.
     *
     * Runs inside a single 64-lane wavefront (`lane = tid & 63`, two 32-lane subgroups holding
     * blocks `0..3` and `4..7`). Bit-identical (`0-ULP`) to `quantizeHeadToQ81Host`.
     */
    __device__ __forceinline__ void qsaAppendQ81Head256Wave64(
        const float *head_ptr,
        void *kv_dst,
        llaminar2::kv_hadamard::KVHadamardBasis basis,
        int rotary_dim,
        int lane) noexcept
    {
        namespace kh = llaminar2::kv_hadamard;
        namespace fp = llaminar2::device_fp32_contract;
        const int sub_id = lane >> 5;
        const int sub_lane = lane & 31;
        const int blk_base = sub_id << 2;
        float v[4];
#pragma unroll
        for (int s = 0; s < 4; ++s)
            v[s] = head_ptr[((blk_base + s) << 5) + sub_lane];

        if (basis == kh::KVHadamardBasis::FullHead)
        {
#pragma unroll
            for (int s = 0; s < 4; ++s)
            {
                const int dim = ((blk_base + s) << 5) + sub_lane;
                v[s] = kh::fwhtWarp32Stages(kh::applyDiagonalSign(v[s], dim), sub_lane);
            }
            {
                const float a0 = v[0], b0 = v[1];
                v[0] = fp::add(a0, b0);
                v[1] = fp::add(a0, -b0);
                const float a1 = v[2], b1 = v[3];
                v[2] = fp::add(a1, b1);
                v[3] = fp::add(a1, -b1);
            }
            {
                const float a0 = v[0], b0 = v[2];
                v[0] = fp::add(a0, b0);
                v[2] = fp::add(a0, -b0);
                const float a1 = v[1], b1 = v[3];
                v[1] = fp::add(a1, b1);
                v[3] = fp::add(a1, -b1);
            }
#pragma unroll
            for (int s = 0; s < 4; ++s)
            {
                const float other = __shfl_xor(v[s], 32, 64);
                const float sum = sub_id ? fp::add(other, -v[s]) : fp::add(v[s], other);
                v[s] = fp::multiply(sum, 0.0625f);
            }
        }
        else if (basis == kh::KVHadamardBasis::SplitNoPE64)
        {
            const int rotary_blocks = rotary_dim >> 5;
#pragma unroll
            for (int s = 0; s < 4; s += 2)
            {
                const int b0 = blk_base + s;
                if (b0 >= rotary_blocks)
                {
                    const float a = kh::fwhtWarp32Stages(
                        kh::applyDiagonalSign(v[s], (b0 << 5) + sub_lane), sub_lane);
                    const float b = kh::fwhtWarp32Stages(
                        kh::applyDiagonalSign(v[s + 1], ((b0 + 1) << 5) + sub_lane), sub_lane);
                    v[s] = fp::multiply(fp::add(a, b), 0.125f);
                    v[s + 1] = fp::multiply(fp::add(a, -b), 0.125f);
                }
            }
        }
        auto *dst_blocks = reinterpret_cast<llaminar2::Q8_1Block *>(kv_dst);
#pragma unroll 1
        for (int s = 0; s < 4; ++s)
            kh::quantizeWarp32ToQ81Block(v[s], dst_blocks + (blk_base + s), sub_lane);
    }
#else
    /** @brief Portable wave32 (gfx1100) 64-lane slot Hadamard Q8_1 append using `lds_head[256]`. */
    __device__ __forceinline__ void qsaAppendQ81Head256Slot(
        bool do_write,
        const float *head_ptr,
        void *kv_dst,
        float *lds_head,
        llaminar2::kv_hadamard::KVHadamardBasis basis,
        int rotary_dim,
        int lane) noexcept
    {
        namespace kh = llaminar2::kv_hadamard;
        namespace fp = llaminar2::device_fp32_contract;
        const int sub_id = lane >> 5;
        const int sub_lane = lane & 31;
        const int blk_base = sub_id << 2;
        float v[4]{};
        if (do_write)
        {
#pragma unroll
            for (int s = 0; s < 4; ++s)
                v[s] = head_ptr[((blk_base + s) << 5) + sub_lane];
            if (basis == kh::KVHadamardBasis::FullHead)
            {
#pragma unroll
                for (int s = 0; s < 4; ++s)
                {
                    const int dim = ((blk_base + s) << 5) + sub_lane;
                    v[s] = kh::fwhtWarp32Stages(kh::applyDiagonalSign(v[s], dim), sub_lane);
                }
                {
                    const float a0 = v[0], b0 = v[1];
                    v[0] = fp::add(a0, b0);
                    v[1] = fp::add(a0, -b0);
                    const float a1 = v[2], b1 = v[3];
                    v[2] = fp::add(a1, b1);
                    v[3] = fp::add(a1, -b1);
                }
                {
                    const float a0 = v[0], b0 = v[2];
                    v[0] = fp::add(a0, b0);
                    v[2] = fp::add(a0, -b0);
                    const float a1 = v[1], b1 = v[3];
                    v[1] = fp::add(a1, b1);
                    v[3] = fp::add(a1, -b1);
                }
#pragma unroll
                for (int s = 0; s < 4; ++s)
                    lds_head[((blk_base + s) << 5) + sub_lane] = v[s];
            }
            else if (basis == kh::KVHadamardBasis::SplitNoPE64)
            {
                const int rotary_blocks = rotary_dim >> 5;
#pragma unroll
                for (int s = 0; s < 4; s += 2)
                {
                    const int b0 = blk_base + s;
                    if (b0 >= rotary_blocks)
                    {
                        const float a = kh::fwhtWarp32Stages(
                            kh::applyDiagonalSign(v[s], (b0 << 5) + sub_lane), sub_lane);
                        const float b = kh::fwhtWarp32Stages(
                            kh::applyDiagonalSign(v[s + 1], ((b0 + 1) << 5) + sub_lane), sub_lane);
                        v[s] = fp::multiply(fp::add(a, b), 0.125f);
                        v[s + 1] = fp::multiply(fp::add(a, -b), 0.125f);
                    }
                }
            }
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (do_write)
        {
            if (basis == kh::KVHadamardBasis::FullHead)
            {
                const int partner_base = (sub_id ^ 1) << 2;
#pragma unroll
                for (int s = 0; s < 4; ++s)
                {
                    const float other = lds_head[((partner_base + s) << 5) + sub_lane];
                    const float sum = sub_id ? fp::add(other, -v[s]) : fp::add(v[s], other);
                    v[s] = fp::multiply(sum, 0.0625f);
                }
            }
            auto *dst_blocks = reinterpret_cast<llaminar2::Q8_1Block *>(kv_dst);
#pragma unroll 1
            for (int s = 0; s < 4; ++s)
                kh::quantizeWarp32ToQ81Block(v[s], dst_blocks + (blk_base + s), sub_lane);
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
    }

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
    template <int HcCB, int QkvCB, int HcUpCB = HcCB>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierQSAPre1024Kernel(GroupedVerifierQSAPreInvocation inv)
    {
        static_assert(fast_cb::kHasFastPath<HcCB> && fast_cb::kHasFastPath<HcUpCB>,
                      "1024-thread fast QSA Pre requires fast HC codebooks");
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
        // Optional Phase 0: Exact 0-ULP MTP InputMix (`norm_hidden` +
        //                   `norm_embedding` + `concat` + `eh_proj` across 4*live)
        // =====================================================================
        if (__builtin_expect(inv.has_mtp_input_mix, 0))
        {
            const int H_m = __builtin_amdgcn_readfirstlane(inv.hc.hidden);
            const int K_m = H_m << 1;
            const int b_per_h = H_m >> 5;
            const std::size_t m_cap = static_cast<std::size_t>(inv.row_capacity);
            const std::size_t h_u = static_cast<std::size_t>(H_m);
            const std::size_t bh_u = static_cast<std::size_t>(b_per_h);

            auto *raw_m = static_cast<std::uint8_t *>(inv.scratch);
            auto *concat_q8 = reinterpret_cast<std::int8_t *>(raw_m + align64(kBarrierBytes));
            auto *concat_meta = reinterpret_cast<float2 *>(
                raw_m + align64(kBarrierBytes) + align64(m_cap * 4u * 2u * h_u * sizeof(std::int8_t)));

            const int n_hidden_tasks = live * 4;
            const int total_p1_tasks = n_hidden_tasks + live;
#pragma unroll 1
            for (int task = bid; task < total_p1_tasks; task += gdim)
            {
                if (task < n_hidden_tasks)
                {
                    const int branch = task & 3;
                    const std::size_t base = static_cast<std::size_t>(task) * h_u;
                    const float *src = inv.mtp_mix.hidden_in + base;
                    const float *gain = inv.mtp_mix.hidden_norm_gamma + static_cast<std::size_t>(branch) * h_u;
                    float *nh_dst = inv.mtp_mix.norm_hidden_out + base;
                    float *cc_hi = inv.mtp_mix.concat_out
                        ? (inv.mtp_mix.concat_out + (static_cast<std::size_t>(task) * 2u + 1u) * h_u)
                        : nullptr;
                    const std::size_t q8_slot = static_cast<std::size_t>(task) * 2u + 1u;
                    std::int8_t *q8_hi = concat_q8 + q8_slot * h_u;
                    float2 *meta_hi = concat_meta + q8_slot * bh_u;

                    float partial = 0.0f;
                    if (tid < 256)
                    {
#pragma unroll 1
                        for (int c = tid; c < H_m; c += 256)
                        {
                            const float x = src[c];
                            partial = fmaf(x, x, partial);
                        }
                    }
                    (void)qwen4exp::branch_norm_native::squareSum<
                        qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                        partial, shared.prefix, static_cast<unsigned>(tid), tid < 256);
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(
                        shared.prefix[0], H_m, inv.mtp_mix.eps);
#pragma unroll 1
                    for (int c = tid; c < H_m; c += kThreads1024)
                    {
                        const float nv = qwen4exp::branch_norm_native::normalizedElement(src[c], inv_rms, gain[c]);
                        nh_dst[c] = nv;
                        if (cc_hi) cc_hi[c] = nv;
                    }
                    workgroupJoin<WorkgroupJoinMemory::GlobalAndLDS>();
                    const int sg = tid >> 5;
                    const int wl = tid & 31;
                    constexpr int kSgStride = kThreads1024 >> 5;
#pragma unroll 1
                    for (int b = sg; b < b_per_h; b += kSgStride)
                    {
                        const std::size_t c_off = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                        quantizeBlock32Exact<false>(nh_dst[c_off], q8_hi, meta_hi, c_off, static_cast<std::size_t>(b));
                    }
                }
                else
                {
                    const int row = task - n_hidden_tasks;
                    const std::size_t row_off = static_cast<std::size_t>(row) * h_u;
                    const std::size_t b0_q8 = (static_cast<std::size_t>(row) * 8u) * h_u;
                    const std::size_t b0_meta = (static_cast<std::size_t>(row) * 8u) * bh_u;
                    const float *row_in = inv.mtp_mix.embedding_in + row_off;
                    const float *gamma = inv.mtp_mix.embedding_norm_gamma;
                    float *row_out = inv.mtp_mix.norm_embedding_out + row_off;

                    float *warp_sums = shared.prefix;
                    const int cols4 = H_m >> 2;
                    const auto *in4 = reinterpret_cast<const float4 *>(row_in);
                    const auto *g4 = reinterpret_cast<const float4 *>(gamma);
                    auto *out4 = reinterpret_cast<float4 *>(row_out);

                    if (tid < 256)
                    {
                        float sum_sq = 0.0f;
#pragma unroll 1
                        for (int i = tid; i < cols4; i += 256)
                        {
                            const float4 v = in4[i];
                            sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                        }
#if defined(__GFX9__)
                        sum_sq += __shfl_xor(sum_sq, 32);
                        sum_sq += __shfl_xor(sum_sq, 16);
                        sum_sq += __shfl_xor(sum_sq, 8);
                        sum_sq += __shfl_xor(sum_sq, 4);
                        sum_sq += __shfl_xor(sum_sq, 2);
                        sum_sq += __shfl_xor(sum_sq, 1);
                        if ((tid & 63) == 0)
                            warp_sums[tid >> 6] = sum_sq;
#else
                        sum_sq += __shfl_xor(sum_sq, 16, 32);
                        sum_sq += __shfl_xor(sum_sq, 8, 32);
                        sum_sq += __shfl_xor(sum_sq, 4, 32);
                        sum_sq += __shfl_xor(sum_sq, 2, 32);
                        sum_sq += __shfl_xor(sum_sq, 1, 32);
                        if ((tid & 31) == 0)
                            warp_sums[tid >> 5] = sum_sq;
#endif
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
#if defined(__GFX9__)
                    if (tid < 4)
                    {
                        float ts = warp_sums[tid];
                        ts += __shfl_xor(ts, 2);
                        ts += __shfl_xor(ts, 1);
                        if (tid == 0)
                            warp_sums[0] = ts;
                    }
#else
                    if (tid == 0)
                    {
                        const float w0 = warp_sums[0] + warp_sums[1];
                        const float w1 = warp_sums[2] + warp_sums[3];
                        const float w2 = warp_sums[4] + warp_sums[5];
                        const float w3 = warp_sums[6] + warp_sums[7];
                        warp_sums[0] = (w0 + w2) + (w1 + w3);
                    }
#endif
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const float inv_rms = rsqrtf(warp_sums[0] * (1.0f / static_cast<float>(H_m)) + inv.mtp_mix.eps);
#pragma unroll 1
                    for (int i = tid; i < cols4; i += kThreads1024)
                    {
                        const float4 v = in4[i];
                        const float4 g = g4[i];
                        out4[i] = make_float4(v.x * inv_rms * g.x, v.y * inv_rms * g.y,
                                              v.z * inv_rms * g.z, v.w * inv_rms * g.w);
                    }
                    workgroupJoin<WorkgroupJoinMemory::GlobalAndLDS>();
                    const int sg = tid >> 5;
                    const int wl = tid & 31;
                    constexpr int kSgStride = kThreads1024 >> 5;
#pragma unroll 1
                    for (int b = sg; b < b_per_h; b += kSgStride)
                    {
                        const int off = (b << 5) + wl;
                        quantizeBlock32Exact<false>(
                            row_out[off], concat_q8 + b0_q8, concat_meta + b0_meta,
                            static_cast<std::size_t>(off), static_cast<std::size_t>(b));
                    }
                    workgroupJoin<WorkgroupJoinMemory::GlobalAndLDS>();
                    const int h_u4 = H_m >> 4;
                    const auto *src_q8_u4 = reinterpret_cast<const uint4 *>(concat_q8 + b0_q8);
#pragma unroll 1
                    for (int br = 1; br < 4; ++br)
                    {
                        auto *dst_q8_u4 = reinterpret_cast<uint4 *>(
                            concat_q8 + (static_cast<std::size_t>(row * 4 + br) * 2u) * h_u);
#pragma unroll 1
                        for (int i = tid; i < h_u4; i += kThreads1024)
                            dst_q8_u4[i] = src_q8_u4[i];
                        auto *dst_meta = concat_meta + (static_cast<std::size_t>(row * 4 + br) * 2u) * bh_u;
#pragma unroll 1
                        for (int b = tid; b < b_per_h; b += kThreads1024)
                            dst_meta[b] = concat_meta[b0_meta + static_cast<std::size_t>(b)];
                    }
                    if (inv.mtp_mix.concat_out)
                    {
                        const auto *ne4 = reinterpret_cast<const float4 *>(row_out);
#pragma unroll 1
                        for (int br = 0; br < 4; ++br)
                        {
                            auto *cc_lo4 = reinterpret_cast<float4 *>(
                                inv.mtp_mix.concat_out + (static_cast<std::size_t>(row * 4 + br) * 2u) * h_u);
#pragma unroll 1
                            for (int i = tid; i < cols4; i += kThreads1024)
                                cc_lo4[i] = ne4[i];
                        }
                    }
                }
                if (task + gdim < total_p1_tasks)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            gridBarrier1024<false, true>(hc_sc.bar, grid_size, barrier_phase, bid < total_p1_tasks);

            const int mix_rows = live * 4;
            const int c_begin_m = (bid * H_m) / gdim;
            const int c_end_m = ((bid + 1) * H_m) / gdim;
            if (c_begin_m < c_end_m)
            {
                auto *lds_raw_m = reinterpret_cast<std::uint8_t *>(shared.prefix);
                auto *lds_fold_m = reinterpret_cast<float *>(lds_raw_m + kDense1024FoldOffBytes);
                const auto up_fc = fast_cb::hoistUniformPlanes(
                    inv.mtp_mix.fc.quantised, static_cast<std::uint32_t>(H_m));
                const QSAQkvStore1024 st_fc{inv.mtp_mix.projected_out, nullptr, H_m, false};
                const int r_step_m = stageMaxRows1024(K_m);
                constexpr int kMaxChunkM = (QkvCB == 19) ? kBalancedMaxChunkColsQ8 : kBalancedMaxChunkColsQuant;
#pragma unroll 1
                for (int r_base = 0; r_base < mix_rows; r_base += r_step_m)
                {
                    const int r_cnt = __builtin_amdgcn_readfirstlane(
                        (mix_rows - r_base < r_step_m) ? (mix_rows - r_base) : r_step_m);
                    std::int8_t *lds_q8 = nullptr;
                    float2 *lds_meta = nullptr;
                    stageActQ8Chunk1024(concat_q8, concat_meta, r_base, r_cnt, K_m, lds_raw_m, lds_q8, lds_meta);
#pragma unroll 1
                    for (int c_cur = c_begin_m; c_cur < c_end_m; c_cur += kMaxChunkM)
                    {
                        const int chunk_n = (c_end_m - c_cur < kMaxChunkM) ? (c_end_m - c_cur) : kMaxChunkM;
                        denseQuantisedProjStagedChunk1024<QkvCB>(
                            up_fc, inv.mtp_mix.fc.k_partitions, c_cur, chunk_n, r_base, r_cnt, K_m,
                            lds_q8, lds_meta, decoder, lds_fold_m, st_fc);
                        if (c_cur + chunk_n < c_end_m)
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                    if (r_base + r_step_m < mix_rows)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
            gridBarrier1024<false, true>(hc_sc.bar, grid_size, barrier_phase, c_begin_m < c_end_m);
        }

        // =====================================================================
        // Phases 1-3: 60x1024 Exact 0-ULP HC Prefix -> mixed_out + mixed_q8/meta
        // =====================================================================
        if constexpr (HcCB == 19 && HcUpCB == 19)
        {
            executeVerifierHCPrefix1024Q8<true, false>(
                inv.hc, hc_sc, live, shared.prefix, barrier_phase);
        }
        else
        {
            executeVerifierHCPrefix1024CB<HcCB, HcUpCB, true, false>(
                inv.hc, hc_sc, live, shared.prefix, barrier_phase);
        }

        // =====================================================================
        // Phase 4: Zero-Duplicate-Quarter-Wave Balanced-Col slc-Only Wq/Wk/Wv (SGPR Act Broadcast!)
        //          + 4-Team 8-Row BF16 qsa_key/query
        // =====================================================================
        const int H = __builtin_amdgcn_readfirstlane(inv.hc.hidden);
        const int q_stride = __builtin_amdgcn_readfirstlane(inv.local_q_heads * 256);
        const int kv_stride = __builtin_amdgcn_readfirstlane(inv.local_kv_heads * 256);
        const int wq_n = __builtin_amdgcn_readfirstlane(inv.wq.n);
        bool p4_wrote = true;
        {
            const bool run_key = inv.has_qsa_indexer;
            const bool run_query =
                inv.has_qsa_indexer && inv.has_query_proj &&
                (!inv.query_ranking_only_guard ||
                 (__builtin_amdgcn_readfirstlane(*inv.d_cached_tokens) + live >
                  qwen4exp::QwenSparseFirstRankingLogicalRow));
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
                    if (__builtin_expect(op.encoding == WeightEncoding::BF16 && (H == 2560 || H == 2048), 1))
                    {
                        floatingProj4Cols8RowsBF161024(
                            op.floating_weights, n_cols, c0, live, inv.hc.mixed_out, dst, shared.prefix, H);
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
        const bool do_kv_append = inv.has_qsa_indexer || inv.has_dense_kv_append;
        const bool advance_kv_cursors = inv.has_dense_kv_append || (inv.d_ring_head_mut != nullptr);
        const int orig_ring_head = do_kv_append ? __builtin_amdgcn_readfirstlane(*inv.d_ring_head) : 0;
        const int orig_cached_tokens = advance_kv_cursors ? __builtin_amdgcn_readfirstlane(*inv.d_cached_tokens) : 0;
        gridBarrier1024(hc_sc.bar, grid_size, barrier_phase, p4_wrote);

        // =====================================================================
        // Phase 5: 60-CU-Wide Q/K RMSNorm + RoPE + FP16 KV Append + RetainCandidates
        // =====================================================================
        if (advance_kv_cursors && bid == 0 && tid == 0)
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
                        const bool write_fp16_kv = write_kv && !inv.kv_is_q8_1;
                        qsaNormAndRoPE256Wave64(
                            k_head, inv.k_norm_gamma, inv.qk_norm_eps,
                            !inv.skip_k_rope, pos, inv.rotary_dim, inv.rope_neg_log_theta,
                            write_fp16_kv, write_fp16_kv ? (static_cast<std::uint8_t *>(inv.kv_keys_data) + kv_off) : nullptr,
                            lane);
                        if (write_kv)
                        {
                            const float *v_head = inv.V_out +
                                                  static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_stride) +
                                                  static_cast<std::size_t>(kh) * 256u;
                            if (__builtin_expect(inv.kv_is_q8_1, 0))
                            {
                                __threadfence_block();
                                qsaAppendQ81Head256Wave64(
                                    k_head, static_cast<std::uint8_t *>(inv.kv_keys_data) + kv_off,
                                    inv.kv_k_hadamard_basis, inv.rotary_dim, lane);
                                qsaAppendQ81Head256Wave64(
                                    v_head, static_cast<std::uint8_t *>(inv.kv_values_data) + kv_off,
                                    inv.kv_v_hadamard_basis, 0, lane);
                            }
                            else
                            {
                                const float4 vv = *reinterpret_cast<const float4 *>(v_head + lane * 4);
                                auto *dst_v2 = reinterpret_cast<uint2 *>(
                                                   static_cast<std::uint8_t *>(inv.kv_values_data) + kv_off) +
                                               lane;
                                *dst_v2 = make_uint2(packHalf2BitsExact(vv.x, vv.y), packHalf2BitsExact(vv.z, vv.w));
                            }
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
                const bool write_fp16_kv = write_kv && !inv.kv_is_q8_1;
                qsaNormAndRoPE256Slot(
                    active, head_ptr, gamma, inv.qk_norm_eps,
                    do_rope, pos, inv.rotary_dim, inv.rope_neg_log_theta,
                    shared.norm.head_buf[safe_slot], shared.norm.sg_sq[safe_slot],
                    write_fp16_kv, write_fp16_kv ? (static_cast<std::uint8_t *>(inv.kv_keys_data) + kv_off) : nullptr,
                    lane);
                if (inv.kv_is_q8_1)
                {
                    const bool do_q81_kv = active && !is_q && write_kv;
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (do_q81_kv)
                        __threadfence_block();
                    qsaAppendQ81Head256Slot(
                        do_q81_kv, head_ptr,
                        do_q81_kv ? (static_cast<std::uint8_t *>(inv.kv_keys_data) + kv_off) : nullptr,
                        shared.norm.head_buf[safe_slot],
                        inv.kv_k_hadamard_basis, inv.rotary_dim, lane);
                    const float *v_head = do_q81_kv
                        ? (inv.V_out +
                           static_cast<std::size_t>(kv_row) * static_cast<std::size_t>(kv_stride) +
                           static_cast<std::size_t>(kv_kh) * 256u)
                        : nullptr;
                    qsaAppendQ81Head256Slot(
                        do_q81_kv, v_head,
                        do_q81_kv ? (static_cast<std::uint8_t *>(inv.kv_values_data) + kv_off) : nullptr,
                        shared.norm.head_buf[safe_slot],
                        inv.kv_v_hadamard_basis, 0, lane);
                }
                else if (active && !is_q && write_kv)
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
            for (int idx = bid * kThreads1024 + tid; idx < total_floats; idx += gdim * kThreads1024)
                inv.retained_raw_key_out[idx] = inv.raw_key_out[idx];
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
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        if (inv.inline_out_peer_push_enabled && live == 1 && (H == 2048 || H == 2560))
        {
            if (inline_pp::rocmRetireLastCTA(
                    bar + inline_pp::kRetireCounterWordOffset,
                    reinterpret_cast<std::uint32_t *>(lds_raw + inline_pp::kRetireLdsFlagByteOffset),
                    grid_size, tid))
            {
                if (H == 2048)
                    inline_pp::rocmInlinePeerPushP4Small<true, 2048u>(
                        inv.inline_out_peer_push, inv.attn_proj_out, inv.attn_proj_out, lds_raw);
                else
                    inline_pp::rocmInlinePeerPushP4Small<true, 2560u>(
                        inv.inline_out_peer_push, inv.attn_proj_out, inv.attn_proj_out, lds_raw);
            }
        }
#endif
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
        constexpr int kGrid = 56;
        using Inv = GroupedVerifierQSAPreInvocation;
        __shared__ VerifierQSA1024PreShared<QkvCB> shared;

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;

        if (__builtin_expect(live > 0, 1))
        {
            std::size_t tail_off = 0;
            unsigned barrier_phase = 0u;
            const int q_stride = __builtin_amdgcn_readfirstlane(inv.local_q_heads * 256);
            const int kv_stride = __builtin_amdgcn_readfirstlane(inv.local_kv_heads * 256);
            const int wq_n = __builtin_amdgcn_readfirstlane(inv.wq.n);
            auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
            auto *lds_fold = reinterpret_cast<float *>(lds_raw + kDense1024FoldOffBytes);
            const bool is_fast_sk8 =
                (QkvCB == 19 || QkvCB == 8) &&
                (inv.row_capacity >= 2 && inv.row_capacity <= 8 && wq_n == 3072 && kv_stride == 512 &&
                 inv.wq.k_partitions == 16 && inv.wk.k_partitions == 16 && inv.wv.k_partitions == 16);
            const VerifierHCScratch hc_sc =
                bindHCScratch(inv.scratch, is_fast_sk8 ? 8 : inv.row_capacity, H, R, tail_off);

            if constexpr (QkvCB == 19 || QkvCB == 8)
            {
                if (__builtin_expect(is_fast_sk8, 1))
                {
                    // Phases 1-3: Proven 2L/col Pipe=4 Compact8 HC Prefix (idle-CTA HC_Down preload, FP32 Injection
                    // deferred to Phase 5 -> 0 us!) + Transposed Phase-3c mixed_q8_T emitter + s_dcache_inv!
                    executeVerifierHCPrefix1024Compact8<false, false, true, false>(inv.hc, hc_sc, live, shared.prefix, barrier_phase);
                    emitMixedQ8TransposedExact<8, false>(inv.hc.mixed_out, hc_sc, live, barrier_phase);

                    // Phase 4 Pass 1: Zero-LDS-Act Scalar-K$ 56 CTAs x 64 lanes = 3,584 cols (`48 Q + 8 K`)
                    auto *s_fold = reinterpret_cast<float *>(lds_raw);                    // 32,768 B (Pass 1)
                    auto *s_qh_lut = reinterpret_cast<std::uint32_t *>(lds_raw + 54272u); //  1,024 B (persists)
                    const auto *mixed_sc_T = reinterpret_cast<const float *>(hc_sc.mixed_meta);
                    const bool p1_is_q = (bid < 48);
                    const int p1_c0 = __builtin_amdgcn_readfirstlane(p1_is_q ? (bid << 6) : ((bid - 48) << 6));
                    const std::uint32_t p1_n = p1_is_q ? 3072u : 512u;
                    const auto p1_up = fast_cb::hoistUniformPlanes(
                        p1_is_q ? inv.wq.quantised : inv.wk.quantised, p1_n);
                    if constexpr (QkvCB == 8)
                    {
                        initQ6KHighBitLut256(s_qh_lut, tid);
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                    auto storeP1 = [&](int row, int col, float val) __attribute__((always_inline)) {
                        if (p1_is_q)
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
                            inv.K_out[static_cast<std::size_t>(row) * 512u + static_cast<std::size_t>(col)] = val;
                        }
                    };
                    scalarKProj64Exact<QkvCB, 8, 5>(
                        p1_up, p1_n, p1_c0, 64, live,
                        hc_sc.mixed_q8, mixed_sc_T, nullptr, s_qh_lut, s_fold, storeP1);
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    // Phase 4 Pass 2: Simultaneous 56-CU (32-CTA Per-Wave LDS `Wv[0..511]` (2x256) || 24-CTA `qsa_key`)
                    float *ret_out = phaseKernargField<Inv, bool, offsetof(Inv, has_retain_candidates)>()
                        ? phaseKernargField<Inv, float *, offsetof(Inv, retained_raw_key_out)>()
                        : nullptr;
                    if (bid < 32)
                    {
#pragma unroll 1
                        for (int vp = 0; vp < 2; ++vp)
                        {
                            tailLDS32ProjExact<QkvCB, 8, 512>(
                                inv.wv.quantised, vp << 8, bid, live,
                                hc_sc.mixed_q8, mixed_sc_T, s_qh_lut, lds_raw, inv.V_out, [](int) {});
                            if (vp == 0)
                                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        }
                    }
                    else
                    {
                        const int kb_id = bid - 32; // 0..23 -> 24 x 4 = 96 cols, plus kb_id < 8 -> 8 x 4 = 32 cols = 128 exact!
                        const int k_passes = (kb_id < 8) ? 2 : 1;
#pragma unroll 1
                        for (int kp = 0; kp < k_passes; ++kp)
                        {
                            floatingProj4Cols8RowsBF16Compact8(
                                inv.qsa_key.floating_weights, 128, (kb_id + kp * 24) * 4, live,
                                inv.hc.mixed_out, inv.raw_key_out, shared.prefix, ret_out, 4);
                            if (kp + 1 < k_passes)
                                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        }
                    }

                    // Optional 1-pass `1.000x`-HBM2 BF16 `qsa_query` (`56 CTAs x 9..10 cols`, 64 KB LDS)
                    const bool run_query =
                        inv.has_query_proj &&
                        (!inv.query_ranking_only_guard ||
                         (__builtin_amdgcn_readfirstlane(*inv.d_cached_tokens) + live >
                          qwen4exp::QwenSparseFirstRankingLogicalRow));
                    if (__builtin_expect(run_query, 0))
                    {
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        const int qc0 = __builtin_amdgcn_readfirstlane((bid * 512) / kGrid);
                        const int qc1 = __builtin_amdgcn_readfirstlane(((bid + 1) * 512) / kGrid);
                        bf16QueryOnePassM8Exact(
                            inv.qsa_query.floating_weights, qc0, live,
                            inv.hc.mixed_out, inv.query_out, shared.prefix, qc1 - qc0);
                    }
                }
                else
                {
                    executeVerifierHCPrefix1024Compact8<true, false, true>(inv.hc, hc_sc, live, shared.prefix, barrier_phase);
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
                executeVerifierHCPrefix1024Compact8<true, false, true>(inv.hc, hc_sc, live, shared.prefix, barrier_phase);
                constexpr bool kNeedsIQ = (QkvCB == 12 || QkvCB == 13);
                const NativeEmbeddingIQTables empty_iq{};
                rocm_q8_residual::NativeDecoder decoder(kNeedsIQ ? inv.iq_tables : empty_iq);
                std::int8_t *lds_q8 = nullptr;
                float2 *lds_meta = nullptr;
                stageActQ8Chunk1024(hc_sc.mixed_q8, hc_sc.mixed_meta, 0, live, H, lds_raw, lds_q8, lds_meta);

                const int n_tot = wq_n + (kv_stride << 1);
                constexpr int kGroups = 2 * kGrid;
                const int g_q_est = __builtin_amdgcn_readfirstlane((kGroups * wq_n + (n_tot >> 1)) / n_tot);
                const int g_kv = __builtin_amdgcn_readfirstlane((kGroups - g_q_est) >> 1);
                const int g_q = kGroups - (g_kv << 1);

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
                            const bool kv_is_q8_1 = phaseKernargField<Inv, bool, offsetof(Inv, kv_is_q8_1)>();
                            auto *k_dst = static_cast<std::uint8_t *>(
                                              phaseKernargField<Inv, void *, offsetof(Inv, kv_keys_data)>()) +
                                          kv_off;
                            auto *v_dst = static_cast<std::uint8_t *>(
                                              phaseKernargField<Inv, void *, offsetof(Inv, kv_values_data)>()) +
                                          kv_off;
                            qsaNormAndRoPE256Wave64(
                                k_head, phaseKernargField<Inv, const float *, offsetof(Inv, k_norm_gamma)>(),
                                qk_eps, !phaseKernargField<Inv, bool, offsetof(Inv, skip_k_rope)>(),
                                pos, rdim, neg_log_theta, !kv_is_q8_1, k_dst, lane);
                            const float *v_head = phaseKernargField<Inv, float *, offsetof(Inv, V_out)>() +
                                                  static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_st) +
                                                  static_cast<std::size_t>(kh) * 256u;
                            if (__builtin_expect(kv_is_q8_1, 0))
                            {
                                __threadfence_block();
                                qsaAppendQ81Head256Wave64(
                                    k_head, k_dst,
                                    phaseKernargField<Inv, llaminar2::kv_hadamard::KVHadamardBasis, offsetof(Inv, kv_k_hadamard_basis)>(),
                                    rdim, lane);
                                qsaAppendQ81Head256Wave64(
                                    v_head, v_dst,
                                    phaseKernargField<Inv, llaminar2::kv_hadamard::KVHadamardBasis, offsetof(Inv, kv_v_hadamard_basis)>(),
                                    0, lane);
                            }
                            else
                            {
                                const float4 vv = *reinterpret_cast<const float4 *>(v_head + lane * 4);
                                auto *dst_v2 = reinterpret_cast<uint2 *>(v_dst) + lane;
                                *dst_v2 = make_uint2(packHalf2BitsExact(vv.x, vv.y), packHalf2BitsExact(vv.z, vv.w));
                            }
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
     * @brief L1I-compact, 0-spill MI50 canonical TP=4 Scalar-K$ QSA Pre megakernel for Qwen4-35B-A3B
     *        (`row_capacity in [2..8]`, `H = 2048`, `R = 256`, `LocalQ = 4`, `LocalKV = 1`, `wq_n = 2048`,
     *        `kv_stride = 256`, `kp = 16`, `BF16` indexer).
     *
     * Fits ALL of `Q` (32 CTAs), `K` (4 CTAs), `V` (4 CTAs), and `qsa_key` (16 CTAs x 8 cols -> 2 passes of 4 cols)
     * into ONE SINGLE 56-CTA Phase-4 pass with ZERO Pass-2 `V` stall!
     */
    template <int HcCB, int QkvCB, int LocalQ = 4, int LocalKV = 1>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierQSAPreCompact8_2048Kernel(GroupedVerifierQSAPreInvocation inv)
    {
        static_assert(HcCB == 19, "Compact8_2048 QSA Pre requires Q8_0 HC prefix");
        static_assert(QkvCB == 19 || QkvCB == 8, "Compact8_2048 QSA Pre supports Q8_0 (19) and Q6_K (8)");
        static_assert((LocalQ == 4 && LocalKV == 1) || (LocalQ == 16 && LocalKV == 2),
                      "Compact8_2048 QSA Pre supports TP=4 (4,1) and 1xMI50 (16,2)");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2048;
        constexpr int R = 256;
        constexpr int kGrid = 56;
        constexpr int kWqN = LocalQ * 512;
        constexpr int kKvN = LocalKV * 256;
        constexpr int kQCtas = kWqN >> 6;  // 32 (TP=4) or 128 (1xMI50)
        constexpr int kKvCtas = kKvN >> 6; //  4 (TP=4) or   8 (1xMI50)
        using Inv = GroupedVerifierQSAPreInvocation;
        __shared__ VerifierQSA1024PreShared<QkvCB> shared;

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;

        if (__builtin_expect(live > 0, 1))
        {
            std::size_t tail_off = 0;
            unsigned barrier_phase = 0u;
            constexpr int q_stride = LocalQ * 256;
            constexpr int kv_stride = kKvN;
            auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
            const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, 8, H, R, tail_off);

            // Phases 1-3: Native H=2048 R=256 Q8 HC Prefix (handles Absent/FP32/Q8_0 injection) + transposed mixed_q8_T!
            executeVerifierHCPrefix1024Q8<false, false, true>(inv.hc, hc_sc, live, shared.prefix, barrier_phase);
            emitMixedQ8TransposedExact<8, false, 64>(inv.hc.mixed_out, hc_sc, live, barrier_phase);

            // Phase 4: Scalar-K$ Q/K/V + BF16 qsa_key (+ optional qsa_query)
            auto *s_fold = reinterpret_cast<float *>(lds_raw);                    // 32,768 B
            auto *s_qh_lut = reinterpret_cast<std::uint32_t *>(lds_raw + 54272u); //  1,024 B
            const auto *mixed_sc_T = reinterpret_cast<const float *>(hc_sc.mixed_meta);
            float *ret_out = phaseKernargField<Inv, bool, offsetof(Inv, has_retain_candidates)>()
                ? phaseKernargField<Inv, float *, offsetof(Inv, retained_raw_key_out)>()
                : nullptr;

            if constexpr (QkvCB == 8)
            {
                initQ6KHighBitLut256(s_qh_lut, tid);
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }

            auto runQkvTile = [&](int tile) __attribute__((always_inline)) {
                constexpr int kQEnd = kQCtas;
                constexpr int kKEnd = kQEnd + kKvCtas;
                const bool p1_is_q = (tile < kQEnd);
                const bool p1_is_k = (!p1_is_q && tile < kKEnd);
                const int p1_c0 = __builtin_amdgcn_readfirstlane(
                    p1_is_q ? (tile << 6) : (p1_is_k ? ((tile - kQEnd) << 6) : ((tile - kKEnd) << 6)));
                const std::uint32_t p1_n = p1_is_q ? static_cast<std::uint32_t>(kWqN) : static_cast<std::uint32_t>(kKvN);
                const auto p1_up = fast_cb::hoistUniformPlanes(
                    p1_is_q ? inv.wq.quantised : (p1_is_k ? inv.wk.quantised : inv.wv.quantised), p1_n);
                auto storeP1 = [&](int row, int col, float val) __attribute__((always_inline)) {
                    if (p1_is_q)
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
                    else if (p1_is_k)
                    {
                        inv.K_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_stride) +
                                  static_cast<std::size_t>(col)] = val;
                    }
                    else
                    {
                        inv.V_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_stride) +
                                  static_cast<std::size_t>(col)] = val;
                    }
                };
                scalarKProj64Exact<QkvCB, 8, 4>(
                    p1_up, p1_n, p1_c0, 64, live,
                    hc_sc.mixed_q8, mixed_sc_T, nullptr, s_qh_lut, s_fold, storeP1);
            };

            if constexpr (LocalQ == 4)
            {
                if (bid < 40)
                {
                    runQkvTile(bid);
                }
                else
                {
                    const int kb_id = bid - 40; // 0..15 -> 16 CTAs x 2 passes x 4 cols = 128 exact!
#pragma unroll 1
                    for (int kp = 0; kp < 2; ++kp)
                    {
                        floatingProj4Cols8RowsBF16Compact8<2048>(
                            inv.qsa_key.floating_weights, 128, (kb_id + kp * 16) * 4, live,
                            inv.hc.mixed_out, inv.raw_key_out, shared.prefix, ret_out, 4);
                        if (kp == 0)
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                }
            }
            else
            {
                constexpr int kVEnd = kQCtas + (kKvCtas << 1); // 144 tiles
#pragma unroll 1
                for (int tile = bid; tile < kVEnd; tile += kGrid)
                {
                    runQkvTile(tile);
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
                // 32 CTAs x 4 cols = 128 cols of BF16 qsa_key in ONE single pass!
                if (bid < 32)
                {
                    floatingProj4Cols8RowsBF16Compact8<2048>(
                        inv.qsa_key.floating_weights, 128, bid * 4, live,
                        inv.hc.mixed_out, inv.raw_key_out, shared.prefix, ret_out, 4);
                }
            }

            // Optional 1-pass `1.000x`-HBM2 BF16 `qsa_query` (`56 CTAs x 9..10 cols`, 64 KB LDS)
            const bool run_query =
                inv.has_query_proj &&
                (!inv.query_ranking_only_guard ||
                 (__builtin_amdgcn_readfirstlane(*inv.d_cached_tokens) + live >
                  qwen4exp::QwenSparseFirstRankingLogicalRow));
            if (__builtin_expect(run_query, 0))
            {
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                const int qc0 = __builtin_amdgcn_readfirstlane((bid * 512) / kGrid);
                const int qc1 = __builtin_amdgcn_readfirstlane(((bid + 1) * 512) / kGrid);
                bf16QueryOnePassM8Exact<2048>(
                    inv.qsa_query.floating_weights, qc0, live,
                    inv.hc.mixed_out, inv.query_out, shared.prefix, qc1 - qc0);
            }

            gridBarrier1024<false>(hc_sc.bar, kGrid, barrier_phase, true);

            // Phase 5: Wave64 Q/K RMSNorm + RoPE + FP16/Q8_1 KV Append || Step-0 Replay + SnapshotPrior (CTA 0 waves 12..13)
            {
                constexpr int lqh = LocalQ;
                constexpr int lkvh = LocalKV;
                constexpr int kQShift = (LocalQ == 4) ? 2 : 4;
                constexpr int kQMask = LocalQ - 1;
                constexpr int kKvShift = (LocalKV == 1) ? 0 : 1;
                constexpr int kKvMask = LocalKV - 1;
                constexpr int kPhase5MaxWaves = (LocalQ == 4) ? 1 : 3;
                const int total_q_heads = live * lqh;
                const int total_kv_heads = live * lkvh;
                const int total_heads = total_q_heads + total_kv_heads;
                const int ring_head = __builtin_amdgcn_readfirstlane(
                    *phaseKernargField<Inv, const std::int32_t *, offsetof(Inv, d_ring_head)>());
                const int kv_cap = __builtin_amdgcn_readfirstlane(
                    phaseKernargField<Inv, int, offsetof(Inv, kv_token_capacity)>());
                if (ring_head < 0 || ring_head >= kv_cap)
                    __builtin_trap();
                const int task = wave * kGrid + bid;
                if (wave < kPhase5MaxWaves && task < total_heads)
                {
                    const auto *pos_dev = phaseKernargField<Inv, const std::int32_t *, offsetof(Inv, position_ids_device)>();
                    const int first_pos = phaseKernargField<Inv, int, offsetof(Inv, first_position)>();
                    const float qk_eps = phaseKernargField<Inv, float, offsetof(Inv, qk_norm_eps)>();
                    const int rdim = phaseKernargField<Inv, int, offsetof(Inv, rotary_dim)>();
                    const float neg_log_theta = phaseKernargField<Inv, float, offsetof(Inv, rope_neg_log_theta)>();
                    if (task < total_q_heads)
                    {
                        const int row = task >> kQShift;
                        const int h = task & kQMask;
                        const int pos = pos_dev ? pos_dev[row] : (first_pos + row);
                        float *q_head = phaseKernargField<Inv, float *, offsetof(Inv, Q_out)>() +
                                        static_cast<std::size_t>(row) * static_cast<std::size_t>(q_stride) +
                                        static_cast<std::size_t>(h) * 256u;
                        qsaNormAndRoPE256Wave64(
                            q_head, phaseKernargField<Inv, const float *, offsetof(Inv, q_norm_gamma)>(),
                            qk_eps, true, pos, rdim, neg_log_theta, false, nullptr, lane);
                    }
                    else
                    {
                        const int kv_task = task - total_q_heads;
                        const int row = kv_task >> kKvShift;
                        const int kh = kv_task & kKvMask;
                        const int pos = pos_dev ? pos_dev[row] : (first_pos + row);
                        const int slot = (ring_head + row) % kv_cap;
                        const std::size_t kv_off =
                            static_cast<std::size_t>(slot) *
                                phaseKernargField<Inv, std::size_t, offsetof(Inv, kv_token_stride_bytes)>() +
                            static_cast<std::size_t>(kh) *
                                phaseKernargField<Inv, std::size_t, offsetof(Inv, kv_head_stride_bytes)>();
                        float *k_head = phaseKernargField<Inv, float *, offsetof(Inv, K_out)>() +
                                        static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_stride) +
                                        static_cast<std::size_t>(kh) * 256u;
                        const bool kv_is_q8_1 = phaseKernargField<Inv, bool, offsetof(Inv, kv_is_q8_1)>();
                        auto *k_dst = static_cast<std::uint8_t *>(
                                          phaseKernargField<Inv, void *, offsetof(Inv, kv_keys_data)>()) +
                                      kv_off;
                        auto *v_dst = static_cast<std::uint8_t *>(
                                          phaseKernargField<Inv, void *, offsetof(Inv, kv_values_data)>()) +
                                      kv_off;
                        qsaNormAndRoPE256Wave64(
                            k_head, phaseKernargField<Inv, const float *, offsetof(Inv, k_norm_gamma)>(),
                            qk_eps, !phaseKernargField<Inv, bool, offsetof(Inv, skip_k_rope)>(),
                            pos, rdim, neg_log_theta, !kv_is_q8_1, k_dst, lane);
                        const float *v_head = phaseKernargField<Inv, float *, offsetof(Inv, V_out)>() +
                                              static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_stride) +
                                              static_cast<std::size_t>(kh) * 256u;
                        if (__builtin_expect(kv_is_q8_1, 0))
                        {
                            __threadfence_block();
                            qsaAppendQ81Head256Wave64(
                                k_head, k_dst,
                                phaseKernargField<Inv, llaminar2::kv_hadamard::KVHadamardBasis, offsetof(Inv, kv_k_hadamard_basis)>(),
                                rdim, lane);
                            qsaAppendQ81Head256Wave64(
                                v_head, v_dst,
                                phaseKernargField<Inv, llaminar2::kv_hadamard::KVHadamardBasis, offsetof(Inv, kv_v_hadamard_basis)>(),
                                0, lane);
                        }
                        else
                        {
                            const float4 vv = *reinterpret_cast<const float4 *>(v_head + lane * 4);
                            auto *dst_v2 = reinterpret_cast<uint2 *>(v_dst) + lane;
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
        if (__builtin_expect(bid == 0 && wave >= 12 && wave < 14, 0))
            qsaEmitStep0Replay1024(live, tid - 12 * 64);
#else
        (void)inv;
        __builtin_trap();
#endif
    }

    /**
     * @brief L1I-compact, 0-spill MI50 canonical TP=4 Scalar-K$ QSA Pre megakernel for `M <= 16` (`f15`/`dyn15`,
     *        `row_capacity == 16`, `H = 2560`, `R = 320`, `wq_n = 3072`, `kv_stride = 512`, `kp = 16`, `BF16` indexer).
     *
     * Architecture (`0-ULP` bit-identical to ShardGen oracle across `live = 0..16`, `0B` extra PMA BOM):
     *   - Phases 1-3: `executeVerifierHCPrefix1024ScalarK<16, false>` (zero-LDS part-aligned Scalar-K$ HC_Down,
     *     transposed `mixed_q8_T`, deferred FP32 injection hidden in Phase 5 idle waves `4..11` -> `0.00 us`!).
     *   - Phase 4 Pass 1: Zero-LDS-Act single-pass `scalarKProj64Exact<QkvCB, 16, 5>` (`48 Q + 8 K + 4 V`).
     *   - Phase 4 Pass 2: Simultaneous 60-CU (`qsaRunWv2Transposed<QkvCB, 16>` on CTAs `0..31` ||
     *     all 128 `BF16 qsa_key` cols with fused `retained_raw_key_out` on CTAs `32..59`).
     *   - Optional `qsa_query`: Balanced 2-wave 60-CTA `floatingProjCols16RowsBF16` (`32 x (5+4) + 28 x (4+4)`).
     *   - Phase 5: 60-CU wave64 Q/K RMSNorm + RoPE + FP16 KV append (`waves 0..2`, `<= 128` heads) ||
     *     deferred `FP32` injection (`waves 4..11`) || deferred Step-0 replay/snapshot (CTA 0 `waves 12..13`).
     */
    template <int HcCB, int QkvCB>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierQSAPreCompact16Kernel(GroupedVerifierQSAPreInvocation inv)
    {
        static_assert(HcCB == 19, "Compact16 QSA Pre requires Q8_0 HC prefix");
        static_assert(QkvCB == 19 || QkvCB == 8, "Compact16 QSA Pre supports Q8_0 (19) and Q6_K (8)");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int R = 320;
        constexpr int kGrid = 56;
        using Inv = GroupedVerifierQSAPreInvocation;
        __shared__ VerifierQSA1024PreShared<QkvCB> shared;

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;

        if (__builtin_expect(live > 0, 1))
        {
            std::size_t tail_off = 0;
            // Scratch is padded to 16 rows in groupedVerifierQSAPreScratchBytes() for ExactRows [9..16].
            const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, 16, H, R, tail_off);
            unsigned barrier_phase = 0u;

            // Phases 1-3: Silicon-tuned P1_Fast + Prod P2 (FP32/Q8 Injection hidden in waves 12..15) +
            //             2-block/wave P3a_Fast + L1D P3b + Transposed Phase-3c mixed_q8_T emitter + s_dcache_inv!
            executeGDNQSAPrefix1024Fast<16, false, 0>(inv.hc, hc_sc, live, shared.prefix, barrier_phase);
            emitMixedQ8TransposedExact<16, false>(inv.hc.mixed_out, hc_sc, live, barrier_phase);

            // Phase 4 Pass 1: Zero-LDS-Act single-pass Scalar-K$ 60 CTAs x 64 lanes = 3,840 cols
            {
                auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
                auto *s_fold = reinterpret_cast<float *>(lds_raw);                    // 61,440 B (1-bar 15-slot Fold16!)
                auto *s_qh_lut = reinterpret_cast<std::uint32_t *>(lds_raw + 61440u); //  1,024 B (ends 62,464 B <= 65,536 B)
                const auto *mixed_sc_T = reinterpret_cast<const float *>(hc_sc.mixed_meta);
                const bool p1_is_q = (bid < 48);
                const int p1_c0 = __builtin_amdgcn_readfirstlane(p1_is_q ? (bid << 6) : ((bid - 48) << 6));
                const std::uint32_t p1_n = p1_is_q ? 3072u : 512u;
                const auto p1_up = fast_cb::hoistUniformPlanes(
                    p1_is_q ? inv.wq.quantised : inv.wk.quantised, p1_n);
                if constexpr (QkvCB == 8)
                {
                    initQ6KHighBitLut256(s_qh_lut, tid);
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
                auto storeP1 = [&](int row, int col, float val) __attribute__((always_inline)) {
                    if (p1_is_q)
                    {
                        const int head = col >> 9;
                        const int local = col & 511;
                        const std::size_t dst_off =
                            static_cast<std::size_t>(row) * 1536u +
                            static_cast<std::size_t>(head) * 256u +
                            static_cast<std::size_t>(local & 255);
                        if (local < 256)
                            inv.Q_out[dst_off] = val;
                        else
                            inv.fa_gate_out[dst_off] = val;
                    }
                    else
                    {
                        inv.K_out[static_cast<std::size_t>(row) * 512u + static_cast<std::size_t>(col)] = val;
                    }
                };
                scalarKProj64Exact<QkvCB, 16, 5>(
                    p1_up, p1_n, p1_c0, 64, live,
                    hc_sc.mixed_q8, mixed_sc_T, nullptr, s_qh_lut, s_fold, storeP1);
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                // Phase 4 Pass 2: Simultaneous 56-CU (32-CTA Per-Wave LDS `Wv[0..511]` (2x256) || 24-CTA `qsa_key`)
                float *ret_out = phaseKernargField<Inv, bool, offsetof(Inv, has_retain_candidates)>()
                    ? phaseKernargField<Inv, float *, offsetof(Inv, retained_raw_key_out)>()
                    : nullptr;
                if (bid < 32)
                {
                    tailLDS32ProjExact<QkvCB, 16, 512>(
                        inv.wv.quantised, 0, bid, live,
                        hc_sc.mixed_q8, mixed_sc_T, s_qh_lut, lds_raw, inv.V_out, [](int) {});
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    tailLDS32ProjExact<QkvCB, 16, 512>(
                        inv.wv.quantised, 256, bid, live,
                        hc_sc.mixed_q8, mixed_sc_T, s_qh_lut, lds_raw, inv.V_out, [](int) {});
                }
                else
                {
                    const int kb_id = bid - 32; // 0..23 -> 24 x 4 = 96 cols, plus kb_id < 8 -> 8 x 4 = 32 cols = 128 exact!
                    floatingProjCols16RowsBF16<false>(
                        inv.qsa_key.floating_weights, 128, kb_id * 4, live,
                        inv.hc.mixed_out, inv.raw_key_out, shared.prefix, ret_out, 4);
                    if (kb_id < 8)
                    {
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        floatingProjCols16RowsBF16<false>(
                            inv.qsa_key.floating_weights, 128, (24 + kb_id) * 4, live,
                            inv.hc.mixed_out, inv.raw_key_out, shared.prefix, ret_out, 4);
                    }
                }

                const bool run_query =
                    inv.has_query_proj &&
                    (!inv.query_ranking_only_guard ||
                     (__builtin_amdgcn_readfirstlane(*inv.d_cached_tokens) + live >
                      qwen4exp::QwenSparseFirstRankingLogicalRow));
                if (__builtin_expect(run_query, 0))
                {
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const int qc0 = __builtin_amdgcn_readfirstlane((bid * 512) / kGrid);
                    const int qc1 = __builtin_amdgcn_readfirstlane(((bid + 1) * 512) / kGrid);
                    const int qn = qc1 - qc0;
                    const int qn0 = (qn + 1) >> 1;
                    const int qn1 = qn - qn0;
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
                    if (qn1 == 5)
                    {
                        floatingProjCols16RowsBF16<true>(
                            inv.qsa_query.floating_weights, 512, qc0 + qn0, live,
                            inv.hc.mixed_out, inv.query_out, shared.prefix, nullptr, 5);
                    }
                    else
                    {
                        floatingProjCols16RowsBF16<false>(
                            inv.qsa_query.floating_weights, 512, qc0 + qn0, live,
                            inv.hc.mixed_out, inv.query_out, shared.prefix, nullptr, 4);
                    }
                }
            }

            gridBarrier1024<false>(hc_sc.bar, kGrid, barrier_phase, true);

            // Phase 5 (100% disjoint waves; HC injection already ran for free in P2 idle waves 12..15!):
            //   waves  0..2:  Q/K RMSNorm + RoPE + FP16 KV append (`<= 16 * 8 = 128 < 180` heads, zero LDS!)
            //   waves 12..13: Deferred Step-0 Replay + SnapshotPrior (CTA 0, zero LDS!)
            if (wave < 3)
            {
                const int total_q_heads = live * 6;
                const int total_heads = live * 8;
                const int task = wave * kGrid + bid;
                const int ring_head = __builtin_amdgcn_readfirstlane(
                    *phaseKernargField<Inv, const std::int32_t *, offsetof(Inv, d_ring_head)>());
                const int kv_cap = __builtin_amdgcn_readfirstlane(
                    phaseKernargField<Inv, int, offsetof(Inv, kv_token_capacity)>());
                if (ring_head < 0 || ring_head >= kv_cap)
                    __builtin_trap();
                if (task < total_heads)
                {
                    const auto *pos_dev = phaseKernargField<Inv, const std::int32_t *, offsetof(Inv, position_ids_device)>();
                    const int first_pos = phaseKernargField<Inv, int, offsetof(Inv, first_position)>();
                    const float qk_eps = phaseKernargField<Inv, float, offsetof(Inv, qk_norm_eps)>();
                    const int rdim = phaseKernargField<Inv, int, offsetof(Inv, rotary_dim)>();
                    const float neg_log_theta = phaseKernargField<Inv, float, offsetof(Inv, rope_neg_log_theta)>();
                    if (task < total_q_heads)
                    {
                        const int row = task / 6;
                        const int h = task - row * 6;
                        const int pos = pos_dev ? pos_dev[row] : (first_pos + row);
                        float *q_head = phaseKernargField<Inv, float *, offsetof(Inv, Q_out)>() +
                                        static_cast<std::size_t>(row) * 1536u +
                                        static_cast<std::size_t>(h) * 256u;
                        qsaNormAndRoPE256Wave64(
                            q_head, phaseKernargField<Inv, const float *, offsetof(Inv, q_norm_gamma)>(),
                            qk_eps, true, pos, rdim, neg_log_theta, false, nullptr, lane);
                    }
                    else
                    {
                        const int kv_task = task - total_q_heads;
                        const int row = kv_task >> 1;
                        const int kh = kv_task & 1;
                        const int pos = pos_dev ? pos_dev[row] : (first_pos + row);
                        const int slot = (ring_head + row) % kv_cap;
                        const std::size_t kv_off =
                            static_cast<std::size_t>(slot) *
                                phaseKernargField<Inv, std::size_t, offsetof(Inv, kv_token_stride_bytes)>() +
                            static_cast<std::size_t>(kh) *
                                phaseKernargField<Inv, std::size_t, offsetof(Inv, kv_head_stride_bytes)>();
                        float *k_head = phaseKernargField<Inv, float *, offsetof(Inv, K_out)>() +
                                        static_cast<std::size_t>(row) * 512u +
                                        static_cast<std::size_t>(kh) * 256u;
                        const bool kv_is_q8_1 = phaseKernargField<Inv, bool, offsetof(Inv, kv_is_q8_1)>();
                        auto *k_dst = static_cast<std::uint8_t *>(
                                          phaseKernargField<Inv, void *, offsetof(Inv, kv_keys_data)>()) +
                                      kv_off;
                        auto *v_dst = static_cast<std::uint8_t *>(
                                          phaseKernargField<Inv, void *, offsetof(Inv, kv_values_data)>()) +
                                      kv_off;
                        qsaNormAndRoPE256Wave64(
                            k_head, phaseKernargField<Inv, const float *, offsetof(Inv, k_norm_gamma)>(),
                            qk_eps, !phaseKernargField<Inv, bool, offsetof(Inv, skip_k_rope)>(),
                            pos, rdim, neg_log_theta, !kv_is_q8_1, k_dst, lane);
                        const float *v_head = phaseKernargField<Inv, float *, offsetof(Inv, V_out)>() +
                                              static_cast<std::size_t>(row) * 512u +
                                              static_cast<std::size_t>(kh) * 256u;
                        if (__builtin_expect(kv_is_q8_1, 0))
                        {
                            __threadfence_block();
                            qsaAppendQ81Head256Wave64(
                                k_head, k_dst,
                                phaseKernargField<Inv, llaminar2::kv_hadamard::KVHadamardBasis, offsetof(Inv, kv_k_hadamard_basis)>(),
                                rdim, lane);
                            qsaAppendQ81Head256Wave64(
                                v_head, v_dst,
                                phaseKernargField<Inv, llaminar2::kv_hadamard::KVHadamardBasis, offsetof(Inv, kv_v_hadamard_basis)>(),
                                0, lane);
                        }
                        else
                        {
                            const float4 vv = *reinterpret_cast<const float4 *>(v_head + lane * 4);
                            auto *dst_v2 = reinterpret_cast<uint2 *>(v_dst) + lane;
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
        constexpr int kGrid = 56;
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
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int F = __builtin_amdgcn_readfirstlane(inv.feature_dim);
        unsigned barrier_phase = 0u;

        if constexpr (WoCB == 19 || WoCB == 8)
        {
            if (__builtin_expect(
                    inv.row_capacity >= 2 && inv.row_capacity <= 8 && F == 1536 && inv.wo.k_partitions == 16, 1))
            {
                // Phase 1: Vectorized 8-lane DPP sigmoid(fa_gate) * attn + transposed SingleQ8 (`live = 1..8`)
                // Scratch is padded to 8 rows in groupedVerifierQSAPostScratchBytes() for ExactRows [2..8].
                auto *attn_sc_T = reinterpret_cast<float *>(
                    raw + align64(kBarrierBytes) + align64(8u * 1536u * sizeof(std::int8_t)));
                const int total_blocks = live * 48;
                const int b0 = __builtin_amdgcn_readfirstlane((bid * total_blocks) / kGrid);
                const int b1 = __builtin_amdgcn_readfirstlane(((bid + 1) * total_blocks) / kGrid);
                const int b = b0 + (tid >> 3);
                const int q = tid & 7;
                auto *s_fold = reinterpret_cast<float *>(lds_raw);                    // 32,768 B
                auto *s_qh_lut = reinterpret_cast<std::uint32_t *>(lds_raw + 32768u); //  1,024 B
                if (b < b1)
                {
                    const int row = b / 48;
                    const int bk = b - row * 48;
                    const std::size_t el = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(q << 2);
                    const uint4 fgu = fast_cb::loadG4<false>(fast_cb::uniformPtr(inv.fa_gate) + el);
                    const uint4 atu = fast_cb::loadG4<false>(fast_cb::uniformPtr(inv.attn_in_out) + el);
                    const float4 gated = make_float4(
                        (1.0f / (1.0f + expf(-__uint_as_float(fgu.x)))) * __uint_as_float(atu.x),
                        (1.0f / (1.0f + expf(-__uint_as_float(fgu.y)))) * __uint_as_float(atu.y),
                        (1.0f / (1.0f + expf(-__uint_as_float(fgu.z)))) * __uint_as_float(atu.z),
                        (1.0f / (1.0f + expf(-__uint_as_float(fgu.w)))) * __uint_as_float(atu.w));
                    *reinterpret_cast<float4 *>(inv.attn_in_out + el) = gated;
                    quantizeQuad8LaneTransposedExact<8, false>(gated, attn_q8, attn_sc_T, nullptr, bk, row, q);
                }
                else if constexpr (WoCB == 8)
                {
                    if (wave >= 4 && wave < 8)
                        initQ6KHighBitLut256(s_qh_lut, tid - 256);
                }
                const int active_waves = __builtin_amdgcn_readfirstlane((b1 - b0 + 7) >> 3);
                gridBarrier1024<true, true>(bar, kGrid, barrier_phase, wave < active_waves);

                // Phase 2: Zero-LDS-Act Scalar-K$ Wo [2560, 1536] (`42..43` cols/CTA, `0` spills!)
                const int c0 = __builtin_amdgcn_readfirstlane((bid * H) / kGrid);
                const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / kGrid);
                const auto up_wo = fast_cb::hoistUniformPlanes(inv.wo.quantised, static_cast<std::uint32_t>(H));
                scalarKProj64Exact<WoCB, 8, 3>(
                    up_wo, static_cast<std::uint32_t>(H), c0, c1 - c0, live,
                    attn_q8, attn_sc_T, nullptr, s_qh_lut, s_fold,
                    [&](int row, int col, float val) __attribute__((always_inline)) {
                        inv.attn_proj_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(H) +
                                          static_cast<std::size_t>(col)] = val;
                    });
                return;
            }
        }

        // General Compact8 QSA Post path (cap < 8, non-1536 F, or Q5_K/Q4_K)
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

        {
            const int c0 = __builtin_amdgcn_readfirstlane((bid * H) / kGrid);
            const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / kGrid);
            const int cn = c1 - c0;
            const auto up_wo = fast_cb::hoistUniformPlanes(inv.wo.quantised, static_cast<std::uint32_t>(H));
            auto *lds_fold = reinterpret_cast<float *>(lds_raw + kDense1024FoldOffBytes);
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

    /**
     * @brief L1I-compact, 0-spill MI50 canonical TP=4 Scalar-K$ QSA Post megakernel for Qwen4-35B-A3B
     *        (`row_capacity in [2..8]`, `H = 2048`, `F = 1024`, `kp = 16`, `Q8_0`/`Q6_K`, `0B` extra PMA BOM).
     */
    template <int WoCB, int F = 1024>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierQSAPostCompact8_2048Kernel(GroupedVerifierQSAPostInvocation inv)
    {
        static_assert(WoCB == 19 || WoCB == 8, "Compact8_2048 QSA Post supports Q8_0 (19) and Q6_K (8)");
        static_assert(F == 1024 || F == 4096, "Compact8_2048 QSA Post supports F=1024 (TP=4) and F=4096 (1xMI50)");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2048;
        constexpr int kFBlks = F >> 5;       // 32 or 128
        constexpr int kFShift = (F == 1024) ? 5 : 7;
        constexpr int kFMask = kFBlks - 1;
        constexpr int kOutBpw = kFBlks >> 4; // 2 or 8
        constexpr int kGrid = 56;
        __shared__ alignas(64) std::uint8_t lds_raw[33792u]; // 32,768 B s_fold + 1,024 B s_qh_lut

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live == 0)
            return;

        auto *raw = static_cast<std::uint8_t *>(inv.scratch);
        auto *bar = reinterpret_cast<std::uint32_t *>(raw);
        auto *attn_q8 = reinterpret_cast<std::int8_t *>(raw + align64(kBarrierBytes));
        auto *attn_sc_T = reinterpret_cast<float *>(
            raw + align64(kBarrierBytes) + align64(8u * static_cast<std::size_t>(F) * sizeof(std::int8_t)));

        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        unsigned barrier_phase = 0u;

        // Phase 1: Vectorized 8-lane DPP sigmoid(fa_gate) * attn + transposed SingleQ8 (`live = 1..8`)
        const int total_blocks = live * kFBlks;
        const int b0 = __builtin_amdgcn_readfirstlane((bid * total_blocks) / kGrid);
        const int b1 = __builtin_amdgcn_readfirstlane(((bid + 1) * total_blocks) / kGrid);
        const int b = b0 + (tid >> 3);
        const int q = tid & 7;
        auto *s_fold = reinterpret_cast<float *>(lds_raw);
        auto *s_qh_lut = reinterpret_cast<std::uint32_t *>(lds_raw + 32768u);
        if (b < b1)
        {
            const int row = b >> kFShift;
            const int bk = b & kFMask;
            const std::size_t el = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(q << 2);
            const uint4 fgu = fast_cb::loadG4<false>(fast_cb::uniformPtr(inv.fa_gate) + el);
            const uint4 atu = fast_cb::loadG4<false>(fast_cb::uniformPtr(inv.attn_in_out) + el);
            const float4 gated = make_float4(
                (1.0f / (1.0f + expf(-__uint_as_float(fgu.x)))) * __uint_as_float(atu.x),
                (1.0f / (1.0f + expf(-__uint_as_float(fgu.y)))) * __uint_as_float(atu.y),
                (1.0f / (1.0f + expf(-__uint_as_float(fgu.z)))) * __uint_as_float(atu.z),
                (1.0f / (1.0f + expf(-__uint_as_float(fgu.w)))) * __uint_as_float(atu.w));
            *reinterpret_cast<float4 *>(inv.attn_in_out + el) = gated;
            quantizeQuad8LaneTransposedExact<8, false>(gated, attn_q8, attn_sc_T, nullptr, bk, row, q);
        }
        else if constexpr (WoCB == 8)
        {
            if (wave >= 4 && wave < 8)
                initQ6KHighBitLut256(s_qh_lut, tid - 256);
        }
        const int active_waves = __builtin_amdgcn_readfirstlane((b1 - b0 + 7) >> 3);
        gridBarrier1024<true, true>(bar, kGrid, barrier_phase, wave < active_waves);

        // Phase 2: Zero-LDS-Act Scalar-K$ Wo [2048, F] (`36..37` cols/CTA, `0` spills!)
        const int c0 = __builtin_amdgcn_readfirstlane((bid * H) / kGrid);
        const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / kGrid);
        const auto up_wo = fast_cb::hoistUniformPlanes(inv.wo.quantised, static_cast<std::uint32_t>(H));
        scalarKProj64Exact<WoCB, 8, kOutBpw>(
            up_wo, static_cast<std::uint32_t>(H), c0, c1 - c0, live,
            attn_q8, attn_sc_T, nullptr, s_qh_lut, s_fold,
            [&](int row, int col, float val) __attribute__((always_inline)) {
                inv.attn_proj_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(H) +
                                  static_cast<std::size_t>(col)] = val;
            });
#else
        (void)inv;
        __builtin_trap();
#endif
    }

    /**
     * @brief L1I-compact, 0-spill MI50 canonical TP=4 Scalar-K$ QSA Post megakernel for `M <= 16` (`f15`/`dyn15`,
     *        `row_capacity == 16`, `H = 2560`, `F = 1536`, `kp = 16`, `Q8_0`/`Q6_K`, `0B` extra PMA BOM).
     */
    template <int WoCB>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierQSAPostCompact16Kernel(GroupedVerifierQSAPostInvocation inv)
    {
        static_assert(WoCB == 19 || WoCB == 8, "Compact16 QSA Post supports Q8_0 (19) and Q6_K (8)");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int F = 1536;
        constexpr int kGrid = 56;
        __shared__ alignas(64) std::uint8_t lds_raw[47104u]; // 46,080 B 15-slot Fold16 (kStride=48) + 1,024 B s_qh_lut

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live == 0)
            return;

        auto *raw = static_cast<std::uint8_t *>(inv.scratch);
        auto *bar = reinterpret_cast<std::uint32_t *>(raw);
        std::size_t off = align64(kBarrierBytes);
        auto *attn_q8 = reinterpret_cast<std::int8_t *>(raw + off);
        off += align64(16u * static_cast<std::size_t>(F) * sizeof(std::int8_t));
        auto *attn_sc_T = reinterpret_cast<float *>(raw + off);

        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        unsigned barrier_phase = 0u;

        auto *s_fold = reinterpret_cast<float *>(lds_raw);
        auto *s_qh_lut = reinterpret_cast<std::uint32_t *>(lds_raw + 46080u);

        // Phase 1: Vectorized 8-lane DPP sigmoid(fa_gate) * attn + transposed SingleQ8 (`live = 1..16`)
        //          || parallel WoCB == 8 Q6_K LUT init on idle waves 4..7 (eliminates Phase 2 CTA barrier!)
        {
            const int total_blocks = live * 48; // <= 768 (<= 13 blocks/CTA -> <= 2 waves/CTA)
            const int b0 = __builtin_amdgcn_readfirstlane((bid * total_blocks) / kGrid);
            const int b1 = __builtin_amdgcn_readfirstlane(((bid + 1) * total_blocks) / kGrid);
            const int b = b0 + (tid >> 3);
            const int q = tid & 7;
            if (b < b1)
            {
                const int row = b / 48;
                const int bk = b - row * 48;
                const std::size_t el = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(q << 2);
                const uint4 fgu = fast_cb::loadG4<false>(fast_cb::uniformPtr(inv.fa_gate) + el);
                const uint4 atu = fast_cb::loadG4<false>(fast_cb::uniformPtr(inv.attn_in_out) + el);
                const float4 gated = make_float4(
                    (1.0f / (1.0f + expf(-__uint_as_float(fgu.x)))) * __uint_as_float(atu.x),
                    (1.0f / (1.0f + expf(-__uint_as_float(fgu.y)))) * __uint_as_float(atu.y),
                    (1.0f / (1.0f + expf(-__uint_as_float(fgu.z)))) * __uint_as_float(atu.z),
                    (1.0f / (1.0f + expf(-__uint_as_float(fgu.w)))) * __uint_as_float(atu.w));
                *reinterpret_cast<float4 *>(inv.attn_in_out + el) = gated;
                quantizeQuad8LaneTransposedExact<16, false>(gated, attn_q8, attn_sc_T, nullptr, bk, row, q);
            }
            else if constexpr (WoCB == 8)
            {
                if (wave >= 4 && wave < 8)
                    initQ6KHighBitLut256(s_qh_lut, tid - 256);
            }
            const int active_waves = __builtin_amdgcn_readfirstlane((b1 - b0 + 7) >> 3);
            gridBarrier1024<true, true>(bar, kGrid, barrier_phase, wave < active_waves);
        }

        // Phase 2: Zero-LDS-Act Scalar-K$ Wo [2560, 1536] (`42..43` cols/CTA, `0` spills!)
        {
            const int c0 = __builtin_amdgcn_readfirstlane((bid * H) / kGrid);
            const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / kGrid);
            const auto up_wo = fast_cb::hoistUniformPlanes(inv.wo.quantised, static_cast<std::uint32_t>(H));
            scalarKProj64Exact<WoCB, 16, 3>(
                up_wo, static_cast<std::uint32_t>(H), c0, c1 - c0, live,
                attn_q8, attn_sc_T, nullptr, s_qh_lut, s_fold,
                [&](int row, int col, float val) __attribute__((always_inline)) {
                    inv.attn_proj_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(H) +
                                      static_cast<std::size_t>(col)] = val;
                });
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }

    /**
     * @brief L1I-compact (< 32 KB), 0-spill (`VS=0, SS=0, PRIV=0`) MI50 canonical TP=4 M=1 (`off` mode)
     *        QSA Pre megakernel (`row_capacity == 1`, `has_qsa_indexer == true`, `H = 2560`, `R = 320`,
     *        `wq_n = 3072`, `kv_stride = 512`, `kp = 16`, `Q8_0`/`Q6_K`, `BF16` indexer).
     *
     * Architecture (`0-ULP` bit-identical to ShardGen oracle across `live in {0, 1}`, `0B` extra PMA BOM):
     *   - Phases 1-3: 3-barrier `executeM1HCPrefix1024` (zero Bar 3a, zero `s_dcache_inv`).
     *   - Phase 4 Pass 1: In-CTA `0.3 us` `mixed_out -> lds_q8` + `Pipe=3` LDS-broadcast `Q/K/V1` (`48+8+4` CTAs).
     *   - Phase 4 Pass 2: 32-CTA 40-lane 1-shot `Wv2` || 24-CTA `BF16 qsa_key` (+ fused retain) ||
     *     4-CTA deferred `FP32` HC injection (`0.00 us`!).
     *   - Optional `qsa_query`: 60-CTA `floatingProjColsM1BF16` (`8..9` cols/CTA, 1 `workgroupJoin`!).
     *   - Phase 5: 8-CTA `wave 0` Q/K RMSNorm + RoPE + FP16 KV append || CTA 0 Step-0 replay/snapshot.
     */
    template <int HcCB, int QkvCB, int H = 2560, int R = 320, int LocalQ = 6, int LocalKV = 2>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierQSAPreCompact1Kernel(GroupedVerifierQSAPreInvocation inv)
    {
        static_assert(HcCB == 19, "Compact1 QSA Pre requires Q8_0 HC prefix");
        static_assert(QkvCB == 19 || QkvCB == 8, "Compact1 QSA Pre supports Q8_0 (19) and Q6_K (8)");
        static_assert((H == 2560 && R == 320 && LocalQ == 6 && LocalKV == 2) ||
                      (H == 2048 && R == 256 && LocalQ == 4 && LocalKV == 1) ||
                      (H == 2048 && R == 256 && LocalQ == 16 && LocalKV == 2),
                      "Compact1 QSA Pre supports (2560,320,6,2), (2048,256,4,1), and (2048,256,16,2)");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int kGrid = 56;
        constexpr int kQkvBpw = H >> 9;
        constexpr int kWqN = LocalQ * 512;
        constexpr int kKvN = LocalKV * 256;
        constexpr int kQCtas = kWqN >> 6;  // 48 for 2560, 32 for 2048
        constexpr int kKvCtas = kKvN >> 6; // 8 for LocalKV=2, 4 for LocalKV=1
        using Inv = GroupedVerifierQSAPreInvocation;
        union alignas(16) SharedM1Qsa
        {
            float prefix[3200]; // 12,800 B (disjoint non-aliasing H=2048 M1 HC prefix LDS)
            struct
            {
                alignas(16) std::uint8_t lds_q8[2560]; //    0..2559
                alignas(16) float lds_sc[80];          // 2560..2879
                alignas(16) float lds_sm[80];          // 2880..3199
                alignas(16) std::uint32_t qh_lut[256]; // 3200..4223
                alignas(16) float fold[10 * 256];      // 4224..14463 (10,240 B: Pass 1 4KB fold, Pass 2 3KB Wv / key, Query 10KB!)
            } p4;
        };
        static_assert(sizeof(SharedM1Qsa) <= 16384u, "SharedM1Qsa exceeds 16 KB LDS");
        __shared__ SharedM1Qsa shared;

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;

        if (__builtin_expect(live > 0, 1))
        {
            std::size_t tail_off = 0;
            const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, 1, H, R, tail_off);
            unsigned barrier_phase = 0u;

            // Phases 1-3: 3-barrier M=1 HC Prefix
            executeM1HCPrefix1024<H, R>(inv.hc, hc_sc, shared.prefix, barrier_phase);

            // Phase 4: In-CTA MixedQ8 -> Q/K/V + FP32 Inj + BF16 qsa_key (+ optional qsa_query)
            {
                stageMixedQ8M1ToLds<false, H>(inv.hc.mixed_out, shared.p4.lds_q8, shared.p4.lds_sc, shared.p4.lds_sm, tid);
                if constexpr (QkvCB == 8)
                {
                    if (tid >= 640 && tid < 896)
                        initQ6KHighBitLut256(shared.p4.qh_lut, tid - 640);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(shared.p4.lds_q8);
                if constexpr (H == 2560)
                {
                    const bool p1_is_q = (bid < 48);
                    const int p1_c0 = __builtin_amdgcn_readfirstlane(p1_is_q ? (bid << 6) : ((bid - 48) << 6));
                    const std::uint32_t p1_n = p1_is_q ? 3072u : 512u;
                    const auto p1_up = fast_cb::hoistUniformPlanes(
                        p1_is_q ? inv.wq.quantised : inv.wk.quantised, p1_n);

                    auto storeP1 = [&](int col, float val) __attribute__((always_inline)) {
                        if (p1_is_q)
                        {
                            const int head = col >> 9;
                            const int local = col & 511;
                            const std::size_t dst_off =
                                static_cast<std::size_t>(head) * 256u + static_cast<std::size_t>(local & 255);
                            if (local < 256)
                                inv.Q_out[dst_off] = val;
                            else
                                inv.fa_gate_out[dst_off] = val;
                        }
                        else
                        {
                            inv.K_out[col] = val;
                        }
                    };
                    ldsBroadcastProj64M1Exact<QkvCB, 5>(
                        p1_up, p1_n, p1_c0, 64, lds_q8_i4, shared.p4.lds_sc, nullptr,
                        shared.p4.qh_lut, shared.p4.fold, storeP1);
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    // Pass 2: 32-CTA 40-lane Wv[0..511] (2x256) || 20-CTA BF16 qsa_key (+ fused retain) || 4-CTA FP32 Inj
                    float *ret_out = phaseKernargField<Inv, bool, offsetof(Inv, has_retain_candidates)>()
                        ? phaseKernargField<Inv, float *, offsetof(Inv, retained_raw_key_out)>()
                        : nullptr;
                    if (bid < 32)
                    {
                        tailLDS32ProjM1Exact<QkvCB, 512>(
                            inv.wv.quantised, 0, bid, lds_q8_i4, shared.p4.lds_sc,
                            shared.p4.qh_lut, shared.p4.fold, inv.V_out);
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        tailLDS32ProjM1Exact<QkvCB, 512>(
                            inv.wv.quantised, 256, bid, lds_q8_i4, shared.p4.lds_sc,
                            shared.p4.qh_lut, shared.p4.fold, inv.V_out);
                    }
                    else if (bid < 52)
                    {
                        const int kb_id = bid - 32;
                        const int kc0 = __builtin_amdgcn_readfirstlane((kb_id * 128) / 20);
                        const int kc1 = __builtin_amdgcn_readfirstlane(((kb_id + 1) * 128) / 20);
                        floatingProjColsM1BF16<2560>(
                            inv.qsa_key.floating_weights, kc0, kc1 - kc0,
                            inv.hc.mixed_out, inv.raw_key_out, shared.p4.fold, ret_out);
                    }
                    else
                    {
                        runDeferredFP32InjectionM1Cta<2560>(inv.hc, bid - 52, shared.p4.fold);
                    }
                }
                else if constexpr (LocalQ == 4)
                {
                    // H == 2048, LocalQ == 4, LocalKV == 1:
                    // Q (32 CTAs: 0..31) + K (4 CTAs: 32..35) + V (4 CTAs: 36..39) +
                    // FP32 Inj (4 CTAs: 40..43) + BF16 qsa_key (12 CTAs: 44..55) ALL in ONE pass!
                    constexpr int kQEnd = kQCtas;                   // 32
                    constexpr int kKEnd = kQEnd + kKvCtas;          // 36
                    constexpr int kVEnd = kKEnd + kKvCtas;          // 40
                    constexpr int kInjEnd = kVEnd + 4;              // 44
                    if (bid < kVEnd)
                    {
                        const int kind = (bid < kQEnd) ? 0 : ((bid < kKEnd) ? 1 : 2);
                        const int p1_c0 = __builtin_amdgcn_readfirstlane(
                            (kind == 0) ? (bid << 6) : ((kind == 1) ? ((bid - kQEnd) << 6) : ((bid - kKEnd) << 6)));
                        const std::uint32_t p1_n = (kind == 0) ? static_cast<std::uint32_t>(kWqN) : static_cast<std::uint32_t>(kKvN);
                        const auto p1_up = fast_cb::hoistUniformPlanes(
                            (kind == 0) ? inv.wq.quantised : ((kind == 1) ? inv.wk.quantised : inv.wv.quantised), p1_n);
                        auto storeP1 = [&](int col, float val) __attribute__((always_inline)) {
                            if (kind == 0)
                            {
                                const int head = col >> 9;
                                const int local = col & 511;
                                const std::size_t dst_off =
                                    static_cast<std::size_t>(head) * 256u + static_cast<std::size_t>(local & 255);
                                if (local < 256)
                                    inv.Q_out[dst_off] = val;
                                else
                                    inv.fa_gate_out[dst_off] = val;
                            }
                            else if (kind == 1)
                            {
                                inv.K_out[col] = val;
                            }
                            else
                            {
                                inv.V_out[col] = val;
                            }
                        };
                        ldsBroadcastProj64M1Exact<QkvCB, kQkvBpw, 2>(
                            p1_up, p1_n, p1_c0, 64, lds_q8_i4, shared.p4.lds_sc, nullptr,
                            shared.p4.qh_lut, shared.p4.fold, storeP1);
                    }
                    else if (bid < kInjEnd)
                    {
                        runDeferredFP32InjectionM1Cta<2048>(inv.hc, bid - kVEnd, shared.p4.fold);
                    }
                    else
                    {
                        constexpr int kKeyCtas = kGrid - kInjEnd; // 12 CTAs
                        float *ret_out = phaseKernargField<Inv, bool, offsetof(Inv, has_retain_candidates)>()
                            ? phaseKernargField<Inv, float *, offsetof(Inv, retained_raw_key_out)>()
                            : nullptr;
                        const int kb_id = bid - kInjEnd;
                        const int kc0 = __builtin_amdgcn_readfirstlane((kb_id * 128) / kKeyCtas);
                        const int kc1 = __builtin_amdgcn_readfirstlane(((kb_id + 1) * 128) / kKeyCtas);
                        floatingProjColsM1BF16<2048>(
                            inv.qsa_key.floating_weights, kc0, kc1 - kc0,
                            inv.hc.mixed_out, inv.raw_key_out, shared.p4.fold, ret_out);
                    }
                }
                else
                {
                    // H == 2048, LocalQ == 16, LocalKV == 2 (1xMI50):
                    // Q (128) + K (8) + V (8) = 144 tiles: Pass 0 (0..55), Pass 1 (56..111),
                    // Pass 2: bid 0..31 finish tiles 112..143 CONCURRENTLY with bid 32..35 FP32 Inj || bid 36..55 BF16 qsa_key!
                    constexpr int kQEnd = kQCtas;          // 128
                    constexpr int kKEnd = kQEnd + kKvCtas; // 136
                    constexpr int kVEnd = kKEnd + kKvCtas; // 144
#pragma unroll 1
                    for (int tile = bid; tile < kVEnd; tile += kGrid)
                    {
                        const int kind = (tile < kQEnd) ? 0 : ((tile < kKEnd) ? 1 : 2);
                        const int p1_c0 = __builtin_amdgcn_readfirstlane(
                            (kind == 0) ? (tile << 6) : ((kind == 1) ? ((tile - kQEnd) << 6) : ((tile - kKEnd) << 6)));
                        const std::uint32_t p1_n = (kind == 0) ? static_cast<std::uint32_t>(kWqN) : static_cast<std::uint32_t>(kKvN);
                        const auto p1_up = fast_cb::hoistUniformPlanes(
                            (kind == 0) ? inv.wq.quantised : ((kind == 1) ? inv.wk.quantised : inv.wv.quantised), p1_n);
                        auto storeP1 = [&](int col, float val) __attribute__((always_inline)) {
                            if (kind == 0)
                            {
                                const int head = col >> 9;
                                const int local = col & 511;
                                const std::size_t dst_off =
                                    static_cast<std::size_t>(head) * 256u + static_cast<std::size_t>(local & 255);
                                if (local < 256)
                                    inv.Q_out[dst_off] = val;
                                else
                                    inv.fa_gate_out[dst_off] = val;
                            }
                            else if (kind == 1)
                            {
                                inv.K_out[col] = val;
                            }
                            else
                            {
                                inv.V_out[col] = val;
                            }
                        };
                        ldsBroadcastProj64M1Exact<QkvCB, kQkvBpw>(
                            p1_up, p1_n, p1_c0, 64, lds_q8_i4, shared.p4.lds_sc, nullptr,
                            shared.p4.qh_lut, shared.p4.fold, storeP1);
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                    if (bid >= 32 && bid < 36)
                    {
                        runDeferredFP32InjectionM1Cta<2048>(inv.hc, bid - 32, shared.p4.fold);
                    }
                    else if (bid >= 36)
                    {
                        constexpr int kKeyCtas = kGrid - 36; // 20 CTAs
                        float *ret_out = phaseKernargField<Inv, bool, offsetof(Inv, has_retain_candidates)>()
                            ? phaseKernargField<Inv, float *, offsetof(Inv, retained_raw_key_out)>()
                            : nullptr;
                        const int kb_id = bid - 36;
                        const int kc0 = __builtin_amdgcn_readfirstlane((kb_id * 128) / kKeyCtas);
                        const int kc1 = __builtin_amdgcn_readfirstlane(((kb_id + 1) * 128) / kKeyCtas);
                        if (kc1 > kc0)
                        {
                            floatingProjColsM1BF16<2048>(
                                inv.qsa_key.floating_weights, kc0, kc1 - kc0,
                                inv.hc.mixed_out, inv.raw_key_out, shared.p4.fold, ret_out);
                        }
                    }
                }

                const bool run_query =
                    inv.has_query_proj &&
                    (!inv.query_ranking_only_guard ||
                     (__builtin_amdgcn_readfirstlane(*inv.d_cached_tokens) + 1 >
                      qwen4exp::QwenSparseFirstRankingLogicalRow));
                if (__builtin_expect(run_query, 0))
                {
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const int qc0 = __builtin_amdgcn_readfirstlane((bid * 512) / kGrid);
                    const int qc1 = __builtin_amdgcn_readfirstlane(((bid + 1) * 512) / kGrid);
                    floatingProjColsM1BF16<H>(
                        inv.qsa_query.floating_weights, qc0, qc1 - qc0,
                        inv.hc.mixed_out, inv.query_out, shared.p4.fold, nullptr);
                }
            }

            const int orig_ring_head = __builtin_amdgcn_readfirstlane(
                *phaseKernargField<Inv, const std::int32_t *, offsetof(Inv, d_ring_head)>());
            const int orig_cached_tokens = __builtin_amdgcn_readfirstlane(
                *phaseKernargField<Inv, const std::int32_t *, offsetof(Inv, d_cached_tokens)>());
            gridBarrier1024<false>(hc_sc.bar, kGrid, barrier_phase, true);

            // Phase 5: (LocalQ+LocalKV)-CTA wave 0 Q/K RMSNorm + RoPE + FP16 KV append || CTA 0 Step-0 replay/snapshot
            if (wave == 0 && bid < (LocalQ + LocalKV))
            {
                const int ring_head = orig_ring_head;
                const int kv_cap = __builtin_amdgcn_readfirstlane(
                    phaseKernargField<Inv, int, offsetof(Inv, kv_token_capacity)>());
                if (ring_head < 0 || ring_head >= kv_cap)
                    __builtin_trap();
                const auto *pos_dev = phaseKernargField<Inv, const std::int32_t *, offsetof(Inv, position_ids_device)>();
                const int pos = pos_dev ? pos_dev[0] : phaseKernargField<Inv, int, offsetof(Inv, first_position)>();
                const float qk_eps = phaseKernargField<Inv, float, offsetof(Inv, qk_norm_eps)>();
                const int rdim = phaseKernargField<Inv, int, offsetof(Inv, rotary_dim)>();
                const float neg_log_theta = phaseKernargField<Inv, float, offsetof(Inv, rope_neg_log_theta)>();
                if (bid < LocalQ)
                {
                    float *q_head = phaseKernargField<Inv, float *, offsetof(Inv, Q_out)>() +
                                    static_cast<std::size_t>(bid) * 256u;
                    qsaNormAndRoPE256Wave64(
                        q_head, phaseKernargField<Inv, const float *, offsetof(Inv, q_norm_gamma)>(),
                        qk_eps, true, pos, rdim, neg_log_theta, false, nullptr, lane);
                }
                else
                {
                    const int kh = bid - LocalQ;
                    const std::size_t kv_off =
                        static_cast<std::size_t>(ring_head) *
                            phaseKernargField<Inv, std::size_t, offsetof(Inv, kv_token_stride_bytes)>() +
                        static_cast<std::size_t>(kh) *
                            phaseKernargField<Inv, std::size_t, offsetof(Inv, kv_head_stride_bytes)>();
                    float *k_head = phaseKernargField<Inv, float *, offsetof(Inv, K_out)>() +
                                    static_cast<std::size_t>(kh) * 256u;
                    const bool kv_is_q8_1 = phaseKernargField<Inv, bool, offsetof(Inv, kv_is_q8_1)>();
                    auto *k_dst = static_cast<std::uint8_t *>(
                                      phaseKernargField<Inv, void *, offsetof(Inv, kv_keys_data)>()) +
                                  kv_off;
                    auto *v_dst = static_cast<std::uint8_t *>(
                                      phaseKernargField<Inv, void *, offsetof(Inv, kv_values_data)>()) +
                                  kv_off;
                    qsaNormAndRoPE256Wave64(
                        k_head, phaseKernargField<Inv, const float *, offsetof(Inv, k_norm_gamma)>(),
                        qk_eps, !phaseKernargField<Inv, bool, offsetof(Inv, skip_k_rope)>(),
                        pos, rdim, neg_log_theta, !kv_is_q8_1, k_dst, lane);
                    const float *v_head = phaseKernargField<Inv, float *, offsetof(Inv, V_out)>() +
                                          static_cast<std::size_t>(kh) * 256u;
                    if (__builtin_expect(kv_is_q8_1, 0))
                    {
                        __threadfence_block();
                        qsaAppendQ81Head256Wave64(
                            k_head, k_dst,
                            phaseKernargField<Inv, llaminar2::kv_hadamard::KVHadamardBasis, offsetof(Inv, kv_k_hadamard_basis)>(),
                            rdim, lane);
                        qsaAppendQ81Head256Wave64(
                            v_head, v_dst,
                            phaseKernargField<Inv, llaminar2::kv_hadamard::KVHadamardBasis, offsetof(Inv, kv_v_hadamard_basis)>(),
                            0, lane);
                    }
                    else
                    {
                        const float4 vv = *reinterpret_cast<const float4 *>(v_head + lane * 4);
                        auto *dst_v2 = reinterpret_cast<uint2 *>(v_dst) + lane;
                        *dst_v2 = make_uint2(packHalf2BitsExact(vv.x, vv.y), packHalf2BitsExact(vv.z, vv.w));
                    }
                }
            }

            if (bid == 0 && tid == 0 && phaseKernargField<Inv, bool, offsetof(Inv, has_retain_candidates)>())
            {
                constexpr std::uint64_t bytes = 128u * sizeof(float);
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
            if (__builtin_expect(bid == 0 && wave >= 12 && wave < 14, 0))
                qsaEmitStep0Replay1024(live, tid - 12 * 64);
            if (__builtin_expect(
                    bid >= (kGrid - 2) && phaseKernargField<Inv, bool, offsetof(Inv, has_no_ranking_indexer)>(),
                    0))
            {
                const int visible = orig_cached_tokens + 1;
                if (bid == kGrid - 2)
                {
                    if (tid < 64)
                    {
                        const auto *pos_dev =
                            phaseKernargField<Inv, const std::int32_t *, offsetof(Inv, position_ids_device)>();
                        const int pos =
                            pos_dev ? pos_dev[0] : phaseKernargField<Inv, int, offsetof(Inv, first_position)>();
                        qsaPreparePoolBlockWave64Exact(
                            inv.no_ranking_indexer, orig_cached_tokens, pos - orig_cached_tokens,
                            static_cast<unsigned>(tid));
                    }
                }
                else
                {
                    if (visible > qwen4exp::QwenSparseSelected)
                        __builtin_trap();
                    auto *sel_out = inv.no_ranking_indexer.selected;
                    if ((reinterpret_cast<std::uintptr_t>(sel_out) & 15u) == 0u)
                    {
                        const int vec_end = visible & ~3;
                        for (int base = tid * 4; base < vec_end; base += kThreads1024 * 4)
                            *reinterpret_cast<int4 *>(sel_out + base) = make_int4(base, base + 1, base + 2, base + 3);
                        if (vec_end + tid < visible)
                            sel_out[vec_end + tid] = vec_end + tid;
                    }
                    else
                    {
                        for (int token = tid; token < visible; token += kThreads1024)
                            sel_out[token] = token;
                    }
                    if (tid == 0)
                    {
                        inv.no_ranking_indexer.selected_count[0] = visible;
                        if (inv.no_ranking_indexer.selection_observations)
                            inv.no_ranking_indexer.selection_observations[0] = {0, 0, 0, 0};
                    }
                }
            }
            if (bid == 0)
            {
                auto *rh_mut = phaseKernargField<Inv, std::int32_t *, offsetof(Inv, d_ring_head_mut)>();
                if (rh_mut != nullptr)
                {
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (tid == 0)
                    {
                        const int cap = phaseKernargField<Inv, int, offsetof(Inv, kv_token_capacity)>();
                        *rh_mut = (orig_ring_head + 1) % cap;
                        const int next_cached = orig_cached_tokens + 1;
                        *phaseKernargField<Inv, std::int32_t *, offsetof(Inv, d_cached_tokens_mut)>() =
                            (next_cached > cap) ? cap : next_cached;
                    }
                }
            }
        }
        else if (bid == 0 && tid < 128)
        {
            qsaEmitStep0Replay1024(0, tid);
            if (tid == 0 && phaseKernargField<Inv, bool, offsetof(Inv, has_no_ranking_indexer)>())
            {
                inv.no_ranking_indexer.selected_count[0] = 0;
                if (inv.no_ranking_indexer.selection_observations)
                    inv.no_ranking_indexer.selection_observations[0] = {0, 0, 0, 0};
            }
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }

    /**
     * @brief L1I-compact (< 12 KB), 0-spill (`VS=0, SS=0, PRIV=0`) MI50 M=1 (`off` mode) Q6_K QSA Post megakernel
     *        (`row_capacity == 1`, `H = 2560`, `F = 1536`, `kp = 16`, `WoCB = 8`, `0B` extra PMA BOM).
     */
    template <int WoCB>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierQSAPostCompact1Kernel(GroupedVerifierQSAPostInvocation inv)
    {
        static_assert(WoCB == 8, "Compact1 QSA Post specializes Q6_K (8); Q8_0 uses DenseFAM1Post");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int F = 1536;
        constexpr int kGrid = 56;
        struct alignas(16) SharedM1Post
        {
            alignas(16) std::uint8_t lds_q8[1536];
            alignas(16) float lds_sc[48];
            alignas(16) std::uint32_t qh_lut[256];
            alignas(16) float fold[16 * 64];
        };
        __shared__ SharedM1Post shared;

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live == 0)
            return;

        auto *raw = static_cast<std::uint8_t *>(inv.scratch);
        auto *bar = reinterpret_cast<std::uint32_t *>(raw);
        std::size_t off = align64(kBarrierBytes);
        auto *attn_q8 = reinterpret_cast<std::int8_t *>(raw + off);
        off += align64(static_cast<std::size_t>(F) * sizeof(std::int8_t));
        auto *attn_sc = reinterpret_cast<float *>(raw + off);

        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        unsigned barrier_phase = 0u;

        // Phase 1: 48-CTA vectorized 8-lane DPP sigmoid(fa_gate)*attn + SingleQ8 || waves 4..7 Q6_K LUT init
        const bool wrote = (bid < 48 && tid < 8);
        if (wrote)
        {
            const std::size_t el = static_cast<std::size_t>(bid) * 32u + static_cast<std::size_t>(tid << 2);
            const uint4 fgu = fast_cb::loadG4<false>(fast_cb::uniformPtr(inv.fa_gate) + el);
            const uint4 atu = fast_cb::loadG4<false>(fast_cb::uniformPtr(inv.attn_in_out) + el);
            const float4 gated = make_float4(
                (1.0f / (1.0f + expf(-__uint_as_float(fgu.x)))) * __uint_as_float(atu.x),
                (1.0f / (1.0f + expf(-__uint_as_float(fgu.y)))) * __uint_as_float(atu.y),
                (1.0f / (1.0f + expf(-__uint_as_float(fgu.z)))) * __uint_as_float(atu.z),
                (1.0f / (1.0f + expf(-__uint_as_float(fgu.w)))) * __uint_as_float(atu.w));
            *reinterpret_cast<float4 *>(inv.attn_in_out + el) = gated;
            quantizeQuad8LaneTransposedExact<1, false>(gated, attn_q8, attn_sc, nullptr, bid, 0, tid);
        }
        else if (wave >= 4 && wave < 8)
        {
            initQ6KHighBitLut256(shared.qh_lut, tid - 256);
        }
        gridBarrier1024<false>(bar, kGrid, barrier_phase, bid < 48 && wave == 0);

        // Phase 2: 0.15 us 1.5 KB LDS stage + Pipe=3 LDS-broadcast Wo [2560, 1536] (SS = 0!)
        if (tid < 96)
            reinterpret_cast<uint4 *>(shared.lds_q8)[tid] =
                fast_cb::loadG4<false>(reinterpret_cast<const uint4 *>(attn_q8) + tid);
        if (tid < 48)
            shared.lds_sc[tid] = __uint_as_float(fast_cb::loadG32<false>(attn_sc + tid));
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

        const int c0 = __builtin_amdgcn_readfirstlane((bid * H) / kGrid);
        const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / kGrid);
        const auto up_wo = fast_cb::hoistUniformPlanes(inv.wo.quantised, static_cast<std::uint32_t>(H));
        ldsBroadcastProj64M1Exact<WoCB, 3>(
            up_wo, static_cast<std::uint32_t>(H), c0, c1 - c0,
            reinterpret_cast<const int4 *>(shared.lds_q8),
            shared.lds_sc, nullptr, shared.qh_lut, shared.fold,
            [&](int col, float val) __attribute__((always_inline)) {
                inv.attn_proj_out[col] = val;
            });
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
        std::uint8_t *lds_raw,
        unsigned &bp,
        int bid,
        int tid,
        int wave,
        int lane) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int kGrid = 56;

        // =====================================================================
        // Phase 1+2 (ZERO Bar 2!): In-CTA single-branch BranchRMSNorm -> lds_q8/lds_sc
        //   + 15-wave (5x3) even-aligned 2-lane/col Pipe=3 S32 HC_Down (0-ULP exact!).
        // Every CTA owns br = bid / 15 (15 CTAs/branch -> eliminates 56-CU idle stall,
        // Bar 2, and global normQ8 store/reload round-trip). Deferred trunk_out flush
        // runs strictly AFTER Bar 3 so prev_write_residual may alias trunk_out in-place.
        // =====================================================================
        const int norm_br = __builtin_amdgcn_readfirstlane(bid / 14);
        const bool is_br_owner = (bid == norm_br * 14);
        const std::size_t norm_base = static_cast<std::size_t>(norm_br) * 2560u;
        float4 def_p4{};
        {
            constexpr int kDownStride = 93;
            const int br = norm_br;
            auto *lds_q8_u32 = reinterpret_cast<unsigned *>(lds_raw);       // [0..2560)
            const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_raw);
            float *lds_sc = reinterpret_cast<float *>(lds_raw + 2560u);     // [2560..2880)
            float *lds_red = reinterpret_cast<float *>(lds_raw + 2880u);    // [2880..3904)
            float *lds_vals = reinterpret_cast<float *>(lds_raw + 4096u);   // [4096..14336)
            auto *lds_vals4 = reinterpret_cast<float4 *>(lds_vals);

            float4 my_g4{};
            if (tid < 640)
            {
                const uint4 gu = fast_cb::loadG4<false>(fast_cb::uniformPtr(inv.hc.norm_gain + norm_base) + (tid << 2));
                my_g4 = make_float4(__uint_as_float(gu.x), __uint_as_float(gu.y),
                                    __uint_as_float(gu.z), __uint_as_float(gu.w));
                if (inv.hc.has_previous_write)
                {
                    const uint4 rvu = fast_cb::loadG4<false>(fast_cb::uniformPtr(inv.hc.prev_write_residual + norm_base) + (tid << 2));
                    const uint4 bvu = fast_cb::loadG4<false>(fast_cb::uniformPtr(inv.hc.prev_write_block) + (tid << 2));
                    const float gate = qwen4exp::branch_norm_native::residualGate(
                        __uint_as_float(__builtin_amdgcn_readfirstlane(
                            fast_cb::loadG32<false>(inv.hc.prev_write_gates + br))));
                    def_p4.x = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.x), gate, __uint_as_float(bvu.x));
                    def_p4.y = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.y), gate, __uint_as_float(bvu.y));
                    def_p4.z = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.z), gate, __uint_as_float(bvu.z));
                    def_p4.w = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.w), gate, __uint_as_float(bvu.w));
                }
                else
                {
                    const uint4 svu = fast_cb::loadG4<false>(fast_cb::uniformPtr(inv.hc.trunk_out + norm_base) + (tid << 2));
                    def_p4 = make_float4(__uint_as_float(svu.x), __uint_as_float(svu.y),
                                         __uint_as_float(svu.z), __uint_as_float(svu.w));
                }
                lds_vals4[tid] = def_p4;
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
                partial, lds_red, static_cast<unsigned>(tid), tid < 256);
            if (tid < 640)
            {
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(lds_red[0], 2560, inv.hc.hc_eps);
                float4 n4{
                    qwen4exp::branch_norm_native::normalizedElement(def_p4.x, inv_rms, my_g4.x),
                    qwen4exp::branch_norm_native::normalizedElement(def_p4.y, inv_rms, my_g4.y),
                    qwen4exp::branch_norm_native::normalizedElement(def_p4.z, inv_rms, my_g4.z),
                    qwen4exp::branch_norm_native::normalizedElement(def_p4.w, inv_rms, my_g4.w)};
                if (is_br_owner)
                    reinterpret_cast<float4 *>(inv.hc.normalized_out + norm_base)[tid] = n4;
                float m = fmaxf(fmaxf(fabsf(n4.x), fabsf(n4.z)), fmaxf(fabsf(n4.y), fabsf(n4.w)));
#if defined(__gfx906__)
                float r;
                __asm__ volatile(
                    "s_nop 1\n\t"
                    "v_max_f32_dpp %0, %1, %1 row_shl:4 row_mask:0xf bank_mask:0x5\n\t"
                    "v_max_f32_dpp %0, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xa\n\t"
                    "s_nop 1\n\t"
                    "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
                    "s_nop 1\n\t"
                    "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"
                    : "=&v"(r) : "v"(m));
                m = r;
#else
                m = fmaxf(m, __shfl_xor(m, 4, 8));
                m = fmaxf(m, __shfl_xor(m, 2, 8));
                m = fmaxf(m, __shfl_xor(m, 1, 8));
#endif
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
                if (is_br_owner && inv.hc.injection_out != nullptr &&
                    inv.hc.injection.encoding == WeightEncoding::NativeQuantised)
                {
                    *reinterpret_cast<unsigned *>(hc_sc.normQ8() + norm_base + static_cast<std::size_t>(tid << 2)) = packed;
                    int sum = (q0 + q1) + (q2 + q3);
                    sum += __shfl_xor(sum, 4, 8);
                    sum += __shfl_xor(sum, 2, 8);
                    sum += __shfl_xor(sum, 1, 8);
                    if ((tid & 7) == 0)
                        hc_sc.normMeta()[(norm_base >> 5) + static_cast<std::size_t>(tid >> 3)] =
                            make_float2(scale, static_cast<float>(sum));
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            float *lds_terms = reinterpret_cast<float *>(lds_raw + 2880u);
            const int pc0 = __builtin_amdgcn_readfirstlane(((bid * 2560) / kGrid) << 1);
            const int pc1 = __builtin_amdgcn_readfirstlane((((bid + 1) * 2560) / kGrid) << 1);
            const int pc_cnt = pc1 - pc0;
            const int wg = __builtin_amdgcn_readfirstlane(wave / 3);
            const int wc = __builtin_amdgcn_readfirstlane(wave - wg * 3);
            const int lc2 = lane >> 1;
            const int hp2 = lane & 1;
            const int pc_loc = wc * 32 + lc2;
            if (wave < 15 && pc_loc < pc_cnt)
            {
                const int pc = pc0 + pc_loc;
                const int part = pc / 320;
                const int col = pc - part * 320;
                const int b_off = (part - (br << 2)) * 20 + (wg << 2);
                const int g_blk0 = part * 20 + (wg << 2);
                const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_down.quantised.payload));
                const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_down.quantised.scales));
                const bool odd = (col & 1) != 0;
                auto ld = [&](int j, uint4 &wv, std::uint32_t &s32) __attribute__((always_inline)) {
                    const std::uint32_t lin = static_cast<std::uint32_t>(g_blk0 + j) * 320u + static_cast<std::uint32_t>(col);
                    wv = fast_cb::loadBufSlc4(r_wp, (lin << 5u) | (static_cast<std::uint32_t>(hp2) << 4u));
                    s32 = fast_cb::loadBufSlc32(r_ws, (lin & ~1u) << 1u);
                };
                float acc = 0.0f;
                auto cs = [&](int j, const uint4 &wv, std::uint32_t s32) __attribute__((always_inline)) {
                    const int4 av = lds_q8_i4[((b_off + j) << 1) | hp2];
                    int d = rocm_integer_contract::signedDot4(av.x, static_cast<int>(wv.x), 0);
                    d = rocm_integer_contract::signedDot4(av.y, static_cast<int>(wv.y), d);
                    d = rocm_integer_contract::signedDot4(av.z, static_cast<int>(wv.z), d);
                    d = rocm_integer_contract::signedDot4(av.w, static_cast<int>(wv.w), d);
                    const int dm = pairSumXor1Prefix(d);
                    if (hp2 == 0)
                    {
                        const std::uint16_t sv = odd ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                        const float term = device_native_quantised_contract::singleScaleBlock(
                            dm, __half2float(__ushort_as_half(sv)), lds_sc[b_off + j]);
                        if (wg == 0)
                            acc = device_fp32_contract::add(acc, term);
                        else
                            lds_terms[((wg << 2) + j - 3) * kDownStride + pc_loc] = term;
                    }
                };
                uint4 wA{}, wB{}, wC{};
                std::uint32_t sA = 0u, sB = 0u, sC = 0u;
                ld(0, wA, sA); ld(1, wB, sB); ld(2, wC, sC);
                cs(0, wA, sA); ld(3, wA, sA);
                cs(1, wB, sB); cs(2, wC, sC); cs(3, wA, sA);
                if (wg == 0 && hp2 == 0)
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
        if (is_br_owner && inv.hc.has_previous_write && tid < 640)
            reinterpret_cast<float4 *>(inv.hc.trunk_out + norm_base)[tid] = def_p4;

        // =====================================================================
        // Phase 3 (ZERO Bar 3!): In-CTA L2-hot 20 KB 2x8 batched fold + /4-SiLU + TwoTermQ8 ->
        //                        16-wave (4 branches x 2 col-halves x 2 K-groups) 2-lane/col Pipe=3 HC_Up + ResidualRead!
        // =====================================================================
        {
            auto *lds_p = reinterpret_cast<std::int8_t *>(lds_raw);
            auto *lds_r = reinterpret_cast<std::int8_t *>(lds_raw + 320u);
            const auto *lds_p_i4 = reinterpret_cast<const int4 *>(lds_raw);
            const auto *lds_r_i4 = reinterpret_cast<const int4 *>(lds_raw + 320u);
            float *lds_ps = reinterpret_cast<float *>(lds_raw + 640u);
            float *lds_rs = reinterpret_cast<float *>(lds_raw + 704u);
            float *lds_logits_p = reinterpret_cast<float *>(lds_raw + 768u);
            float *lds_logits_r = reinterpret_cast<float *>(lds_raw + 1536u);
            float *lds_hi_p = reinterpret_cast<float *>(lds_raw + 2304u);
            float *lds_hi_r = reinterpret_cast<float *>(lds_raw + 6144u);

            const int sg0 = tid >> 5;
            const int wl0 = tid & 31;
            if (sg0 < 10)
            {
                const int col = (sg0 << 5) | wl0;
                const float *dp = fast_cb::uniformPtr(hc_sc.hcDownPartials()) + col;
                float v0 = __uint_as_float(fast_cb::loadG32<false>(dp + 0 * 320));
                float v1 = __uint_as_float(fast_cb::loadG32<false>(dp + 1 * 320));
                float v2 = __uint_as_float(fast_cb::loadG32<false>(dp + 2 * 320));
                float v3 = __uint_as_float(fast_cb::loadG32<false>(dp + 3 * 320));
                float v4 = __uint_as_float(fast_cb::loadG32<false>(dp + 4 * 320));
                float v5 = __uint_as_float(fast_cb::loadG32<false>(dp + 5 * 320));
                float v6 = __uint_as_float(fast_cb::loadG32<false>(dp + 6 * 320));
                float v7 = __uint_as_float(fast_cb::loadG32<false>(dp + 7 * 320));
                float w0 = __uint_as_float(fast_cb::loadG32<false>(dp + 8 * 320));
                float w1 = __uint_as_float(fast_cb::loadG32<false>(dp + 9 * 320));
                float w2 = __uint_as_float(fast_cb::loadG32<false>(dp + 10 * 320));
                float w3 = __uint_as_float(fast_cb::loadG32<false>(dp + 11 * 320));
                float w4 = __uint_as_float(fast_cb::loadG32<false>(dp + 12 * 320));
                float w5 = __uint_as_float(fast_cb::loadG32<false>(dp + 13 * 320));
                float w6 = __uint_as_float(fast_cb::loadG32<false>(dp + 14 * 320));
                float w7 = __uint_as_float(fast_cb::loadG32<false>(dp + 15 * 320));
                float raw = 0.0f;
                asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3), "+v"(v4), "+v"(v5), "+v"(v6), "+v"(v7));
                raw = device_fp32_contract::add(raw, v0); raw = device_fp32_contract::add(raw, v1);
                raw = device_fp32_contract::add(raw, v2); raw = device_fp32_contract::add(raw, v3);
                raw = device_fp32_contract::add(raw, v4); raw = device_fp32_contract::add(raw, v5);
                raw = device_fp32_contract::add(raw, v6); raw = device_fp32_contract::add(raw, v7);
                asm volatile("" : "+v"(w0), "+v"(w1), "+v"(w2), "+v"(w3), "+v"(w4), "+v"(w5), "+v"(w6), "+v"(w7));
                raw = device_fp32_contract::add(raw, w0); raw = device_fp32_contract::add(raw, w1);
                raw = device_fp32_contract::add(raw, w2); raw = device_fp32_contract::add(raw, w3);
                raw = device_fp32_contract::add(raw, w4); raw = device_fp32_contract::add(raw, w5);
                raw = device_fp32_contract::add(raw, w6); raw = device_fp32_contract::add(raw, w7);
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

            const int ch0 = __builtin_amdgcn_readfirstlane(((bid * (H >> 1)) / kGrid) << 1);
            const int ch1 = __builtin_amdgcn_readfirstlane((((bid + 1) * (H >> 1)) / kGrid) << 1);
            const int n_ch = ch1 - ch0; // 42 or 44 (even 64B & S32-pair aligned)
            const int lc2 = lane >> 1;
            const int hp2 = lane & 1;
            const int wp = __builtin_amdgcn_readfirstlane(wave >> 1);
            const int kg = __builtin_amdgcn_readfirstlane(wave & 1);
            const int br = __builtin_amdgcn_readfirstlane(wp >> 1);
            const int cw = __builtin_amdgcn_readfirstlane(wp & 1);
            const int ch_loc = cw * 24 + lc2;
            if (lc2 < 24 && ch_loc < n_ch)
            {
                const std::uint32_t col_u = static_cast<std::uint32_t>(br * H + ch0 + ch_loc);
                const std::uint32_t pv0 = (col_u << 5u) | (static_cast<std::uint32_t>(hp2) << 4u);
                const std::uint32_t sv0 = (col_u & ~1u) << 1u;
                const bool odd = (col_u & 1u) != 0u;
                const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_up.quantised.payload));
                const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_up.quantised.scales));
                const int b0 = kg * 5;
                auto ld = [&](int j, uint4 &wv, std::uint32_t &s32) __attribute__((always_inline)) {
                    const std::uint32_t bku = static_cast<std::uint32_t>(b0 + j);
                    wv = fast_cb::loadBufSlc4(r_wp, pv0, bku * (10240u << 5u));
                    s32 = fast_cb::loadBufSlc32(r_ws, sv0 + bku * (10240u << 1u));
                };
                float sp = 0.0f, sr = 0.0f;
                auto cs = [&](int j, const uint4 &wv, std::uint32_t s32) __attribute__((always_inline)) {
                    const int bk = b0 + j;
                    const int4 pa = lds_p_i4[(bk << 1) | hp2];
                    int dp = rocm_integer_contract::signedDot4(pa.x, static_cast<int>(wv.x), 0);
                    dp = rocm_integer_contract::signedDot4(pa.y, static_cast<int>(wv.y), dp);
                    dp = rocm_integer_contract::signedDot4(pa.z, static_cast<int>(wv.z), dp);
                    dp = rocm_integer_contract::signedDot4(pa.w, static_cast<int>(wv.w), dp);
                    const int4 ra = lds_r_i4[(bk << 1) | hp2];
                    int dq = rocm_integer_contract::signedDot4(ra.x, static_cast<int>(wv.x), 0);
                    dq = rocm_integer_contract::signedDot4(ra.y, static_cast<int>(wv.y), dq);
                    dq = rocm_integer_contract::signedDot4(ra.z, static_cast<int>(wv.z), dq);
                    dq = rocm_integer_contract::signedDot4(ra.w, static_cast<int>(wv.w), dq);
                    const int dpm = pairSumXor1Prefix(dp);
                    const int dqm = pairSumXor1Prefix(dq);
                    if (hp2 == 0)
                    {
                        const std::uint16_t sv = odd ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                        const float wsf = __half2float(__ushort_as_half(sv));
                        const float tp = device_native_quantised_contract::singleScaleBlock(dpm, wsf, lds_ps[bk]);
                        const float tr = device_native_quantised_contract::singleScaleBlock(dqm, wsf, lds_rs[bk]);
                        if (kg == 0) { sp = device_fp32_contract::add(sp, tp); sr = device_fp32_contract::add(sr, tr); }
                        else { const int idx = j * 192 + br * 48 + ch_loc; lds_hi_p[idx] = tp; lds_hi_r[idx] = tr; }
                    }
                };
                uint4 wA{}, wB{}, wC{};
                std::uint32_t sA = 0u, sB = 0u, sC = 0u;
                ld(0, wA, sA); ld(1, wB, sB); ld(2, wC, sC);
                cs(0, wA, sA); ld(3, wA, sA);
                cs(1, wB, sB); ld(4, wB, sB);
                cs(2, wC, sC); cs(3, wA, sA); cs(4, wB, sB);
                if (kg == 0 && hp2 == 0)
                {
                    lds_logits_p[br * 48 + ch_loc] = sp;
                    lds_logits_r[br * 48 + ch_loc] = sr;
                }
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
                auto fold_lg = [&](int br_i) __attribute__((always_inline)) -> float {
                    const int idx = br_i * 48 + tid;
                    float sp = lds_logits_p[idx], sr = lds_logits_r[idx];
                    sp = device_fp32_contract::add(sp, lds_hi_p[0 * 192 + idx]);
                    sp = device_fp32_contract::add(sp, lds_hi_p[1 * 192 + idx]);
                    sp = device_fp32_contract::add(sp, lds_hi_p[2 * 192 + idx]);
                    sp = device_fp32_contract::add(sp, lds_hi_p[3 * 192 + idx]);
                    sp = device_fp32_contract::add(sp, lds_hi_p[4 * 192 + idx]);
                    sr = device_fp32_contract::add(sr, lds_hi_r[0 * 192 + idx]);
                    sr = device_fp32_contract::add(sr, lds_hi_r[1 * 192 + idx]);
                    sr = device_fp32_contract::add(sr, lds_hi_r[2 * 192 + idx]);
                    sr = device_fp32_contract::add(sr, lds_hi_r[3 * 192 + idx]);
                    sr = device_fp32_contract::add(sr, lds_hi_r[4 * 192 + idx]);
                    return device_fp32_contract::add(sp, sr);
                };
                const float l0 = fold_lg(0), l1 = fold_lg(1), l2 = fold_lg(2), l3 = fold_lg(3);
                if (inv.hc.read_logits_out != nullptr)
                {
                    inv.hc.read_logits_out[0 * 2560 + ch] = l0;
                    inv.hc.read_logits_out[1 * 2560 + ch] = l1;
                    inv.hc.read_logits_out[2 * 2560 + ch] = l2;
                    inv.hc.read_logits_out[3 * 2560 + ch] = l3;
                }
                asm volatile("" : "+v"(n0), "+v"(n1), "+v"(n2), "+v"(n3));
                float m = 0.0f;
                m = appendReadBranch0ULP(m, l0, n0);
                m = appendReadBranch0ULP(m, l1, n1);
                m = appendReadBranch0ULP(m, l2, n2);
                m = appendReadBranch0ULP(m, l3, n3);
                inv.hc.mixed_out[ch] = m * 0.25f;
            }
            gridBarrier1024<false>(hc_sc.bar, kGrid, bp, true);
        }

        // Phase 4: In-CTA LDS MixedQ8 (10 KB L2-hot -> 0.3 us, ZERO s_dcache_inv!) +
        //          100%-64-Lane-Full 1-Lane/Col L1D Pipe=3 QKV (keeps lds_q8/lds_sc live into Phase 5!).
        auto *lds_q8 = reinterpret_cast<std::int8_t *>(lds_raw);           // 2,560 B
        const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_raw);
        float *lds_sc = reinterpret_cast<float *>(lds_raw + 2560u);        // 320 B
        float *lds_fold = reinterpret_cast<float *>(lds_raw + 3072u);      // up to 16,384 B (ends 19,456 B)
        const int wq_n = __builtin_amdgcn_readfirstlane(inv.wq.n);
        const int kv_stride = __builtin_amdgcn_readfirstlane(inv.local_kv_heads * 256);
        const bool deferred_v256 = (wq_n == 3072 && kv_stride == 512 &&
                                    inv.local_q_heads + inv.local_kv_heads <= 16 &&
                                    !inv.kv_is_q8_1);
        {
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
                    w0 = loadBufL1D4Soff(r_wp, pv0, bku * p_step);
                    w1 = loadBufL1D4Soff(r_wp, pv0 | 16u, bku * p_step);
                    const std::uint32_t s32 = loadBufL1D32Soff(r_ws, sv0, bku * s_step);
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

            if (__builtin_expect(wq_n == 3072 && kv_stride == 512, 1))
            {
                // TP=4 Single-Pass Q[0..3071] + K[0..511] across 56/56 CTAs x 64/64 FULL lanes!
                // V[0..511] runs in Phase 5 on free CTAs 16..31 (100% overlapped with QKNorm+RoPE+Inj, ZERO Pass 2!).
                {
                    const bool is_q = (bid < 48);
                    const int col = (is_q ? (bid << 6) : ((bid - 48) << 6)) + lane;
                    const auto up = is_q ? fast_cb::hoistUniformPlanes(inv.wq.quantised, 3072u)
                                         : fast_cb::hoistUniformPlanes(inv.wk.quantised, 512u);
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
                            inv.K_out[col] = sum;
                        }
                    }
                }
                if (!deferred_v256)
                {
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const int tc0 = __builtin_amdgcn_readfirstlane((bid * 512) / kGrid);
                    const int tc1 = __builtin_amdgcn_readfirstlane(((bid + 1) * 512) / kGrid);
                    const int tnc = tc1 - tc0; // 9 or 10
                    if (lane < tnc)
                    {
                        const auto up_v = fast_cb::hoistUniformPlanes(inv.wv.quantised, 512u);
                        lds_fold[wave * 16 + lane] = run5BlksPipe3S32(up_v, tc0 + lane, wave * 5);
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (tid < tnc)
                    {
                        float sum = 0.0f;
#pragma unroll
                        for (int pi = 0; pi < 16; ++pi)
                            sum = device_fp32_contract::add(sum, lds_fold[pi * 16 + tid]);
                        inv.V_out[tc0 + tid] = sum;
                    }
                }
            }
            else
            {
                // Balanced 32-col/tile path (blk.48 TP=1 wq_n=12288, kv_stride=512 -> 416 tiles = 6..7/CTA)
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

        // Phase 5: Q/K RMSNorm + RoPE + inline FP16 KV append (bid < local_q_heads + local_kv_heads)
        //          || Overlapped V[256..511] + kh=1 FP16 KV append on free CTAs 16..23 (0.00 us!)
        //          || Overlapped Q8_0 / FP32 Injection on free CTAs 40..43 (0.00 us!).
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
                const bool write_fp16_kv = inv.has_dense_kv_append && !inv.kv_is_q8_1;
                float *k_head = inv.K_out + static_cast<std::size_t>(kh) * 256u;
                qsaNormAndRoPE256Wave64(
                    k_head, inv.k_norm_gamma, inv.qk_norm_eps,
                    !inv.skip_k_rope, pos, inv.rotary_dim, inv.rope_neg_log_theta,
                    write_fp16_kv,
                    write_fp16_kv ? (static_cast<std::uint8_t *>(inv.kv_keys_data) + kv_off) : nullptr,
                    lane);
                if (inv.has_dense_kv_append && inv.kv_is_q8_1)
                {
                    __threadfence_block();
                    const float *v_head = inv.V_out + static_cast<std::size_t>(kh) * 256u;
                    qsaAppendQ81Head256Wave64(
                        k_head, static_cast<std::uint8_t *>(inv.kv_keys_data) + kv_off,
                        inv.kv_k_hadamard_basis, inv.rotary_dim, lane);
                    qsaAppendQ81Head256Wave64(
                        v_head, static_cast<std::uint8_t *>(inv.kv_values_data) + kv_off,
                        inv.kv_v_hadamard_basis, 0, lane);
                }
                else if (inv.has_dense_kv_append && !deferred_v256)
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
        else if (deferred_v256 && bid >= 16 && bid < 32)
        {
            // 16 CTAs x 32 cols x 2-lane/col (64/64 FULL lanes, 16 K-waves x 5 blks Pipe=3, reads live lds_q8/lds_sc!)
            // Covers ALL V[0..511] + kh in {0, 1} FP16 KV append!
            const int v_tile = bid - 16;
            const int c32 = lane >> 1;
            const int hp = lane & 1;
            const int b0 = __builtin_amdgcn_readfirstlane(wave * 5);
            const auto up_v = fast_cb::hoistUniformPlanes(inv.wv.quantised, 512u);
            const auto r_wp = fast_cb::makeSlcBufferRsrc(up_v.payload);
            const auto r_ws = fast_cb::makeSlcBufferRsrc(up_v.scales);
            const std::uint32_t col_u = static_cast<std::uint32_t>((v_tile << 5) + c32);
            const std::uint32_t pv0 = (col_u << 5u) | (static_cast<std::uint32_t>(hp) << 4u);
            const std::uint32_t sv0 = (col_u & ~1u) << 1u;
            const bool odd = (col_u & 1u) != 0u;
            auto ld2 = [&](int j, uint4 &wv, std::uint16_t &sv) __attribute__((always_inline)) {
                const std::uint32_t bku = static_cast<std::uint32_t>(b0 + j);
                wv = loadBufL1D4Soff(r_wp, pv0, bku * (512u << 5u));
                const std::uint32_t s32 = loadBufL1D32Soff(r_ws, sv0, bku * (512u << 1u));
                sv = odd ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
            };
            float acc = 0.0f;
            auto cs2 = [&](int j, const uint4 &wv, std::uint16_t sv) __attribute__((always_inline)) {
                const int bk = b0 + j;
                const int4 av = lds_q8_i4[(bk << 1) | hp];
                int d = rocm_integer_contract::signedDot4(av.x, static_cast<int>(wv.x), 0);
                d = rocm_integer_contract::signedDot4(av.y, static_cast<int>(wv.y), d);
                d = rocm_integer_contract::signedDot4(av.z, static_cast<int>(wv.z), d);
                d = rocm_integer_contract::signedDot4(av.w, static_cast<int>(wv.w), d);
                const int dm = pairSumXor1Prefix(d);
                if (hp == 0)
                {
                    acc = device_fp32_contract::add(
                        acc, device_native_quantised_contract::singleScaleBlock(
                                 dm, __half2float(__ushort_as_half(sv)), lds_sc[bk]));
                }
            };
            uint4 wA{}, wB{}, wC{};
            std::uint16_t sA = 0u, sB = 0u, sC = 0u;
            ld2(0, wA, sA); ld2(1, wB, sB); ld2(2, wC, sC);
            cs2(0, wA, sA); ld2(3, wA, sA);
            cs2(1, wB, sB); ld2(4, wB, sB);
            cs2(2, wC, sC); cs2(3, wA, sA); cs2(4, wB, sB);
            if (hp == 0)
                lds_fold[wave * 32 + c32] = acc;
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            float *lds_v = lds_fold + 512;
            if (tid < 32)
            {
                float sum = 0.0f;
#pragma unroll
                for (int pi = 0; pi < 16; ++pi)
                    sum = device_fp32_contract::add(sum, lds_fold[pi * 32 + tid]);
                inv.V_out[(v_tile << 5) + tid] = sum;
                lds_v[tid] = sum;
            }
            if (inv.has_dense_kv_append)
            {
                __builtin_amdgcn_wave_barrier();
                if (tid < 8)
                {
                    const int v_kh = v_tile >> 3;
                    const std::size_t kv_off =
                        static_cast<std::size_t>(orig_ring_head) * inv.kv_token_stride_bytes +
                        static_cast<std::size_t>(v_kh) * inv.kv_head_stride_bytes;
                    const float v0 = lds_v[tid * 4 + 0];
                    const float v1 = lds_v[tid * 4 + 1];
                    const float v2 = lds_v[tid * 4 + 2];
                    const float v3 = lds_v[tid * 4 + 3];
                    auto *dst_v2 = reinterpret_cast<uint2 *>(
                                       static_cast<std::uint8_t *>(inv.kv_values_data) + kv_off) +
                                   (((v_tile & 7) << 3) + tid);
                    *dst_v2 = make_uint2(packHalf2BitsExact(v0, v1), packHalf2BitsExact(v2, v3));
                }
            }
        }
        else if (bid >= 40 && bid < 44 && inv.hc.injection_out != nullptr)
        {
            float *lds_inj = lds_fold;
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
                    lds_inj[wave * 20 + lane] = b_term;
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < 16)
                {
                    float psum = 0.0f;
                    const float *bp_ptr = lds_inj + tid * 20;
                    for (int j = 0; j < 20; ++j)
                        psum = device_fp32_contract::add(psum, bp_ptr[j]);
                    lds_inj[320 + tid] = psum;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid == 0)
                {
                    float tot = 0.0f;
                    for (int pi = 0; pi < 16; ++pi)
                        tot = device_fp32_contract::add(tot, lds_inj[320 + pi]);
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
                    lds_inj[tid] = partial;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (wave == 0)
                {
                    float v = (lds_inj[lane] + lds_inj[lane + 128]) +
                              (lds_inj[lane + 64] + lds_inj[lane + 192]);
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
        (void)inv; (void)hc_sc; (void)lds_raw; (void)bp; (void)bid; (void)tid; (void)wave; (void)lane;
        __builtin_trap();
#endif
    }

#if !defined(LLAMINAR_QSA_SKIP_DENSEFA_M1_KERNELS)
    __global__ __launch_bounds__(1024, 1)
    void groupedVerifierDenseFAM1Kernel(GroupedVerifierQSAPreInvocation inv)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int R = 320;
        __shared__ alignas(64) std::uint8_t lds_raw[22528];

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
        runGroupedVerifierDenseFAM1Body(inv, hc_sc, lds_raw, bp, bid, tid, wave, lane);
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
        constexpr int kGrid = 56;
        // 9,728 B total LDS (<= 10 KB): 6,144 B Q8 activations + 768 B scales + 2,816 B fold/peer-push.
        // Eliminates s_dcache_inv and SMEM scalar-cache stalls while hitting 94% of HBM2 roof via Pipe=3!
        __shared__ alignas(16) int4 lds_aq[192 * 2];    // 6,144 B (covers F <= 6144: 192 Q8 blocks)
        __shared__ alignas(16) float lds_am[192];       // 768 B
        __shared__ alignas(16) float lds_fold[16 * 48]; // 3,072 B (also hosts inline peer-push)

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live == 0)
            return;

        const int F = __builtin_amdgcn_readfirstlane(inv.feature_dim);
        const int f_blks = __builtin_amdgcn_readfirstlane(F >> 5);
        const int bpp = __builtin_amdgcn_readfirstlane(f_blks >> 4); // 12 for F=6144, 6 for F=3072, 3 for F=1536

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

        // Phase 1: either fused virtual-33 attention reduce (+ optional commitPartial) OR plain sigmoid(fa_gate) * attn + SingleQ8.
        const int n_heads = __builtin_amdgcn_readfirstlane(F >> 8);
        if (inv.has_fused_attn_reduce)
        {
            if (bid < n_heads)
            {
                const auto *parts = inv.fused_gpu_partials + static_cast<std::size_t>(bid) * 33u;
                const int selected = __builtin_amdgcn_readfirstlane(inv.fused_selected_count[0]);
                if (selected <= 0 || selected > qwen4exp::QwenSparseSelected)
                    __builtin_trap();
                const int active_parts = (selected + 63) >> 6;
                float *s_den = lds_fold;
                float *s_scale = lds_fold + 64;
                auto *s_keys = reinterpret_cast<std::uint32_t *>(lds_fold + 128);
                auto *s_vals = reinterpret_cast<std::uint32_t *>(lds_fold + 192);
                if (tid < 64)
                {
                    float my_max = -INFINITY;
                    float my_den = 0.0f;
                    if (tid < active_parts)
                    {
                        const float2 md = *reinterpret_cast<const float2 *>(&parts[tid].maximum);
                        my_max = md.x;
                        my_den = md.y;
                        s_den[tid] = my_den;
                        if (inv.fused_observations)
                        {
                            s_keys[tid] = parts[tid].key_elements;
                            s_vals[tid] = parts[tid].value_elements;
                        }
                    }
                    float maximum = my_max;
#pragma unroll
                    for (int dist = 32; dist; dist >>= 1)
                        maximum = fmaxf(maximum, __shfl_xor(maximum, dist, 64));
                    if (tid < active_parts)
                        s_scale[tid] = (my_den == 0.0f) ? 0.0f : expf(my_max - maximum);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < 256)
                {
                    float res = 0.0f;
                    float local_den = 0.0f;
                    int part = 0;
                    for (; part + 3 < active_parts; part += 4)
                    {
                        const float w0 = parts[part + 0].weighted[tid];
                        const float w1 = parts[part + 1].weighted[tid];
                        const float w2 = parts[part + 2].weighted[tid];
                        const float w3 = parts[part + 3].weighted[tid];
                        const float s0 = s_scale[part + 0], d0 = s_den[part + 0];
                        const float s1 = s_scale[part + 1], d1 = s_den[part + 1];
                        const float s2 = s_scale[part + 2], d2 = s_den[part + 2];
                        const float s3 = s_scale[part + 3], d3 = s_den[part + 3];
                        res = fmaf(w0, s0, res); local_den = fmaf(d0, s0, local_den);
                        res = fmaf(w1, s1, res); local_den = fmaf(d1, s1, local_den);
                        res = fmaf(w2, s2, res); local_den = fmaf(d2, s2, local_den);
                        res = fmaf(w3, s3, res); local_den = fmaf(d3, s3, local_den);
                    }
                    for (; part < active_parts; ++part)
                    {
                        const float w = parts[part].weighted[tid];
                        const float sc = s_scale[part];
                        res = fmaf(w, sc, res);
                        local_den = fmaf(s_den[part], sc, local_den);
                    }
                    const int empty_tail = 33 - active_parts;
                    if (empty_tail >= 1) res = fmaf(0.0f, 0.0f, res);
                    if (empty_tail >= 2) res = fmaf(0.0f, 0.0f, res);
                    if (!(isfinite(local_den) && local_den > 0.0f))
                        __builtin_trap();
                    if (tid == 0 && inv.fused_observations)
                    {
                        qwen4exp::QwenSparseAttentionObservation obs{};
                        obs.selected_tokens = static_cast<std::uint32_t>(selected);
                        for (int i = 0; i < active_parts; ++i)
                        {
                            obs.key_elements += s_keys[i];
                            obs.value_elements += s_vals[i];
                        }
                        inv.fused_observations[bid] = obs;
                    }
                    res /= local_den;
                    const std::size_t elem = static_cast<std::size_t>(bid) * 256u + static_cast<std::size_t>(tid);
                    const float sig = 1.0f / (1.0f + expf(-inv.fa_gate[elem]));
                    const float gated = sig * res;
                    inv.attn_in_out[elem] = gated;
                    quantizeBlock32Exact(gated, attn_q8, attn_meta, elem, elem >> 5u);
                }
            }
            else if (inv.has_fused_commit_partial && bid == kGrid - 1)
            {
                const auto r = *inv.fused_commit_replay;
                if (r.live_rows < 0 || r.live_rows > 1 || r.prefix_tokens < 0)
                    __builtin_trap();
                const int accepted = inv.fused_commit_accepted_rows ? *inv.fused_commit_accepted_rows : r.live_rows;
                if (accepted < 0 || accepted > r.live_rows)
                    __builtin_trap();
                const int active_commit = (r.live_rows > 0 && accepted > 0) ? 1 : 0;
                const int total = r.prefix_tokens + accepted;
                const int begin = (total >> 2) << 2;
                const int tail = total & 3;
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
                if (active_commit && tid < 128)
                {
                    const int prior_base = (r.prefix_tokens >> 2) << 2;
                    auto rd = [&](int member) __attribute__((always_inline)) -> float {
                        const int tok = begin + member;
                        return (tok < r.prefix_tokens)
                            ? inv.fused_commit_prior_partial[static_cast<std::size_t>(tok - prior_base) * 128u + tid]
                            : inv.fused_commit_raw_keys[static_cast<std::size_t>(tok - r.prefix_tokens) * 128u + tid];
                    };
                    if (tail > 0) v0 = rd(0);
                    if (tail > 1) v1 = rd(1);
                    if (tail > 2) v2 = rd(2);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (active_commit && tid < 128)
                {
                    if (tail > 0) inv.fused_commit_partial_keys[0u * 128u + tid] = v0;
                    if (tail > 1) inv.fused_commit_partial_keys[1u * 128u + tid] = v1;
                    if (tail > 2) inv.fused_commit_partial_keys[2u * 128u + tid] = v2;
                    if (tid == 0 && inv.fused_commit_work_counters.bound())
                    {
                        addWorkCounterChecked1024(
                            inv.fused_commit_work_counters.control, inv.fused_commit_work_counters.words,
                            qwen4exp::QwenSparseWorkCounter::AcceptedPayload,
                            static_cast<std::uint64_t>(tail) * 128u * sizeof(float));
                    }
                }
            }
            gridBarrier1024<false>(
                bar, kGrid, bp,
                (bid < n_heads) || (inv.has_fused_commit_partial && bid == kGrid - 1));
        }
        else
        {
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
        }

        // Cooperatively stage Q8 activations & scales into 6.9 KB LDS (1 coalesced load/thread, ZERO s_dcache_inv!).
        if (tid < (f_blks << 1))
        {
            const uint4 qv = fast_cb::loadG4<false>(
                reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(attn_q8)) + tid);
            lds_aq[tid] = make_int4(
                static_cast<int>(qv.x), static_cast<int>(qv.y),
                static_cast<int>(qv.z), static_cast<int>(qv.w));
        }
        if (tid < f_blks)
            lds_am[tid] = __uint_as_float(fast_cb::loadG32<false>(&fast_cb::uniformPtr(attn_meta)[tid].x));
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

        // Phase 2: 56x1024 Balanced col/CTA LDS-A 1-lane/col S32 Pipe=3 Wo [H, F] (16 waves = 16 K-parts).
        const int H = __builtin_amdgcn_readfirstlane(inv.hidden);
        const std::uint32_t h_u = static_cast<std::uint32_t>(H);
        const int c0 = __builtin_amdgcn_readfirstlane((bid * H) / kGrid);
        const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / kGrid);
        const int nc = c1 - c0;
        const auto up_wo = fast_cb::hoistUniformPlanes(inv.wo.quantised, h_u);
        const auto r_wp = fast_cb::makeSlcBufferRsrc(up_wo.payload);
        const auto r_ws = fast_cb::makeSlcBufferRsrc(up_wo.scales);
        if (lane < nc)
        {
            const std::uint32_t col_u = static_cast<std::uint32_t>(c0 + lane);
            const std::uint32_t pv0 = col_u << 5u;
            const std::uint32_t sv0 = (col_u & ~1u) << 1u;
            const bool odd = (col_u & 1u) != 0u;
            const int b0 = __builtin_amdgcn_readfirstlane(wave * bpp);
            const std::uint32_t wp_step = h_u << 5u;
            const std::uint32_t ws_step = h_u << 1u;
            auto ld = [&](int k, uint4 &w0, uint4 &w1, std::uint16_t &sv) __attribute__((always_inline)) {
                const std::uint32_t bk = static_cast<std::uint32_t>(b0 + k);
                w0 = loadBufL1D4Soff(r_wp, pv0, bk * wp_step);
                w1 = loadBufL1D4Soff(r_wp, pv0 | 16u, bk * wp_step);
                const std::uint32_t s32 = loadBufL1D32Soff(r_ws, sv0, bk * ws_step);
                sv = odd ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
            };
            float acc = 0.0f;
            auto cs = [&](int k, const uint4 &w0, const uint4 &w1, std::uint16_t sv) __attribute__((always_inline)) {
                const int bk = __builtin_amdgcn_readfirstlane(b0 + k);
                const int4 a0 = lds_aq[bk << 1];
                const int4 a1 = lds_aq[(bk << 1) | 1];
                const float asc = lds_am[bk];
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
            if (bpp >= 3)
            {
                uint4 w0A{}, w1A{}, w0B{}, w1B{}, w0C{}, w1C{};
                std::uint16_t sA = 0u, sB = 0u, sC = 0u;
                ld(0, w0A, w1A, sA);
                ld(1, w0B, w1B, sB);
                ld(2, w0C, w1C, sC);
                int k = 0;
#pragma unroll 1
                for (; k + 5 < bpp; k += 3)
                {
                    cs(k + 0, w0A, w1A, sA); ld(k + 3, w0A, w1A, sA);
                    cs(k + 1, w0B, w1B, sB); ld(k + 4, w0B, w1B, sB);
                    cs(k + 2, w0C, w1C, sC); ld(k + 5, w0C, w1C, sC);
                }
                const int rem = bpp - k;
                if (rem == 3)
                {
                    cs(k + 0, w0A, w1A, sA);
                    cs(k + 1, w0B, w1B, sB);
                    cs(k + 2, w0C, w1C, sC);
                }
                else if (rem == 4)
                {
                    cs(k + 0, w0A, w1A, sA); ld(k + 3, w0A, w1A, sA);
                    cs(k + 1, w0B, w1B, sB);
                    cs(k + 2, w0C, w1C, sC);
                    cs(k + 3, w0A, w1A, sA);
                }
                else
                {
                    cs(k + 0, w0A, w1A, sA); ld(k + 3, w0A, w1A, sA);
                    cs(k + 1, w0B, w1B, sB); ld(k + 4, w0B, w1B, sB);
                    cs(k + 2, w0C, w1C, sC);
                    cs(k + 3, w0A, w1A, sA);
                    cs(k + 4, w0B, w1B, sB);
                }
            }
            else if (bpp == 2)
            {
                uint4 w0A{}, w1A{}, w0B{}, w1B{};
                std::uint16_t sA = 0u, sB = 0u;
                ld(0, w0A, w1A, sA);
                ld(1, w0B, w1B, sB);
                cs(0, w0A, w1A, sA);
                cs(1, w0B, w1B, sB);
            }
            else
            {
                for (int k = 0; k < bpp; ++k)
                {
                    uint4 w0A{}, w1A{};
                    std::uint16_t sA = 0u;
                    ld(k, w0A, w1A, sA);
                    cs(k, w0A, w1A, sA);
                }
            }
            lds_fold[wave * 48 + lane] = acc;
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (tid < nc)
        {
            float s = 0.0f;
#pragma unroll
            for (int pi = 0; pi < 16; ++pi)
                s = device_fp32_contract::add(s, lds_fold[pi * 48 + tid]);
            inv.attn_proj_out[c0 + tid] = s;
        }
        if (inv.inline_out_peer_push_enabled)
        {
            auto *lds_pp = reinterpret_cast<std::uint8_t *>(lds_fold);
            if (inline_pp::rocmRetireLastCTA(
                    bar + inline_pp::kRetireCounterWordOffset,
                    reinterpret_cast<std::uint32_t *>(lds_pp + inline_pp::kRetireLdsFlagByteOffset),
                    static_cast<unsigned>(kGrid), tid))
            {
                if (H == 2560)
                {
                    inline_pp::rocmInlinePeerPushP4Small<true, 2560u>(
                        inv.inline_out_peer_push, inv.attn_proj_out, inv.attn_proj_out, lds_pp);
                }
                else
                {
                    inline_pp::rocmInlinePeerPushP4Small<true, 2048u>(
                        inv.inline_out_peer_push, inv.attn_proj_out, inv.attn_proj_out, lds_pp);
                }
            }
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }
#endif // !defined(LLAMINAR_QSA_SKIP_DENSEFA_M1_KERNELS)

} // namespace llaminar2::rocm::grouped_verifier_qsa::detail

/**
 * @file ROCmGroupedVerifier1024Float.cuh
 * @brief Shared 0-ULP 1024-thread (1 CTA/CU = 56 CTAs on MI50) BF16/FP16/FP32 floating
 *        projection and mixed Q8_0/Floating HC prefix primitives for ROCm Grouped MTP
 *        Verifier persistent megakernels (GDN, QSA, HCFFN, HCHead, MTPInputMix).
 *
 * Numerical contract (strictly 0-ULP bit-identical to standalone ROCmFloatingPointGemmKernel /
 * fp32x16_batched_projection_kernel across M = 1..16):
 *   - 4 teams x 256 lanes per 1024-thread CTA (`team = tid >> 8`, `lane256 = tid & 255`),
 *     each team owning 1 output column (`4` cols/CTA x `56` CTAs = `224` columns in flight).
 *   - Exact `k = lane256; k < K; k += 256` ascending accumulation with 2-in-flight `slc`-only
 *     128B/wave64 coalesced weight prefetch and multi-row LDS activation reuse (`<= 4` rows/pass).
 *   - Exact 256-lane binary reduction tree (`128 -> 64` in team-private 256-float LDS slot +
 *     wave64 `__shfl_down(32,16,8,4,2,1)` on GFX9 / wave32 on GFX11).
 *   - When `K == 128`, runs `8 teams x 128 lanes` (lanes `128..255` contribute `0.0f`, so the
 *     reduction tree is bit-for-bit identical while doubling simultaneous columns to `448`!).
 */
#pragma once

#include "kernels/rocm/qwen4exp/ROCmGroupedVerifier1024Dense.cuh"

namespace llaminar2::rocm::grouped_verifier
{
#if defined(__HIPCC__)

    /** @brief Exact self-contained wave64 FP32 sum reduction (0 LDS, 0 barriers, deterministic order). */
    __device__ __forceinline__ float waveReduceSum64Float(float x) noexcept
    {
        x += __shfl_down(x, 32, 64);
        x += __shfl_down(x, 16, 64);
        x += __shfl_down(x, 8, 64);
        x += __shfl_down(x, 4, 64);
        x += __shfl_down(x, 2, 64);
        x += __shfl_down(x, 1, 64);
        return x;
    }

    /** @brief Exact 256-lane reduction matching `ROCmSmallNFP32ProjectionKernels.hip:reduceFloating256`. */
    __device__ __forceinline__ float reduceFloating256Team(
        float value, float *team_scratch, int lane256) noexcept
    {
        team_scratch[lane256] = value;
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (lane256 < 128)
            team_scratch[lane256] += team_scratch[lane256 + 128];
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (lane256 < 64)
            team_scratch[lane256] += team_scratch[lane256 + 64];
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
#if defined(__GFX9__)
        if (lane256 < 64)
        {
            value = team_scratch[lane256];
#pragma unroll
            for (int stride = 32; stride > 0; stride >>= 1)
            {
                const float partner = __shfl_down(value, stride, 64);
                if (lane256 < stride)
                    value += partner;
            }
        }
#else
        if (lane256 < 32)
            team_scratch[lane256] += team_scratch[lane256 + 32];
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (lane256 < 32)
        {
            value = team_scratch[lane256];
#pragma unroll
            for (int stride = 16; stride > 0; stride >>= 1)
            {
                const float partner = __shfl_down(value, stride, 32);
                if (lane256 < stride)
                    value += partner;
            }
        }
#endif
        return value;
    }

    /** @brief Exact 128-lane reduction for K <= 128 (0-ULP identical to 256-lane with zeros in [128..255]). */
    __device__ __forceinline__ float reduceFloating128Team(
        float value, float *team_scratch, int lane128) noexcept
    {
        team_scratch[lane128] = value;
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (lane128 < 64)
            team_scratch[lane128] += team_scratch[lane128 + 64];
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
#if defined(__GFX9__)
        if (lane128 < 64)
        {
            value = team_scratch[lane128];
#pragma unroll
            for (int stride = 32; stride > 0; stride >>= 1)
            {
                const float partner = __shfl_down(value, stride, 64);
                if (lane128 < stride)
                    value += partner;
            }
        }
#else
        if (lane128 < 32)
            team_scratch[lane128] += team_scratch[lane128 + 32];
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (lane128 < 32)
        {
            value = team_scratch[lane128];
#pragma unroll
            for (int stride = 16; stride > 0; stride >>= 1)
            {
                const float partner = __shfl_down(value, stride, 32);
                if (lane128 < stride)
                    value += partner;
            }
        }
#endif
        return value;
    }

    /** @brief Decode + accumulate one Q8_0 (codebook 19) weight block (0-ULP exact, compact inline). */
    __device__ __forceinline__ float evalQ8Block1024(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int block,
        int col,
        const std::int8_t *act_q8,
        float2 act_meta) noexcept
    {
        const std::uint32_t lin = static_cast<std::uint32_t>(block) * static_cast<std::uint32_t>(desc.n) +
                                  static_cast<std::uint32_t>(col);
        const auto *wp = static_cast<const std::uint8_t *>(desc.payload);
        const uint4 w0 = fast_cb::loadG4<true>(wp + (static_cast<std::size_t>(lin) << 5u));
        const uint4 w1 = fast_cb::loadG4<true>(wp + ((static_cast<std::size_t>(lin) << 5u) | 16u));
        const std::uint16_t sv = fast_cb::loadG16<false>(static_cast<const std::uint16_t *>(desc.scales) + lin);
        const int4 a0 = fast_cb::loadActInt4(act_q8);
        const int4 a1 = fast_cb::loadActInt4(act_q8 + 16u);
        int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
        d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
        d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
        d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
        d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
        d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
        d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
        d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
        return device_native_quantised_contract::singleScaleBlock(d, __half2float(__ushort_as_half(sv)), act_meta.x);
    }

    /** @brief Exact 0-ULP width-32 TwoTermQ8 quantization with exact sum32 in meta.y. */
    __device__ __forceinline__ void quantizeTwoTermBlock32Exact(
        float val,
        std::int8_t *down_p,
        float2 *down_p_meta,
        std::int8_t *down_r,
        float2 *down_r_meta,
        std::size_t elem_off,
        std::size_t blk_off) noexcept
    {
        float p_max = fabsf(val);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            p_max = fmaxf(p_max, __shfl_xor(p_max, mask, 32));
        const float p_scale = fastCanonicalQ8Scale(p_max);
        const int p_q = rocm::decode_equivalent::quantizeQ8(val, 1.0f / p_scale);
        {
            const unsigned q0 = static_cast<unsigned>(p_q) & 0xFFu;
            const unsigned q1 = static_cast<unsigned>(__shfl_xor(p_q, 1, 32)) & 0xFFu;
            const unsigned q2 = static_cast<unsigned>(__shfl_xor(p_q, 2, 32)) & 0xFFu;
            const unsigned q3 = static_cast<unsigned>(__shfl_xor(p_q, 3, 32)) & 0xFFu;
            if ((threadIdx.x & 3u) == 0u)
                *reinterpret_cast<unsigned *>(down_p + elem_off) = q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
        }
        int p_sum = p_q;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            p_sum += __shfl_xor(p_sum, mask, 32);
        if ((threadIdx.x & 31u) == 0u)
            down_p_meta[blk_off] = make_float2(p_scale, static_cast<float>(p_sum));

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
        {
            const unsigned q0 = static_cast<unsigned>(r_q) & 0xFFu;
            const unsigned q1 = static_cast<unsigned>(__shfl_xor(r_q, 1, 32)) & 0xFFu;
            const unsigned q2 = static_cast<unsigned>(__shfl_xor(r_q, 2, 32)) & 0xFFu;
            const unsigned q3 = static_cast<unsigned>(__shfl_xor(r_q, 3, 32)) & 0xFFu;
            if ((threadIdx.x & 3u) == 0u)
                *reinterpret_cast<unsigned *>(down_r + elem_off) = q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
        }
        int r_sum = r_q;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            r_sum += __shfl_xor(r_sum, mask, 32);
        if ((threadIdx.x & 31u) == 0u)
            down_r_meta[blk_off] = make_float2(r_scale, static_cast<float>(r_sum));
    }

    /** @brief Unpack 16-bit BF16 or FP16 weight bits into FP32. */
    __device__ __forceinline__ float decodeFloat16WeightBits(std::uint16_t raw, int enc_mode) noexcept
    {
        if (enc_mode == 0)
            return __uint_as_float(static_cast<std::uint32_t>(raw) << 16u); // BF16
        if (enc_mode == 1)
            return __half2float(__ushort_as_half(raw)); // FP16
        return exactHalfWiden(raw); // FP16 RNE
    }

    /**
     * @brief 0-ULP 1024-thread floating weight projection (`C = A @ B^T`) over `[col_begin, col_end)`.
     *
     * Stages up to 2 FP32 activation rows in `lds_buf` (`<= 56 KB`) when they fit, leaving `4 KB`
     * at `lds_buf[0..1023]` for the 4 team reduction scratch slots. Uses pure scalar accumulators
     * (zero local arrays -> zero private memory and zero spills on gfx906 & gfx1100).
     */
    template <int MaxRows = 2, typename StoreFn>
    __device__ __forceinline__ void denseFloatingProjRows1024(
        const void *floating_weights,
        WeightEncoding encoding,
        bool fp16_rne_act,
        int live_rows,
        const int *src_row_map, // nullptr => identity row index `r_base + r`
        int K_in,
        const float *input_fp32,
        int col_begin_in,
        int col_end_in,
        float *lds_buf, // >= 15360 floats (61,440 B)
        StoreFn store_fn) noexcept
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int K = __builtin_amdgcn_readfirstlane(K_in);
        const int col_begin = __builtin_amdgcn_readfirstlane(col_begin_in);
        const int col_end = __builtin_amdgcn_readfirstlane(col_end_in);
        const int live = __builtin_amdgcn_readfirstlane(live_rows);
        if (live <= 0 || col_begin >= col_end)
            return;

        const bool is_fp32 = (__builtin_amdgcn_readfirstlane(static_cast<int>(encoding)) ==
                              static_cast<int>(WeightEncoding::FP32));
        const int enc_mode = __builtin_amdgcn_readfirstlane(
            (encoding == WeightEncoding::FP16) ? (fp16_rne_act ? 2 : 1) : 0);
        const auto *w_raw = fast_cb::uniformPtr(static_cast<const std::uint8_t *>(floating_weights));
        const auto *in_base = fast_cb::uniformPtr(input_fp32);
        const std::uint32_t w_stride_bytes =
            is_fp32 ? (static_cast<std::uint32_t>(K) << 2u) : (static_cast<std::uint32_t>(K) << 1u);

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        // Roofline zero-barrier GFX9 wave64 fast path (`16` cols/CTA in parallel, `uint4` 16B/lane =
        // 1024 B/wave64 coalesced `slc`-only HBM2 loads, up to 4 rows reused per weight fetch, 0 barriers/col!).
        if (__builtin_expect(!fp16_rne_act && (K & 7) == 0, 1))
        {
            const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
            const int lane = tid & 63;
            const int k4 = K >> 2;
            const bool can_stage = (K <= kPrefix1024LdsFloats);
            const int r_step = __builtin_amdgcn_readfirstlane(
                (can_stage && (4 * K <= kPrefix1024LdsFloats)) ? 4 :
                ((can_stage && (2 * K <= kPrefix1024LdsFloats)) ? 2 : 1));
            auto *lds_act4 = reinterpret_cast<float4 *>(lds_buf);

#pragma unroll 1
            for (int r_base = 0; r_base < live; r_base += r_step)
            {
                const int r_cnt = __builtin_amdgcn_readfirstlane(
                    (live - r_base < r_step) ? (live - r_base) : r_step);
                int sr[4];
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    sr[r] = (r < r_cnt) ? __builtin_amdgcn_readfirstlane(src_row_map ? src_row_map[r_base + r] : (r_base + r)) : 0;

                if (can_stage)
                {
#pragma unroll 1
                    for (int r = 0; r < r_cnt; ++r)
                    {
                        const auto *in_r = reinterpret_cast<const float4 *>(
                            in_base + static_cast<std::size_t>(sr[r]) * static_cast<std::size_t>(K));
                        float4 *dst_r = lds_act4 + static_cast<std::size_t>(r) * static_cast<std::size_t>(k4);
                        for (int i = tid; i < k4; i += kThreads1024)
                        {
                            const uint4 u = fast_cb::loadG4<false>(in_r + i);
                            dst_r[i] = make_float4(
                                __uint_as_float(u.x), __uint_as_float(u.y),
                                __uint_as_float(u.z), __uint_as_float(u.w));
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }

                auto loadAct4 = [&](int r_idx, int k4_idx) __attribute__((always_inline)) -> float4 {
                    if (can_stage)
                        return lds_act4[static_cast<std::size_t>(r_idx) * static_cast<std::size_t>(k4) + static_cast<std::size_t>(k4_idx)];
                    const uint4 u = fast_cb::loadG4<false>(
                        in_base + static_cast<std::size_t>(sr[r_idx]) * static_cast<std::size_t>(K) +
                        static_cast<std::size_t>(k4_idx << 2));
                    return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
                };

                if (!is_fp32)
                {
                    const int k8 = K >> 3;
                    const bool is_fp16 = (enc_mode == 1);
                    auto dot8 = [&](const uint4 &wu, float4 a0, float4 a1) __attribute__((always_inline)) -> float {
                        if (!is_fp16)
                        {
                            float s = a0.x * __uint_as_float((wu.x & 0xFFFFu) << 16u);
                            s = fmaf(a0.y, __uint_as_float(wu.x & 0xFFFF0000u), s);
                            s = fmaf(a0.z, __uint_as_float((wu.y & 0xFFFFu) << 16u), s);
                            s = fmaf(a0.w, __uint_as_float(wu.y & 0xFFFF0000u), s);
                            s = fmaf(a1.x, __uint_as_float((wu.z & 0xFFFFu) << 16u), s);
                            s = fmaf(a1.y, __uint_as_float(wu.z & 0xFFFF0000u), s);
                            s = fmaf(a1.z, __uint_as_float((wu.w & 0xFFFFu) << 16u), s);
                            s = fmaf(a1.w, __uint_as_float(wu.w & 0xFFFF0000u), s);
                            return s;
                        }
                        const float2 h0 = __half22float2(*reinterpret_cast<const __half2 *>(&wu.x));
                        const float2 h1 = __half22float2(*reinterpret_cast<const __half2 *>(&wu.y));
                        const float2 h2 = __half22float2(*reinterpret_cast<const __half2 *>(&wu.z));
                        const float2 h3 = __half22float2(*reinterpret_cast<const __half2 *>(&wu.w));
                        float s = a0.x * h0.x;
                        s = fmaf(a0.y, h0.y, s); s = fmaf(a0.z, h1.x, s); s = fmaf(a0.w, h1.y, s);
                        s = fmaf(a1.x, h2.x, s); s = fmaf(a1.y, h2.y, s); s = fmaf(a1.z, h3.x, s); s = fmaf(a1.w, h3.y, s);
                        return s;
                    };

                    if (k8 == 32)
                    {
                        // Half-wave (32 lanes x 16B = 512B = full K=256 BF16 row!) -> 32 cols/CTA in parallel!
                        const int sub = lane >> 5;
                        const int l32 = lane & 31;
#pragma unroll 1
                        for (int col = col_begin + (wave << 1) + sub; col < col_end; col += 32)
                        {
                            const std::uint8_t *col_ptr =
                                w_raw + static_cast<std::uint64_t>(static_cast<std::uint32_t>(col)) *
                                        static_cast<std::uint64_t>(w_stride_bytes);
                            const uint4 wu = fast_cb::loadG4<true>(col_ptr + (static_cast<std::size_t>(l32) << 4u));
                            const int k4_0 = l32 << 1;
#pragma unroll 1
                            for (int r = 0; r < r_cnt; ++r)
                            {
                                float acc = dot8(wu, loadAct4(r, k4_0), loadAct4(r, k4_0 + 1));
                                acc += __shfl_xor(acc, 16, 32);
                                acc += __shfl_xor(acc, 8, 32);
                                acc += __shfl_xor(acc, 4, 32);
                                acc += __shfl_xor(acc, 2, 32);
                                acc += __shfl_xor(acc, 1, 32);
                                if (l32 == 0)
                                    store_fn(r_base + r, col, acc);
                            }
                        }
                    }
                    else
                    {
                        auto runCols64 = [&]<bool IsFP16>() __attribute__((always_inline)) {
                            auto dot8T = [&](const uint4 &wu, float4 a0, float4 a1) __attribute__((always_inline)) -> float {
                                if constexpr (!IsFP16)
                                {
                                    float s = a0.x * __uint_as_float((wu.x & 0xFFFFu) << 16u);
                                    s = fmaf(a0.y, __uint_as_float(wu.x & 0xFFFF0000u), s);
                                    s = fmaf(a0.z, __uint_as_float((wu.y & 0xFFFFu) << 16u), s);
                                    s = fmaf(a0.w, __uint_as_float(wu.y & 0xFFFF0000u), s);
                                    s = fmaf(a1.x, __uint_as_float((wu.z & 0xFFFFu) << 16u), s);
                                    s = fmaf(a1.y, __uint_as_float(wu.z & 0xFFFF0000u), s);
                                    s = fmaf(a1.z, __uint_as_float((wu.w & 0xFFFFu) << 16u), s);
                                    s = fmaf(a1.w, __uint_as_float(wu.w & 0xFFFF0000u), s);
                                    return s;
                                }
                                else
                                {
                                    const float2 h0 = __half22float2(*reinterpret_cast<const __half2 *>(&wu.x));
                                    const float2 h1 = __half22float2(*reinterpret_cast<const __half2 *>(&wu.y));
                                    const float2 h2 = __half22float2(*reinterpret_cast<const __half2 *>(&wu.z));
                                    const float2 h3 = __half22float2(*reinterpret_cast<const __half2 *>(&wu.w));
                                    float s = a0.x * h0.x;
                                    s = fmaf(a0.y, h0.y, s); s = fmaf(a0.z, h1.x, s); s = fmaf(a0.w, h1.y, s);
                                    s = fmaf(a1.x, h2.x, s); s = fmaf(a1.y, h2.y, s); s = fmaf(a1.z, h3.x, s); s = fmaf(a1.w, h3.y, s);
                                    return s;
                                }
                            };
#pragma unroll 1
                            for (int col = col_begin + wave; col < col_end; col += 16)
                            {
                                const std::uint8_t *col_ptr =
                                    w_raw + static_cast<std::uint64_t>(static_cast<std::uint32_t>(col)) *
                                            static_cast<std::uint64_t>(w_stride_bytes);
                                const auto r_w = fast_cb::makeSlcBufferRsrc(col_ptr);
                                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                                if (lane < k8)
                                {
                                    uint4 wu_cur = fast_cb::loadBufSlc4(r_w, static_cast<std::uint32_t>(lane) << 4u);
#pragma unroll 1
                                    for (int j = lane; j < k8; j += 64)
                                    {
                                        uint4 wu_nxt{};
                                        if (j + 64 < k8)
                                            wu_nxt = fast_cb::loadBufSlc4(r_w, static_cast<std::uint32_t>(j + 64) << 4u);
                                        const int k4_0 = j << 1;
                                        acc0 += dot8T(wu_cur, loadAct4(0, k4_0), loadAct4(0, k4_0 + 1));
                                        if (r_cnt > 1) acc1 += dot8T(wu_cur, loadAct4(1, k4_0), loadAct4(1, k4_0 + 1));
                                        if (r_cnt > 2) acc2 += dot8T(wu_cur, loadAct4(2, k4_0), loadAct4(2, k4_0 + 1));
                                        if (r_cnt > 3) acc3 += dot8T(wu_cur, loadAct4(3, k4_0), loadAct4(3, k4_0 + 1));
                                        wu_cur = wu_nxt;
                                    }
                                }
                                const float r0 = waveReduceSum64Float(acc0);
                                if (lane == 0) store_fn(r_base + 0, col, r0);
                                if (r_cnt > 1)
                                {
                                    const float r1 = waveReduceSum64Float(acc1);
                                    if (lane == 0) store_fn(r_base + 1, col, r1);
                                }
                                if (r_cnt > 2)
                                {
                                    const float r2 = waveReduceSum64Float(acc2);
                                    if (lane == 0) store_fn(r_base + 2, col, r2);
                                }
                                if (r_cnt > 3)
                                {
                                    const float r3 = waveReduceSum64Float(acc3);
                                    if (lane == 0) store_fn(r_base + 3, col, r3);
                                }
                            }
                        };
                        if (!is_fp16) runCols64.template operator()<false>();
                        else          runCols64.template operator()<true>();
                    }
                }
                else
                {
#pragma unroll 1
                    for (int col = col_begin + wave; col < col_end; col += 16)
                    {
                        const std::uint8_t *col_ptr =
                            w_raw + static_cast<std::uint64_t>(static_cast<std::uint32_t>(col)) *
                                    static_cast<std::uint64_t>(w_stride_bytes);
                        const auto r_w = fast_cb::makeSlcBufferRsrc(col_ptr);
                        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma unroll 1
                        for (int j = lane; j < k4; j += 64)
                        {
                            const uint4 wu = fast_cb::loadBufSlc4(r_w, static_cast<std::uint32_t>(j) << 4u);
                            const float wx = __uint_as_float(wu.x), wy = __uint_as_float(wu.y);
                            const float wz = __uint_as_float(wu.z), ww = __uint_as_float(wu.w);
                            const float4 a0 = loadAct4(0, j);
                            acc0 = fmaf(a0.w, ww, fmaf(a0.z, wz, fmaf(a0.y, wy, fmaf(a0.x, wx, acc0))));
                            if (r_cnt > 1) { const float4 a1 = loadAct4(1, j); acc1 = fmaf(a1.w, ww, fmaf(a1.z, wz, fmaf(a1.y, wy, fmaf(a1.x, wx, acc1)))); }
                            if (r_cnt > 2) { const float4 a2 = loadAct4(2, j); acc2 = fmaf(a2.w, ww, fmaf(a2.z, wz, fmaf(a2.y, wy, fmaf(a2.x, wx, acc2)))); }
                            if (r_cnt > 3) { const float4 a3 = loadAct4(3, j); acc3 = fmaf(a3.w, ww, fmaf(a3.z, wz, fmaf(a3.y, wy, fmaf(a3.x, wx, acc3)))); }
                        }
                        const float r0 = waveReduceSum64Float(acc0);
                        if (lane == 0) store_fn(r_base + 0, col, r0);
                        if (r_cnt > 1) { const float r1 = waveReduceSum64Float(acc1); if (lane == 0) store_fn(r_base + 1, col, r1); }
                        if (r_cnt > 2) { const float r2 = waveReduceSum64Float(acc2); if (lane == 0) store_fn(r_base + 2, col, r2); }
                        if (r_cnt > 3) { const float r3 = waveReduceSum64Float(acc3); if (lane == 0) store_fn(r_base + 3, col, r3); }
                    }
                }
                if (can_stage)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            return;
        }
#endif

        constexpr int kActCapFloats = kPrefix1024LdsFloats - 1024;
        float *lds_red_all = lds_buf;
        float *lds_act = lds_buf + 1024;
        const bool can_stage_act = (K <= kActCapFloats);
        const int r_step = __builtin_amdgcn_readfirstlane(
            (can_stage_act && (2 * K <= kActCapFloats)) ? 2 : 1);

        const int team = tid >> 8;     // 0..3 (4 cols in parallel)
        const int lane256 = tid & 255; // 0..255
        float *my_red = lds_red_all + team * 256;

#pragma unroll 1
        for (int r_base = 0; r_base < live; r_base += r_step)
        {
            const int r_cnt = __builtin_amdgcn_readfirstlane(
                (live - r_base < r_step) ? (live - r_base) : r_step);
            const int sr0 = __builtin_amdgcn_readfirstlane(src_row_map ? src_row_map[r_base] : r_base);
            const int sr1 = (r_cnt > 1)
                ? __builtin_amdgcn_readfirstlane(src_row_map ? src_row_map[r_base + 1] : (r_base + 1))
                : sr0;

            if (can_stage_act)
            {
                const int k4 = K >> 2;
                const auto *in0 = reinterpret_cast<const float4 *>(
                    in_base + static_cast<std::size_t>(sr0) * static_cast<std::size_t>(K));
                auto *dst0 = reinterpret_cast<float4 *>(lds_act);
                for (int i = tid; i < k4; i += kThreads1024)
                {
                    const uint4 u = fast_cb::loadG4<false>(in0 + i);
                    dst0[i] = make_float4(
                        __uint_as_float(u.x), __uint_as_float(u.y),
                        __uint_as_float(u.z), __uint_as_float(u.w));
                }
                if (r_cnt > 1)
                {
                    const auto *in1 = reinterpret_cast<const float4 *>(
                        in_base + static_cast<std::size_t>(sr1) * static_cast<std::size_t>(K));
                    auto *dst1 = reinterpret_cast<float4 *>(lds_act + static_cast<std::size_t>(K));
                    for (int i = tid; i < k4; i += kThreads1024)
                    {
                        const uint4 u = fast_cb::loadG4<false>(in1 + i);
                        dst1[i] = make_float4(
                            __uint_as_float(u.x), __uint_as_float(u.y),
                            __uint_as_float(u.z), __uint_as_float(u.w));
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }

            auto loadAct = [&](int r_idx, int sr, int k_idx) __attribute__((always_inline)) -> float {
                float v = can_stage_act
                    ? lds_act[r_idx * K + k_idx]
                    : __uint_as_float(fast_cb::loadG32<false>(
                          in_base + static_cast<std::size_t>(sr) * static_cast<std::size_t>(K) +
                          static_cast<std::size_t>(k_idx)));
                if (enc_mode == 2)
                    v = exactHalfWiden(__half_as_ushort(__float2half_rn(v)));
                return v;
            };

#pragma unroll 1
            for (int c_base = col_begin; c_base < col_end; c_base += 4)
            {
                const int col = c_base + team;
                const bool col_valid = (col < col_end);
                float acc0 = 0.0f;
                float acc1 = 0.0f;

                if (col_valid)
                {
                    const std::uint8_t *col_ptr =
                        w_raw + static_cast<std::uint64_t>(static_cast<std::uint32_t>(col)) *
                                static_cast<std::uint64_t>(w_stride_bytes);
#pragma unroll 1
                    for (int k = lane256; k < K; k += 256)
                    {
                        const float wv = is_fp32
                            ? __uint_as_float(fast_cb::loadG32<true>(reinterpret_cast<const float *>(col_ptr) + k))
                            : decodeFloat16WeightBits(
                                  fast_cb::loadG16<true>(reinterpret_cast<const std::uint16_t *>(col_ptr) + k),
                                  enc_mode);
                        acc0 += loadAct(0, sr0, k) * wv;
                        if (r_cnt > 1)
                            acc1 += loadAct(1, sr1, k) * wv;
                    }
                }

                const float red0 = reduceFloating256Team(acc0, my_red, lane256);
                if (col_valid && lane256 == 0)
                    store_fn(r_base, col, red0);
                if (r_cnt > 1)
                {
                    const float red1 = reduceFloating256Team(acc1, my_red, lane256);
                    if (col_valid && lane256 == 0)
                        store_fn(r_base + 1, col, red1);
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
    }

    /** @brief Grid-partitioned 1024-thread floating projection covering all `[0, N)` columns. */
    template <int MaxRows = 2, typename StoreFn>
    __device__ __forceinline__ void denseFloatingProjGrid1024(
        const VerifierMatrixOperand &op,
        int live_rows,
        const float *input_fp32,
        float *lds_buf,
        StoreFn store_fn) noexcept
    {
        const int bid = static_cast<int>(blockIdx.x);
        const int gdim = static_cast<int>(gridDim.x);
        const int N = __builtin_amdgcn_readfirstlane(op.n);
        const int c0 = __builtin_amdgcn_readfirstlane((bid * N) / gdim);
        const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * N) / gdim);
        denseFloatingProjRows1024<2>(
            op.floating_weights, op.encoding, op.fp16_rne_activation,
            live_rows, nullptr, op.k, input_fp32, c0, c1, lds_buf, store_fn);
    }

    /** @brief Grid-partitioned 1024-thread floating projection into a row-major output buffer. */
    __device__ __forceinline__ void denseFloatingProjGrid1024Direct(
        const VerifierMatrixOperand &op,
        int live_rows,
        const float *input_fp32,
        float *lds_buf,
        float *dst,
        int dst_stride) noexcept
    {
        denseFloatingProjGrid1024<2>(op, live_rows, input_fp32, lds_buf, DirectRowMajorStore{dst, dst_stride});
    }

    /**
     * @brief Grid-partitioned 1024-thread projection accepting EITHER NativeQuantised (`Q8_0`)
     *        OR Floating (`BF16`/`FP16`/`FP32`) weights (0B spills across gfx906 & gfx1100).
     */
    template <int MaxRows = 2, typename StoreFn>
    __device__ __forceinline__ void denseMixedProjGrid1024(
        const VerifierMatrixOperand &op,
        int live_rows,
        const float *input_fp32,
        const std::int8_t *input_q8,
        const float2 *input_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        float *lds_buf,
        StoreFn store_fn) noexcept
    {
        if (op.encoding != WeightEncoding::NativeQuantised)
        {
            denseFloatingProjGrid1024<2>(op, live_rows, input_fp32, lds_buf, store_fn);
            return;
        }
        const int bid = static_cast<int>(blockIdx.x);
        const int gdim = static_cast<int>(gridDim.x);
        const int N = __builtin_amdgcn_readfirstlane(op.n);
        const int K = __builtin_amdgcn_readfirstlane(op.k);
        const int c0 = __builtin_amdgcn_readfirstlane((bid * N) / gdim);
        const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * N) / gdim);
        const int my_cols = c1 - c0;
        if (my_cols <= 0)
            return;

        const int raw_r_step = stageMaxRows1024(K);
        if (raw_r_step >= 1)
        {
            const int max_chunk = denseBalancedMaxChunkCols<19>(K, op.k_partitions);
            const int n_sub = (my_cols + max_chunk - 1) / max_chunk;
            const int step = (my_cols + n_sub - 1) / n_sub;
            const auto up = fast_cb::hoistUniformPlanes(op.quantised, static_cast<std::uint32_t>(N));
            auto *lds_raw = reinterpret_cast<std::uint8_t *>(lds_buf);
            auto *lds_fold = reinterpret_cast<float *>(lds_raw + kDense1024FoldOffBytes);
            const int r_step = (raw_r_step < 2) ? raw_r_step : 2;
#pragma unroll 1
            for (int r_base = 0; r_base < live_rows; r_base += r_step)
            {
                const int r_cnt = __builtin_amdgcn_readfirstlane(
                    (live_rows - r_base < r_step) ? (live_rows - r_base) : r_step);
                std::int8_t *lds_q8 = nullptr;
                float2 *lds_meta = nullptr;
                stageActQ8Chunk1024(input_q8, input_meta, r_base, r_cnt, K, lds_raw, lds_q8, lds_meta);
#pragma unroll 1
                for (int sc = c0; sc < c1; sc += step)
                {
                    const int chunk_n = (c1 - sc < step) ? (c1 - sc) : step;
                    denseQuantisedProjStagedChunk1024<19, 2>(
                        up, op.k_partitions, sc, chunk_n, r_base, r_cnt, K,
                        lds_q8, lds_meta, decoder, lds_fold, store_fn);
                    if (sc + step < c1)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            return;
        }

        // Large-K (> 2560) Q8_0 direct path (e.g. HC Down K=4*H when not 16-partitioned)
        const int tid = static_cast<int>(threadIdx.x);
        const int bpr = K >> 5;
        const int kb = (op.k_partitions > 0) ? ((op.k_partitions > bpr) ? bpr : op.k_partitions) : 1;
        const int bpp = (bpr + kb - 1) / kb;
        const int actual_parts = (bpr + bpp - 1) / bpp;
        auto *lds_fold = lds_buf;
#pragma unroll 1
        for (int col = c0; col < c1; ++col)
        {
#pragma unroll 1
            for (int r = 0; r < live_rows; ++r)
            {
                for (int p = tid; p < actual_parts; p += kThreads1024)
                {
                    const int b0 = p * bpp;
                    const int b1 = (b0 + bpp < bpr) ? (b0 + bpp) : bpr;
                    float psum = 0.0f;
                    for (int b = b0; b < b1; ++b)
                    {
                        const std::size_t qoff = static_cast<std::size_t>(r) * static_cast<std::size_t>(K) +
                                                 static_cast<std::size_t>(b) * 32u;
                        const std::size_t moff = static_cast<std::size_t>(r) * static_cast<std::size_t>(bpr) +
                                                 static_cast<std::size_t>(b);
                        psum = device_fp32_contract::add(
                            psum, evalQ8Block1024(op.quantised, b, col, input_q8 + qoff, input_meta[moff]));
                    }
                    lds_fold[p] = psum;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid == 0)
                {
                    float acc = 0.0f;
                    for (int p = 0; p < actual_parts; ++p)
                        acc = device_fp32_contract::add(acc, lds_fold[p]);
                    store_fn(r, col, acc);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }
    }

    /**
     * @brief Complete 1024-thread HyperConnection prefix supporting ANY combination of
     *        `NativeQuantised` (`Q8_0` fast or general) and `Floating` (`BF16`/`FP16`/`FP32`)
     *        `hc_down`, `hc_up`, and `injection` weights, in BOTH `TwoTermQ8` and `FloatingNative`
     *        (`SingleQ8`/`FP32`) modes with 0-ULP serial equivalence.
     */
    template <bool WriteMixedQ8 = true, bool MoEMixedReciprocal = false, bool WriteMixedHalf2 = false>
    __device__ __forceinline__ void runHCPrefix1024Mixed(
        const VerifierHCPrefixArgs &hc,
        const VerifierHCScratch &sc,
        int live,
        bool two_term_up,
        rocm_q8_residual::NativeDecoder &decoder,
        float *lds_buf,
        unsigned grid_size,
        unsigned &barrier_phase) noexcept
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int gdim = static_cast<int>(grid_size);
        const int H = __builtin_amdgcn_readfirstlane(hc.hidden);
        const int R = __builtin_amdgcn_readfirstlane(hc.low_rank);
        const int b_per_h = H >> 5;
        const int blocks_r = R >> 5;
        const bool down_is_quant = (hc.hc_down.encoding == WeightEncoding::NativeQuantised);
        const bool up_is_quant = (hc.hc_up.encoding == WeightEncoding::NativeQuantised);
        const bool inj_is_quant = (hc.injection.encoding == WeightEncoding::NativeQuantised);

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        // Roofline 2-barrier M=1 fast path for Qwen4-35B (H=2048, R=256, 56 CTAs, Q8_0 HC_Down + BF16/FP16 HC_Up):
        // collapses 6 grid barriers + 4-CTA Phase 1 + 1-CTA Phase 3a + read_logits_out roundtrip into 2 barriers
        // while remaining 100% 0-ULP bit-identical to the M=1..16 path!
        const bool fast_m1_inj_ok =
            (hc.injection_out == nullptr || hc.injection.encoding == WeightEncoding::Absent ||
             (inj_is_quant && hc.injection.quantised.codebook_id == 19 &&
              hc.injection.k_partitions == 16 && hc.injection.n == 4 && hc.injection.k == 8192) ||
             (hc.injection.encoding == WeightEncoding::FP32 && hc.injection.n == 4 && hc.injection.k == 8192));
        if (__builtin_expect(
                !WriteMixedHalf2 && live == 1 && H == 2048 && R == 256 && gdim == 56 &&
                down_is_quant && hc.hc_down.quantised.codebook_id == 19 && hc.hc_down.k_partitions == 16 &&
                !up_is_quant && !hc.hc_up.fp16_rne_activation &&
                (hc.hc_up.encoding == WeightEncoding::BF16 || hc.hc_up.encoding == WeightEncoding::FP16) &&
                fast_m1_inj_ok, 1))
        {
            const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
            const int lane = tid & 63;
            const int norm_br = __builtin_amdgcn_readfirstlane(bid / 14);
            const int br_loc = __builtin_amdgcn_readfirstlane(bid - norm_br * 14);
            const bool is_br_owner = (br_loc == 0);
            const std::size_t norm_base = static_cast<std::size_t>(norm_br) * 2048u;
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
                    if (is_br_owner && inj_is_quant)
                    {
                        *reinterpret_cast<unsigned *>(sc.normQ8() + norm_base + static_cast<std::size_t>(tid << 2)) = packed;
                        int sum = (q0 + q1) + (q2 + q3);
                        sum += __shfl_xor(sum, 4, 8);
                        sum += __shfl_xor(sum, 2, 8);
                        sum += __shfl_xor(sum, 1, 8);
                        if ((tid & 7) == 0)
                            sc.normMeta()[(norm_base >> 5) + static_cast<std::size_t>(tid >> 3)] =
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

            // Phase 3: In-CTA /4-SiLU -> 32-lane BF16/FP16 HC_Up + ResidualRead + optional mixed_q8 + hidden Injection
            {
                float *lds_act = lds_buf;                     // 256 floats (1 KB)
                const auto *lds_act4 = reinterpret_cast<const float4 *>(lds_act);
                float *lds_lg = lds_buf + 256;                // 4 * 64 = 256 floats (1 KB)
                float *lds_inj = lds_buf + 512;               // 1024 floats (4 KB)
                if (tid < 256)
                {
                    const float *dp = fast_cb::uniformPtr(sc.hcDownPartials()) + tid;
                    float raw = 0.0f;
#pragma unroll 1
                    for (int pi = 0; pi < 16; ++pi)
                        raw = device_fp32_contract::add(raw, __uint_as_float(fast_cb::loadG32<false>(dp + pi * 256)));
                    if (bid == 0 && hc.raw_down_out) hc.raw_down_out[tid] = raw;
                    const float scaled = raw * 0.25f;
                    const float val = scaled * (1.0f / (1.0f + expf(-scaled)));
                    if (__builtin_expect(!isfinite(val), 0)) __builtin_trap();
                    if (bid == 0 && hc.activated_down_out) hc.activated_down_out[tid] = val;
                    lds_act[tid] = val;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                // 32-aligned channel ranges: CTAs 0..7 own 64 ch (2 Q8 blocks), CTAs 8..55 own 32 ch (1 Q8 block).
                const int ch0 = __builtin_amdgcn_readfirstlane((bid < 8) ? (bid << 6) : (512 + ((bid - 8) << 5)));
                const int n_ch = __builtin_amdgcn_readfirstlane((bid < 8) ? 64 : 32);
                const int total_up = n_ch << 2; // 256 (bid < 8) or 128 (bid >= 8)
                const auto *up_raw = fast_cb::uniformPtr(static_cast<const std::uint8_t *>(hc.hc_up.floating_weights));
                const bool up_is_fp16 = (hc.hc_up.encoding == WeightEncoding::FP16);
                const int sub = lane >> 5;
                const int l32 = lane & 31;
                const float4 a0 = lds_act4[l32 << 1];
                const float4 a1 = lds_act4[(l32 << 1) | 1];
#pragma unroll 1
                for (int idx = (wave << 1) + sub; idx < total_up; idx += 32)
                {
                    const int br = idx / n_ch;
                    const int cloc = idx - br * n_ch;
                    const int col = (br << 11) + ch0 + cloc;
                    const uint4 wu = fast_cb::loadG4<true>(
                        up_raw + (static_cast<std::size_t>(col) << 9u) + (static_cast<std::size_t>(l32) << 4u));
                    float acc;
                    if (!up_is_fp16)
                    {
                        acc = a0.x * __uint_as_float((wu.x & 0xFFFFu) << 16u);
                        acc = fmaf(a0.y, __uint_as_float(wu.x & 0xFFFF0000u), acc);
                        acc = fmaf(a0.z, __uint_as_float((wu.y & 0xFFFFu) << 16u), acc);
                        acc = fmaf(a0.w, __uint_as_float(wu.y & 0xFFFF0000u), acc);
                        acc = fmaf(a1.x, __uint_as_float((wu.z & 0xFFFFu) << 16u), acc);
                        acc = fmaf(a1.y, __uint_as_float(wu.z & 0xFFFF0000u), acc);
                        acc = fmaf(a1.z, __uint_as_float((wu.w & 0xFFFFu) << 16u), acc);
                        acc = fmaf(a1.w, __uint_as_float(wu.w & 0xFFFF0000u), acc);
                    }
                    else
                    {
                        const float2 h0 = __half22float2(*reinterpret_cast<const __half2 *>(&wu.x));
                        const float2 h1 = __half22float2(*reinterpret_cast<const __half2 *>(&wu.y));
                        const float2 h2 = __half22float2(*reinterpret_cast<const __half2 *>(&wu.z));
                        const float2 h3 = __half22float2(*reinterpret_cast<const __half2 *>(&wu.w));
                        acc = a0.x * h0.x;
                        acc = fmaf(a0.y, h0.y, acc); acc = fmaf(a0.z, h1.x, acc); acc = fmaf(a0.w, h1.y, acc);
                        acc = fmaf(a1.x, h2.x, acc); acc = fmaf(a1.y, h2.y, acc); acc = fmaf(a1.z, h3.x, acc); acc = fmaf(a1.w, h3.y, acc);
                    }
                    acc += __shfl_xor(acc, 16, 32);
                    acc += __shfl_xor(acc, 8, 32);
                    acc += __shfl_xor(acc, 4, 32);
                    acc += __shfl_xor(acc, 2, 32);
                    acc += __shfl_xor(acc, 1, 32);
                    if (l32 == 0)
                    {
                        lds_lg[(br << 6) | cloc] = acc;
                        if (hc.read_logits_out != nullptr)
                            hc.read_logits_out[col] = acc;
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < n_ch)
                {
                    const int ch = ch0 + tid;
                    const float *nr = fast_cb::uniformPtr(hc.normalized_out) + ch;
                    float m = 0.0f;
                    m = appendReadBranch0ULP(m, lds_lg[0 * 64 + tid], __uint_as_float(fast_cb::loadG32<false>(nr)));
                    m = appendReadBranch0ULP(m, lds_lg[1 * 64 + tid], __uint_as_float(fast_cb::loadG32<false>(nr + 2048)));
                    m = appendReadBranch0ULP(m, lds_lg[2 * 64 + tid], __uint_as_float(fast_cb::loadG32<false>(nr + 4096)));
                    m = appendReadBranch0ULP(m, lds_lg[3 * 64 + tid], __uint_as_float(fast_cb::loadG32<false>(nr + 6144)));
                    m *= 0.25f;
                    hc.mixed_out[ch] = m;
                    if constexpr (WriteMixedQ8)
                    {
                        quantizeBlock32Exact<MoEMixedReciprocal>(
                            m, sc.mixed_q8, sc.mixed_meta, static_cast<std::size_t>(ch), static_cast<std::size_t>(ch >> 5));
                    }
                }
                // Hide 4-col HC Injection inside CTAs 8..11 (which only did 32 ch vs 64 ch on CTAs 0..7!).
                if (hc.injection.encoding != WeightEncoding::Absent && hc.injection_out != nullptr &&
                    bid >= 8 && bid < 12)
                {
                    const int inj_col = bid - 8;
                    if (inj_is_quant)
                    {
                        if (tid < 256)
                        {
                            lds_inj[tid] = evalQ8Block1024(
                                hc.injection.quantised, tid, inj_col,
                                sc.normQ8() + static_cast<std::size_t>(tid) * 32u,
                                sc.normMeta()[tid]);
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        if (tid < 16)
                        {
                            float psum = 0.0f;
                            const int b0 = tid << 4;
#pragma unroll
                            for (int j = 0; j < 16; ++j)
                                psum = device_fp32_contract::add(psum, lds_inj[b0 + j]);
                            lds_inj[tid] = psum;
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        if (tid == 0)
                        {
                            float acc = 0.0f;
#pragma unroll
                            for (int p = 0; p < 16; ++p)
                                acc = device_fp32_contract::add(acc, lds_inj[p]);
                            hc.injection_out[inj_col] = acc;
                        }
                    }
                    else
                    {
                        floatingProjOneTask1024(hc.injection, 0, inj_col, hc.normalized_out, hc.injection_out, lds_inj, tid);
                    }
                }
            }
            gridBarrier1024<true, true>(sc.bar, grid_size, bp_m1, true);
            barrier_phase = WriteMixedQ8 ? 6u : 5u;
            return;
        }
#endif

        // Phase 1: Optional ResidualWrite + BranchRMSNorm -> normalized_out (FP32) + optional normQ8
        {
            const int total_branches = live * 4;
            const int cols4 = H >> 2;
            const int k_steps = H >> 8;
            float *lds_vals = lds_buf + 256;
            auto *lds_vals4 = reinterpret_cast<float4 *>(lds_vals);
#pragma unroll 1
            for (int task = bid; task < total_branches; task += gdim)
            {
                const int row = task >> 2;
                const int branch = task & 3;
                const std::size_t base = static_cast<std::size_t>(task) * static_cast<std::size_t>(H);
                const float *gain = fast_cb::uniformPtr(hc.norm_gain + static_cast<std::size_t>(branch) * static_cast<std::size_t>(H));
                if (hc.has_previous_write)
                {
                    const float gate = qwen4exp::branch_norm_native::residualGate(hc.prev_write_gates[task]);
                    const float *res = fast_cb::uniformPtr(hc.prev_write_residual + base);
                    const float *blk = fast_cb::uniformPtr(hc.prev_write_block + static_cast<std::size_t>(row) * static_cast<std::size_t>(H));
                    for (int q = tid; q < cols4; q += kThreads1024)
                    {
                        const uint4 rvu = fast_cb::loadG4<false>(res + (q << 2));
                        const uint4 bvu = fast_cb::loadG4<false>(blk + (q << 2));
                        float4 pv;
                        pv.x = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.x), gate, __uint_as_float(bvu.x));
                        pv.y = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.y), gate, __uint_as_float(bvu.y));
                        pv.z = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.z), gate, __uint_as_float(bvu.z));
                        pv.w = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.w), gate, __uint_as_float(bvu.w));
                        reinterpret_cast<float4 *>(hc.trunk_out + base)[q] = pv;
                        lds_vals4[q] = pv;
                    }
                }
                else
                {
                    const float *src = fast_cb::uniformPtr(hc.trunk_out + base);
                    for (int q = tid; q < cols4; q += kThreads1024)
                    {
                        const uint4 svu = fast_cb::loadG4<false>(src + (q << 2));
                        lds_vals4[q] = make_float4(
                            __uint_as_float(svu.x), __uint_as_float(svu.y),
                            __uint_as_float(svu.z), __uint_as_float(svu.w));
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                float partial = 0.0f;
                if (tid < 256)
                {
                    for (int k = 0; k < k_steps; ++k)
                    {
                        const float vk = lds_vals[tid + k * 256];
                        partial = fmaf(vk, vk, partial);
                    }
                }
                (void)qwen4exp::branch_norm_native::squareSum<
                    qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                    partial, lds_buf, static_cast<unsigned>(tid), tid < 256);
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(lds_buf[0], H, hc.hc_eps);
                for (int q = tid; q < cols4; q += kThreads1024)
                {
                    const float4 p4 = lds_vals4[q];
                    const uint4 gu = fast_cb::loadG4<false>(gain + (q << 2));
                    float4 n4;
                    n4.x = qwen4exp::branch_norm_native::normalizedElement(p4.x, inv_rms, __uint_as_float(gu.x));
                    n4.y = qwen4exp::branch_norm_native::normalizedElement(p4.y, inv_rms, __uint_as_float(gu.y));
                    n4.z = qwen4exp::branch_norm_native::normalizedElement(p4.z, inv_rms, __uint_as_float(gu.z));
                    n4.w = qwen4exp::branch_norm_native::normalizedElement(p4.w, inv_rms, __uint_as_float(gu.w));
                    reinterpret_cast<float4 *>(hc.normalized_out + base)[q] = n4;
                    if (down_is_quant || inj_is_quant)
                    {
                        quantizeQuad8LaneExact(
                            n4, sc.normQ8() + base + static_cast<std::size_t>(q << 2),
                            sc.normMeta(),
                            static_cast<std::size_t>(task) * static_cast<std::size_t>(b_per_h) + static_cast<std::size_t>(q >> 3),
                            q & 7);
                    }
                }
                if (task + gdim < total_branches)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            gridBarrier1024<true>(sc.bar, grid_size, barrier_phase, true);
        }

        // Phase 2a: Optional HC Injection [4, 4*H]
        if (hc.injection.encoding != WeightEncoding::Absent && hc.injection_out != nullptr)
        {
            if (inj_is_quant)
            {
                if (hc.injection.quantised.codebook_id == 19)
                {
                    q8Injection1024(hc.injection, live, sc.normQ8(), sc.normMeta(), hc.injection_out, lds_buf, tid);
                }
                else
                {
                    denseMixedProjGrid1024<4>(
                        hc.injection, live, hc.normalized_out, sc.normQ8(), sc.normMeta(),
                        decoder, lds_buf, DirectRowMajorStore{hc.injection_out, 4});
                }
            }
            else
            {
                const int total_tasks = live * 4;
                for (int task = bid; task < total_tasks; task += gdim)
                {
                    const int row = task >> 2;
                    const int col = task & 3;
                    floatingProjOneTask1024(hc.injection, row, col, hc.normalized_out, hc.injection_out, lds_buf, tid);
                }
            }
        }

        // Phase 2b: HC Down [R, 4*H] -> raw_down_dst (or Split-K hcDownPartials for fast Q8_0)
        float *raw_down_dst = hc.raw_down_out ? hc.raw_down_out : sc.hcDownPartials();
        const bool down_used_splitk =
            (down_is_quant && hc.hc_down.quantised.codebook_id == 19 &&
             hc.hc_down.k_partitions == 16 && (H == 2048 || H == 2560) &&
             hc.activated_down_out != nullptr &&
             (16 * R) <= (128 * gdim));
        if (down_used_splitk)
        {
            // All-56-CU Split-K Q8_0 HC_Down: partition all 16*R (part, col) tasks across all CUs
            // (73..92 contiguous columns per CTA x 8 groups of 128 lanes = 8x higher utilization + 100% coalesced!).
            const int bpr = (4 * H) >> 5;
            const int bpp = bpr >> 4; // 16 for H=2048, 20 for H=2560
            const int total_pc = 16 * R;
            int gd_loc = gdim;
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+s"(gd_loc));
#endif
            const int pc0 = __builtin_amdgcn_readfirstlane((bid * total_pc) / gd_loc);
            const int pc1 = __builtin_amdgcn_readfirstlane(((bid + 1) * total_pc) / gd_loc);
            const int pc_cnt = pc1 - pc0;
            const auto up_d = fast_cb::hoistUniformPlanes(hc.hc_down.quantised, static_cast<std::uint32_t>(R));
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            const auto r_wp = fast_cb::makeSlcBufferRsrc(up_d.payload);
            const auto r_ws = fast_cb::makeSlcBufferRsrc(up_d.scales);
#endif
            const int wg = tid >> 7;      // 0..7
            const int pc_loc = tid & 127; // 0..pc_cnt-1
            const bool active = (pc_loc < pc_cnt);
            const int pc = pc0 + (active ? pc_loc : 0);
            const int p_slot = pc / R;
            const int col = pc - p_slot * R;
            const int b_part0 = p_slot * bpp;
            const int grp_blks = (bpp == 16) ? 2 : ((wg < 4) ? 3 : 2);
            const int grp_boff = (bpp == 16) ? (wg << 1) : ((wg < 4) ? (wg * 3) : (12 + (wg - 4) * 2));
            float *partials_dst = sc.hcDownPartials();
#pragma unroll 1
            for (int r = 0; r < live; ++r)
            {
                if (active)
                {
                    const std::size_t r_qoff = static_cast<std::size_t>(r) * static_cast<std::size_t>(4 * H);
                    const std::size_t r_moff = static_cast<std::size_t>(r) * static_cast<std::size_t>(bpr);
#pragma unroll 1
                    for (int j = 0; j < grp_blks; ++j)
                    {
                        const int b = b_part0 + grp_boff + j;
                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * up_d.n + static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                        const uint4 w0 = fast_cb::loadBufSlc4(r_wp, lin << 5u);
                        const uint4 w1 = fast_cb::loadBufSlc4(r_wp, (lin << 5u) | 16u);
                        const std::uint16_t sv = fast_cb::loadBufSlc16(r_ws, lin << 1u);
#else
                        const uint4 w0 = fast_cb::loadG4<true>(up_d.payload + (lin << 5u));
                        const uint4 w1 = fast_cb::loadG4<true>(up_d.payload + ((lin << 5u) | 16u));
                        const std::uint16_t sv = fast_cb::loadG16<false>(static_cast<const std::uint16_t *>(up_d.scales) + lin);
#endif
                        const int4 a0 = fast_cb::loadActInt4(sc.normQ8() + r_qoff + static_cast<std::size_t>(b) * 32u);
                        const int4 a1 = fast_cb::loadActInt4(sc.normQ8() + r_qoff + static_cast<std::size_t>(b) * 32u + 16u);
                        int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
                        d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                        d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                        d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                        d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                        d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                        d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                        d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                        const float ws = __half2float(__ushort_as_half(sv));
                        const float as = sc.normMeta()[r_moff + static_cast<std::size_t>(b)].x;
                        lds_buf[(grp_boff + j) * 128 + pc_loc] =
                            device_native_quantised_contract::singleScaleBlock(d, ws, as);
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < pc_cnt)
                {
                    float part = 0.0f;
#pragma unroll 1
                    for (int bi = 0; bi < bpp; ++bi)
                        part = device_fp32_contract::add(part, lds_buf[bi * 128 + tid]);
                    const int pc_w = pc0 + tid;
                    const int p_w = pc_w / R;
                    const int c_w = pc_w - p_w * R;
                    partials_dst[(static_cast<std::size_t>(r) * 16u + static_cast<std::size_t>(p_w)) *
                                 static_cast<std::size_t>(R) + static_cast<std::size_t>(c_w)] = part;
                }
                if (r + 1 < live)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }
        else
        {
            denseMixedProjGrid1024<4>(
                hc.hc_down, live, hc.normalized_out, sc.normQ8(), sc.normMeta(),
                decoder, lds_buf, DirectRowMajorStore{raw_down_dst, R});
        }
        gridBarrier1024<true>(sc.bar, grid_size, barrier_phase, true);

        // Phase 3a: (Optional Split-K Fold) + /4-SiLU -> activated_down_fp32 (+ TwoTermQ8 / SingleQ8)
        float *act_down_fp32 = hc.activated_down_out ? hc.activated_down_out : sc.hcDownPartials();
        {
            const int total_r_blks = live * blocks_r;
            const int sg = tid >> 5;
            const int wl = tid & 31;
            const float *down_partials = fast_cb::uniformPtr(sc.hcDownPartials());
            for (int b = bid * 32 + sg; b < total_r_blks; b += gdim * 32)
            {
                const std::size_t off = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                float raw = 0.0f;
                if (down_used_splitk)
                {
                    const int row = b / blocks_r;
                    const int col = ((b - row * blocks_r) << 5) + wl;
                    const float *dp = down_partials +
                        static_cast<std::size_t>(row) * 16u * static_cast<std::size_t>(R) + col;
#pragma unroll 1
                    for (int p = 0; p < 16; ++p)
                        raw = device_fp32_contract::add(raw, __uint_as_float(fast_cb::loadG32<false>(
                            dp + static_cast<std::size_t>(p) * static_cast<std::size_t>(R))));
                    if (hc.raw_down_out)
                        hc.raw_down_out[off] = raw;
                }
                else
                {
                    raw = raw_down_dst[off];
                }
                const float scaled = raw * 0.25f;
                const float val = scaled * (1.0f / (1.0f + expf(-scaled)));
                if (__builtin_expect(!isfinite(val), 0))
                    __builtin_trap();
                act_down_fp32[off] = val;
                if (up_is_quant)
                {
                    if (two_term_up)
                        quantizeTwoTermBlock32Exact(val, sc.downP(), sc.downPMeta(), sc.downR(), sc.downRMeta(), off, static_cast<std::size_t>(b));
                    else
                        quantizeBlock32Exact<false>(val, sc.downP(), sc.downPMeta(), off, static_cast<std::size_t>(b));
                }
            }
            gridBarrier1024<true>(sc.bar, grid_size, barrier_phase, true);
        }

        // Phase 3b: HC Up [4*H, R] -> read_logits_out
        if (!up_is_quant)
        {
            denseFloatingProjGrid1024Direct(
                hc.hc_up, live, act_down_fp32, lds_buf, hc.read_logits_out, 4 * H);
        }
        else if (two_term_up)
        {
            // TwoTermQ8 quantised hc_up -> read_logits_out
            const int N4 = 4 * H;
            const int c0 = __builtin_amdgcn_readfirstlane((bid * N4) / gdim);
            const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * N4) / gdim);
            for (int col = c0 + tid; col < c1; col += kThreads1024)
            {
                for (int r = 0; r < live; ++r)
                {
                    float sp = 0.0f, sr = 0.0f;
                    const std::size_t row_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(R);
                    const std::size_t row_boff = static_cast<std::size_t>(r) * static_cast<std::size_t>(blocks_r);
                    for (int b = 0; b < blocks_r; ++b)
                    {
                        sp = device_fp32_contract::add(
                            sp, evalQ8Block1024(hc.hc_up.quantised, b, col,
                                                sc.downP() + row_off + static_cast<std::size_t>(b) * 32u,
                                                sc.downPMeta()[row_boff + static_cast<std::size_t>(b)]));
                        sr = device_fp32_contract::add(
                            sr, evalQ8Block1024(hc.hc_up.quantised, b, col,
                                                sc.downR() + row_off + static_cast<std::size_t>(b) * 32u,
                                                sc.downRMeta()[row_boff + static_cast<std::size_t>(b)]));
                    }
                    hc.read_logits_out[static_cast<std::size_t>(r) * static_cast<std::size_t>(N4) + static_cast<std::size_t>(col)] =
                        device_fp32_contract::add(sp, sr);
                }
            }
        }
        else
        {
            denseMixedProjGrid1024<4>(
                hc.hc_up, live, act_down_fp32, sc.downP(), sc.downPMeta(),
                decoder, lds_buf, DirectRowMajorStore{hc.read_logits_out, 4 * H});
        }
        gridBarrier1024<true>(sc.bar, grid_size, barrier_phase, true);

        // Phase 3c: ResidualRead -> mixed_out (+ optional mixed_q8 / mixedHalf2)
        {
            const int total_out = live * H;
            for (int idx = bid * kThreads1024 + tid; idx < total_out; idx += gdim * kThreads1024)
            {
                const int row = idx / H;
                const int ch = idx - row * H;
                const std::size_t row4 = static_cast<std::size_t>(row) * static_cast<std::size_t>(4 * H);
                float mixed = 0.0f;
                for (int br = 0; br < 4; ++br)
                {
                    const std::size_t off = row4 + static_cast<std::size_t>(br * H + ch);
                    mixed = appendReadBranch0ULP(mixed, hc.read_logits_out[off], hc.normalized_out[off]);
                }
                mixed *= 0.25f;
                hc.mixed_out[idx] = mixed;
                if constexpr (WriteMixedHalf2)
                    reinterpret_cast<__half *>(sc.mixedHalf2())[idx] = __float2half_rn(mixed);
            }
            if constexpr (WriteMixedQ8)
            {
                gridBarrier1024<true>(sc.bar, grid_size, barrier_phase, true);
                const int total_blks = live * b_per_h;
                const int sg = tid >> 5;
                const int wl = tid & 31;
                for (int b = bid * 32 + sg; b < total_blks; b += gdim * 32)
                {
                    const std::size_t elem = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                    const float v = __uint_as_float(fast_cb::loadG32<false>(hc.mixed_out + elem));
                    quantizeBlock32Exact<MoEMixedReciprocal>(v, sc.mixed_q8, sc.mixed_meta, elem, static_cast<std::size_t>(b));
                }
            }
            gridBarrier1024<true>(sc.bar, grid_size, barrier_phase, true);
        }
    }

    /**
     * @brief 0-ULP 1024-thread fused Floating Gate + Up + SwiGLU projection over `[col_begin, col_end)`.
     *
     * Matches standalone BF16/FP16/FP32 Gate + Up + `swigluValue` bit-for-bit across M = 1..16
     * while reading LDS-cached FP32 input activations ONCE for both Gate and Up weights.
     */
    template <int MaxRows = 2, typename EmitFn>
    __device__ __forceinline__ void denseFloatingGateUpSwiGLU1024(
        const void *gate_weights,
        const void *up_weights,
        WeightEncoding encoding,
        int live_rows,
        const int *src_row_map, // nullptr => identity `r_base + r`
        int K_in,
        const float *input_fp32,
        int col_begin_in,
        int col_end_in,
        float *lds_buf, // >= 15360 floats (61,440 B)
        EmitFn emit_fn) noexcept
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int K = __builtin_amdgcn_readfirstlane(K_in);
        const int col_begin = __builtin_amdgcn_readfirstlane(col_begin_in);
        const int col_end = __builtin_amdgcn_readfirstlane(col_end_in);
        const int live = __builtin_amdgcn_readfirstlane(live_rows);
        if (live <= 0 || col_begin >= col_end)
            return;

        const bool is_fp32 = (__builtin_amdgcn_readfirstlane(static_cast<int>(encoding)) ==
                              static_cast<int>(WeightEncoding::FP32));
        const int enc_mode = __builtin_amdgcn_readfirstlane(
            (encoding == WeightEncoding::FP16) ? 1 : 0);
        const auto *wg_raw = fast_cb::uniformPtr(static_cast<const std::uint8_t *>(gate_weights));
        const auto *wu_raw = fast_cb::uniformPtr(static_cast<const std::uint8_t *>(up_weights));
        const auto *in_base = fast_cb::uniformPtr(input_fp32);
        const std::uint32_t w_stride_bytes =
            is_fp32 ? (static_cast<std::uint32_t>(K) << 2u) : (static_cast<std::uint32_t>(K) << 1u);

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        if (__builtin_expect(!is_fp32 && (K & 7) == 0, 1))
        {
            const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
            const int lane = tid & 63;
            const int k4 = K >> 2;
            const int k8 = K >> 3;
            const bool is_fp16 = (enc_mode == 1);
            const bool can_stage = (K <= kPrefix1024LdsFloats);
            const int r_step = __builtin_amdgcn_readfirstlane(
                (can_stage && (2 * K <= kPrefix1024LdsFloats)) ? 2 : 1);
            auto *lds_act4 = reinterpret_cast<float4 *>(lds_buf);
            auto dot8 = [&](const uint4 &wu, float4 a0, float4 a1) __attribute__((always_inline)) -> float {
                if (!is_fp16)
                {
                    float s = a0.x * __uint_as_float((wu.x & 0xFFFFu) << 16u);
                    s = fmaf(a0.y, __uint_as_float(wu.x & 0xFFFF0000u), s);
                    s = fmaf(a0.z, __uint_as_float((wu.y & 0xFFFFu) << 16u), s);
                    s = fmaf(a0.w, __uint_as_float(wu.y & 0xFFFF0000u), s);
                    s = fmaf(a1.x, __uint_as_float((wu.z & 0xFFFFu) << 16u), s);
                    s = fmaf(a1.y, __uint_as_float(wu.z & 0xFFFF0000u), s);
                    s = fmaf(a1.z, __uint_as_float((wu.w & 0xFFFFu) << 16u), s);
                    s = fmaf(a1.w, __uint_as_float(wu.w & 0xFFFF0000u), s);
                    return s;
                }
                const float2 h0 = __half22float2(*reinterpret_cast<const __half2 *>(&wu.x));
                const float2 h1 = __half22float2(*reinterpret_cast<const __half2 *>(&wu.y));
                const float2 h2 = __half22float2(*reinterpret_cast<const __half2 *>(&wu.z));
                const float2 h3 = __half22float2(*reinterpret_cast<const __half2 *>(&wu.w));
                float s = a0.x * h0.x;
                s = fmaf(a0.y, h0.y, s); s = fmaf(a0.z, h1.x, s); s = fmaf(a0.w, h1.y, s);
                s = fmaf(a1.x, h2.x, s); s = fmaf(a1.y, h2.y, s); s = fmaf(a1.z, h3.x, s); s = fmaf(a1.w, h3.y, s);
                return s;
            };
#pragma unroll 1
            for (int r_base = 0; r_base < live; r_base += r_step)
            {
                const int r_cnt = __builtin_amdgcn_readfirstlane(
                    (live - r_base < r_step) ? (live - r_base) : r_step);
                const int sr0 = __builtin_amdgcn_readfirstlane(src_row_map ? src_row_map[r_base] : r_base);
                const int sr1 = (r_cnt > 1)
                    ? __builtin_amdgcn_readfirstlane(src_row_map ? src_row_map[r_base + 1] : (r_base + 1)) : sr0;
                if (can_stage)
                {
                    const auto *in0 = reinterpret_cast<const float4 *>(in_base + static_cast<std::size_t>(sr0) * static_cast<std::size_t>(K));
                    for (int i = tid; i < k4; i += kThreads1024)
                    {
                        const uint4 u = fast_cb::loadG4<false>(in0 + i);
                        lds_act4[i] = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
                    }
                    if (r_cnt > 1)
                    {
                        const auto *in1 = reinterpret_cast<const float4 *>(in_base + static_cast<std::size_t>(sr1) * static_cast<std::size_t>(K));
                        for (int i = tid; i < k4; i += kThreads1024)
                        {
                            const uint4 u = fast_cb::loadG4<false>(in1 + i);
                            lds_act4[static_cast<std::size_t>(k4) + i] = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
                auto loadAct4 = [&](int r_idx, int sr, int k4_idx) __attribute__((always_inline)) -> float4 {
                    if (can_stage)
                        return lds_act4[static_cast<std::size_t>(r_idx) * static_cast<std::size_t>(k4) + static_cast<std::size_t>(k4_idx)];
                    const uint4 u = fast_cb::loadG4<false>(
                        in_base + static_cast<std::size_t>(sr) * static_cast<std::size_t>(K) + static_cast<std::size_t>(k4_idx << 2));
                    return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
                };
#pragma unroll 1
                for (int col = col_begin + wave; col < col_end; col += 16)
                {
                    const std::uint64_t coff = static_cast<std::uint64_t>(static_cast<std::uint32_t>(col)) *
                                               static_cast<std::uint64_t>(w_stride_bytes);
                    const auto rg_r = fast_cb::makeSlcBufferRsrc(wg_raw + coff);
                    const auto ru_r = fast_cb::makeSlcBufferRsrc(wu_raw + coff);
                    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
#pragma unroll 1
                    for (int j = lane; j < k8; j += 64)
                    {
                        const uint4 wg = fast_cb::loadBufSlc4(rg_r, static_cast<std::uint32_t>(j) << 4u);
                        const uint4 wu = fast_cb::loadBufSlc4(ru_r, static_cast<std::uint32_t>(j) << 4u);
                        const int k4_0 = j << 1;
                        const float4 a00 = loadAct4(0, sr0, k4_0), a01 = loadAct4(0, sr0, k4_0 + 1);
                        ag0 += dot8(wg, a00, a01);
                        au0 += dot8(wu, a00, a01);
                        if (r_cnt > 1)
                        {
                            const float4 a10 = loadAct4(1, sr1, k4_0), a11 = loadAct4(1, sr1, k4_0 + 1);
                            ag1 += dot8(wg, a10, a11);
                            au1 += dot8(wu, a10, a11);
                        }
                    }
                    const float rg0 = waveReduceSum64Float(ag0);
                    const float ru0 = waveReduceSum64Float(au0);
                    if (lane == 0) emit_fn(r_base, col, rg0, ru0);
                    if (r_cnt > 1)
                    {
                        const float rg1 = waveReduceSum64Float(ag1);
                        const float ru1 = waveReduceSum64Float(au1);
                        if (lane == 0) emit_fn(r_base + 1, col, rg1, ru1);
                    }
                }
                if (can_stage)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            return;
        }
#endif

        constexpr int kActCapFloats = kPrefix1024LdsFloats - 1024;
        float *lds_red_all = lds_buf;
        float *lds_act = lds_buf + 1024;
        const bool can_stage_act = (K <= kActCapFloats);
        const int r_step = __builtin_amdgcn_readfirstlane(
            (can_stage_act && (2 * K <= kActCapFloats)) ? 2 : 1);

        const int team = tid >> 8;     // 0..3 (4 cols in parallel)
        const int lane256 = tid & 255; // 0..255
        float *my_red = lds_red_all + team * 256;

#pragma unroll 1
        for (int r_base = 0; r_base < live; r_base += r_step)
        {
            const int r_cnt = __builtin_amdgcn_readfirstlane(
                (live - r_base < r_step) ? (live - r_base) : r_step);
            const int sr0 = __builtin_amdgcn_readfirstlane(src_row_map ? src_row_map[r_base] : r_base);
            const int sr1 = (r_cnt > 1)
                ? __builtin_amdgcn_readfirstlane(src_row_map ? src_row_map[r_base + 1] : (r_base + 1))
                : sr0;

            if (can_stage_act)
            {
                const int k4 = K >> 2;
                const auto *in0 = reinterpret_cast<const float4 *>(
                    in_base + static_cast<std::size_t>(sr0) * static_cast<std::size_t>(K));
                auto *dst0 = reinterpret_cast<float4 *>(lds_act);
                for (int i = tid; i < k4; i += kThreads1024)
                {
                    const uint4 u = fast_cb::loadG4<false>(in0 + i);
                    dst0[i] = make_float4(
                        __uint_as_float(u.x), __uint_as_float(u.y),
                        __uint_as_float(u.z), __uint_as_float(u.w));
                }
                if (r_cnt > 1)
                {
                    const auto *in1 = reinterpret_cast<const float4 *>(
                        in_base + static_cast<std::size_t>(sr1) * static_cast<std::size_t>(K));
                    auto *dst1 = reinterpret_cast<float4 *>(lds_act + static_cast<std::size_t>(K));
                    for (int i = tid; i < k4; i += kThreads1024)
                    {
                        const uint4 u = fast_cb::loadG4<false>(in1 + i);
                        dst1[i] = make_float4(
                            __uint_as_float(u.x), __uint_as_float(u.y),
                            __uint_as_float(u.z), __uint_as_float(u.w));
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }

            auto loadAct = [&](int r_idx, int sr, int k_idx) __attribute__((always_inline)) -> float {
                return can_stage_act
                    ? lds_act[r_idx * K + k_idx]
                    : __uint_as_float(fast_cb::loadG32<false>(
                          in_base + static_cast<std::size_t>(sr) * static_cast<std::size_t>(K) +
                          static_cast<std::size_t>(k_idx)));
            };

#pragma unroll 1
            for (int c_base = col_begin; c_base < col_end; c_base += 4)
            {
                const int col = c_base + team;
                const bool cvalid = (col < col_end);
                float ag0 = 0.0f, ag1 = 0.0f;
                float au0 = 0.0f, au1 = 0.0f;
                if (cvalid)
                {
                    const std::uint64_t col_off =
                        static_cast<std::uint64_t>(static_cast<std::uint32_t>(col)) *
                        static_cast<std::uint64_t>(w_stride_bytes);
                    const std::uint8_t *pg = wg_raw + col_off;
                    const std::uint8_t *pu = wu_raw + col_off;
                    auto loadW = [&](const std::uint8_t *p, int k_idx) __attribute__((always_inline)) -> float {
                        if (is_fp32)
                            return __uint_as_float(fast_cb::loadG32<true>(reinterpret_cast<const float *>(p) + k_idx));
                        return decodeFloat16WeightBits(
                            fast_cb::loadG16<true>(reinterpret_cast<const std::uint16_t *>(p) + k_idx), enc_mode);
                    };
#pragma unroll 1
                    for (int k = lane256; k < K; k += 256)
                    {
                        const float wg = loadW(pg, k);
                        const float wu = loadW(pu, k);
                        const float a0 = loadAct(0, sr0, k);
                        ag0 += a0 * wg;
                        au0 += a0 * wu;
                        if (r_cnt > 1)
                        {
                            const float a1 = loadAct(1, sr1, k);
                            ag1 += a1 * wg;
                            au1 += a1 * wu;
                        }
                    }
                }
                const float rg0 = reduceFloating256Team(ag0, my_red, lane256);
                const float ru0 = reduceFloating256Team(au0, my_red, lane256);
                if (cvalid && lane256 == 0)
                    emit_fn(r_base, col, rg0, ru0);
                if (r_cnt > 1)
                {
                    const float rg1 = reduceFloating256Team(ag1, my_red, lane256);
                    const float ru1 = reduceFloating256Team(au1, my_red, lane256);
                    if (cvalid && lane256 == 0)
                        emit_fn(r_base + 1, col, rg1, ru1);
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
    }

#endif // defined(__HIPCC__)
} // namespace llaminar2::rocm::grouped_verifier

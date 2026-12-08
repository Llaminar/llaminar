/**
 * @file ROCmGroupedVerifier1024Prefix.cuh
 * @brief High-efficiency 1024-thread (1 CTA/CU = 60 CTAs on MI50, 64 KB LDS) persistent
 *        cooperative barrier and exact 0-ULP HyperConnection prefix (Phases 1..3) shared
 *        across ROCm Grouped MTP Verifier megakernels (HCFFN, GDN, QSA) for M = 1..16 live rows.
 *
 * Key silicon advantages over 256-thread (180/240-CTA) persistent grids on gfx906 (MI50):
 *   - 60-CTA `gridBarrier1024` cuts L2 barrier atomic contention 3-4x (1 atomic/CU, NO s_dcache_inv).
 *   - Phase 1 (`P1_Norm`): single-pass 640-quad vectorized BranchRMSNorm + normQ8 (0 loop for H=2560).
 *   - Phase 2 (`P2ab_HCDown`): 16 waves own all 16 K-partitions in parallel across 5..6 complete
 *     output columns/CTA, writing `raw_down` directly with ZERO global `partials` buffer, ZERO
 *     `P2c` phase, and ZERO `P2c` grid barrier, while hiding `P2a_Injection` on 40 light 5-col CTAs.
 *   - Phase 3 (`P3_HCUp + ResidualRead`): in-CTA `/4-SiLU + TwoTermQ8` directly from L2-hot
 *     `raw_down` into 5.7 KB LDS, followed by 100% CU-balanced 42..43 ch/CTA `slc`-only L1-shared
 *     HC_Up + ResidualRead -> `mixed_out` (with optional global `mixed_q8` emission).
 */
#pragma once

#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierCommon.cuh"

namespace llaminar2::rocm::grouped_verifier
{
    inline constexpr int kThreads1024 = 1024;
    inline constexpr int kPrefix1024LdsFloats = 15360; // 61,440 B <= 64 KB LDS (1 CTA/CU)

#if defined(__HIPCC__)

    /** @brief Lean 60-CTA cooperative generation-counter grid barrier (1024-thread CTAs, optional K$ inv). */
    template <bool InvScalarCache = false, bool TightPoll = false>
    __device__ __forceinline__ void gridBarrier1024(
        std::uint32_t *bar, unsigned grid_size, unsigned &phase, bool drain_vm = true) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        static constexpr unsigned kStride = 65536u;
        static constexpr unsigned kMask = kStride - 1u;
        const unsigned members = __builtin_amdgcn_readfirstlane(grid_size);
        if (members <= 1u)
        {
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            ++phase;
            return;
        }
        const unsigned slot = __builtin_amdgcn_readfirstlane(phase & (kMaxBarrierPhases - 1u));
        const unsigned bid0 = __builtin_amdgcn_readfirstlane(blockIdx.x);
        auto *counter = bar + slot * kBarrierWordsPerPhase;
#if defined(__GFX9__)
        if (drain_vm)
            __asm__ volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
        else
            __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (__builtin_amdgcn_readfirstlane(threadIdx.x) < 64u)
        {
            const unsigned inc = (bid0 == 0u) ? (kStride - members + 1u) : 1u;
            unsigned old = inc;
            __asm__ volatile("s_atomic_add %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
                             : "+s"(old) : "s"(counter) : "memory");
            const unsigned before = old & ~kMask;
            if (((old + inc) & ~kMask) == before)
            {
                while (true)
                {
                    unsigned cur = 0u;
                    __asm__ volatile("s_load_dword %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
                                     : "=s"(cur) : "s"(counter) : "memory");
                    if ((cur & ~kMask) != before)
                        break;
                    if constexpr (!TightPoll)
                        __builtin_amdgcn_s_sleep(1);
                }
            }
            if constexpr (InvScalarCache)
                __asm__ volatile("buffer_wbinvl1_vol\n\ts_dcache_inv\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
            else
                __asm__ volatile("buffer_wbinvl1_vol" ::: "memory");
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
#else
        (void)drain_vm;
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __syncthreads();
        if (threadIdx.x == 0u)
        {
            const unsigned inc = (bid0 == 0u) ? (kStride - members + 1u) : 1u;
            const unsigned old = __hip_atomic_fetch_add(counter, inc, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            const unsigned before = old & ~kMask;
            while ((__hip_atomic_load(counter, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) & ~kMask) == before)
                __builtin_amdgcn_s_sleep(1);
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        }
        __syncthreads();
#endif
        ++phase;
#else
        (void)bar; (void)grid_size; (void)phase; (void)drain_vm;
#endif
    }

    /** @brief Exact 256-lane floating reduction inside a 1024-thread CTA (all 1024 lanes reach joins). */
    __device__ __forceinline__ float reduceHalfTree256In1024(float partial, float *lds_red, int tid) noexcept
    {
        if (tid < 256)
            lds_red[tid] = partial;
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        for (int stride = 128; stride > 0; stride >>= 1)
        {
            if (tid < stride)
                lds_red[tid] += lds_red[tid + stride];
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
        return lds_red[0];
    }

    /** @brief Exact 0-ULP 256-lane floating injection/projection task executed inside a 1024-thread CTA. */
    __device__ __forceinline__ void floatingProjOneTask1024(
        const VerifierMatrixOperand &op,
        int row,
        int col,
        const float *input,
        float *output,
        float *lds_red,
        int tid) noexcept
    {
        const int K = __builtin_amdgcn_readfirstlane(op.k);
        const int N = __builtin_amdgcn_readfirstlane(op.n);
        const float *x = fast_cb::uniformPtr(input + static_cast<std::size_t>(row) * static_cast<std::size_t>(K));
        float value = 0.0f;
        if (op.encoding == WeightEncoding::FP32)
        {
            const float *w = fast_cb::uniformPtr(
                static_cast<const float *>(op.floating_weights) +
                static_cast<std::size_t>(col) * static_cast<std::size_t>(K));
            value = floating_projection_native::row<8>(
                x, w, K, lds_red, static_cast<unsigned>(tid), tid < 256);
        }
        else if (op.encoding == WeightEncoding::FP16 && op.fp16_rne_activation)
        {
            const std::uint16_t *w = fast_cb::uniformPtr(
                static_cast<const std::uint16_t *>(op.floating_weights) +
                static_cast<std::size_t>(col) * static_cast<std::size_t>(K));
            float partial = 0.0f;
            if (tid < 256)
            {
                for (int idx = tid; idx < K; idx += 256)
                {
                    const std::uint16_t hx = __half_as_ushort(__float2half_rn(x[idx]));
                    partial += exactHalfWiden(hx) * exactHalfWiden(fast_cb::loadG16<false>(w + idx));
                }
            }
            value = reduceHalfTree256In1024(partial, lds_red, tid);
        }
        else if (op.encoding == WeightEncoding::FP16)
        {
            const std::uint16_t *w = fast_cb::uniformPtr(
                static_cast<const std::uint16_t *>(op.floating_weights) +
                static_cast<std::size_t>(col) * static_cast<std::size_t>(K));
            float partial = 0.0f;
            if (tid < 256)
            {
                for (int idx = tid; idx < K; idx += 256)
                    partial += x[idx] * __half2float(__ushort_as_half(fast_cb::loadG16<false>(w + idx)));
            }
            value = reduceHalfTree256In1024(partial, lds_red, tid);
        }
        else if (op.encoding == WeightEncoding::BF16)
        {
            const std::uint16_t *w = fast_cb::uniformPtr(
                static_cast<const std::uint16_t *>(op.floating_weights) +
                static_cast<std::size_t>(col) * static_cast<std::size_t>(K));
            float partial = 0.0f;
            if (tid < 256)
            {
                for (int idx = tid; idx < K; idx += 256)
                    partial += x[idx] * __uint_as_float(static_cast<std::uint32_t>(fast_cb::loadG16<false>(w + idx)) << 16u);
            }
            value = reduceHalfTree256In1024(partial, lds_red, tid);
        }
        if (tid == 0)
            output[static_cast<std::size_t>(row) * static_cast<std::size_t>(N) + static_cast<std::size_t>(col)] = value;
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
    }

    /** @brief Exact 0-ULP Q8_0 injection fallback inside a 1024-thread CTA (N = 4, K = 4H). */
    __device__ __forceinline__ void q8Injection1024(
        const VerifierMatrixOperand &op,
        int live,
        const std::int8_t *norm_q8,
        const float2 *norm_meta,
        float *out,
        float *lds_red,
        int tid) noexcept
    {
        const int K = __builtin_amdgcn_readfirstlane(op.k);
        const int N = __builtin_amdgcn_readfirstlane(op.n);
        const int blocks = K >> 5;
        const int kb = (op.k_partitions > 0) ? ((op.k_partitions > blocks) ? blocks : op.k_partitions) : 1;
        const int stride = (blocks + kb - 1) / kb;
        const int actual_parts = (blocks + stride - 1) / stride;
        const auto up = fast_cb::hoistUniformPlanes(op.quantised, static_cast<std::uint32_t>(N));
        const int total_tasks = live * N;
        const int p = tid >> 6;     // 0..15
        const int lane = tid & 63;  // 0..63
        for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
        {
            const int row = task / N;
            const int col = task - row * N;
            float psum = 0.0f;
            if (p < actual_parts && lane == 0)
            {
                const int b0 = p * stride;
                const int b1 = (b0 + stride < blocks) ? (b0 + stride) : blocks;
                for (int b = b0; b < b1; ++b)
                {
                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                    const uint4 w0 = fast_cb::loadG4<false>(up.payload + static_cast<std::size_t>(lin) * 32u);
                    const uint4 w1 = fast_cb::loadG4<false>(up.payload + static_cast<std::size_t>(lin) * 32u + 16u);
                    const float ws = __half2float(__ushort_as_half(
                        fast_cb::loadG16<false>(static_cast<const std::uint16_t *>(up.scales) + lin)));
                    const std::size_t qoff = static_cast<std::size_t>(row) * static_cast<std::size_t>(K) +
                                             static_cast<std::size_t>(b) * 32u;
                    const int4 a0 = fast_cb::loadActInt4(norm_q8 + qoff);
                    const int4 a1 = fast_cb::loadActInt4(norm_q8 + qoff + 16u);
                    int d = 0;
                    d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), d);
                    d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                    d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                    d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                    d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                    d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                    d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                    d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                    const float as = norm_meta[static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks) + b].x;
                    psum = device_fp32_contract::add(
                        psum, device_native_quantised_contract::singleScaleBlock(d, ws, as));
                }
                lds_red[p] = psum;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid == 0)
            {
                float tot = 0.0f;
                for (int pi = 0; pi < actual_parts; ++pi)
                    tot = device_fp32_contract::add(tot, lds_red[pi]);
                out[static_cast<std::size_t>(row) * static_cast<std::size_t>(N) + static_cast<std::size_t>(col)] = tot;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
    }

    template <int XorMask>
    __device__ __forceinline__ int swizzleXorInt1024(int v) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        return static_cast<int>(__hip_ds_swizzle_N<(XorMask << 10) | 0x1F>(static_cast<unsigned>(v)));
#else
        return __shfl_xor(v, XorMask, 32);
#endif
    }

    template <int XorMask>
    __device__ __forceinline__ float swizzleXorFloat1024(float v) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        return __uint_as_float(__hip_ds_swizzle_N<(XorMask << 10) | 0x1F>(__float_as_uint(v)));
#else
        return __shfl_xor(v, XorMask, 32);
#endif
    }

    /** @brief Exact 0-ULP width-32 TwoTermQ8 quantization directly into CTA-local LDS banks (2-insn hardware half scale!). */
    __device__ __forceinline__ void quantizeTwoTermBlock32ToLds(
        float value,
        std::int8_t *lds_p,
        float *lds_ps,
        std::int8_t *lds_r,
        float *lds_rs,
        int blk_idx,
        int wl) noexcept
    {
        float maximum = fabsf(value);
        maximum = fmaxf(maximum, swizzleXorFloat1024<16>(maximum));
        maximum = fmaxf(maximum, swizzleXorFloat1024<8>(maximum));
        maximum = fmaxf(maximum, swizzleXorFloat1024<4>(maximum));
        maximum = fmaxf(maximum, swizzleXorFloat1024<2>(maximum));
        maximum = fmaxf(maximum, swizzleXorFloat1024<1>(maximum));
        const float p_scale = fastCanonicalQ8Scale(maximum);
        const int p_q = rocm::decode_equivalent::quantizeQ8(value, 1.0f / p_scale);
        {
            const unsigned b0 = static_cast<unsigned>(p_q) & 0xFFu;
            const unsigned b1 = static_cast<unsigned>(swizzleXorInt1024<1>(p_q)) & 0xFFu;
            const unsigned b2 = static_cast<unsigned>(swizzleXorInt1024<2>(p_q)) & 0xFFu;
            const unsigned b3 = static_cast<unsigned>(swizzleXorInt1024<3>(p_q)) & 0xFFu;
            if ((wl & 3) == 0)
                *reinterpret_cast<unsigned *>(lds_p + blk_idx * 32 + wl) = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
        if (wl == 0)
            lds_ps[blk_idx] = p_scale;

        const float residual = device_fp32_contract::add(
            value, -device_fp32_contract::multiply(p_scale, static_cast<float>(p_q)));
        if (__builtin_expect(!isfinite(residual), 0))
            __builtin_trap();
        float r_max = fabsf(residual);
        r_max = fmaxf(r_max, swizzleXorFloat1024<16>(r_max));
        r_max = fmaxf(r_max, swizzleXorFloat1024<8>(r_max));
        r_max = fmaxf(r_max, swizzleXorFloat1024<4>(r_max));
        r_max = fmaxf(r_max, swizzleXorFloat1024<2>(r_max));
        r_max = fmaxf(r_max, swizzleXorFloat1024<1>(r_max));
        const float r_scale = fastCanonicalQ8Scale(r_max);
        const int r_q = rocm::decode_equivalent::quantizeQ8(residual, 1.0f / r_scale);
        {
            const unsigned b0 = static_cast<unsigned>(r_q) & 0xFFu;
            const unsigned b1 = static_cast<unsigned>(swizzleXorInt1024<1>(r_q)) & 0xFFu;
            const unsigned b2 = static_cast<unsigned>(swizzleXorInt1024<2>(r_q)) & 0xFFu;
            const unsigned b3 = static_cast<unsigned>(swizzleXorInt1024<3>(r_q)) & 0xFFu;
            if ((wl & 3) == 0)
                *reinterpret_cast<unsigned *>(lds_r + blk_idx * 32 + wl) = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
        if (wl == 0)
            lds_rs[blk_idx] = r_scale;
    }

    /** @brief Zero-LDS single-instruction DPP pair sum (`lane ^ 1`) on GFX9/GFX11 (`quad_perm:[1,0,3,2]` = 0xB1). */
    __device__ __forceinline__ int pairSumXor1Prefix(int d) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        return d + __builtin_amdgcn_mov_dpp(d, 0xB1, 0xF, 0xF, true);
#else
        return d;
#endif
    }

    /** @brief Exact width-32 max using 1-cycle GFX9 DPP (`xor 1, 2`) + `ds_swizzle` (`xor 4, 8, 16`). */
    __device__ __forceinline__ float max32Prefix1024(float v) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        v = fmaxf(v, __uint_as_float(static_cast<unsigned>(
            __builtin_amdgcn_mov_dpp(static_cast<int>(__float_as_uint(v)), 0xB1, 0xF, 0xF, true))));
        v = fmaxf(v, __uint_as_float(static_cast<unsigned>(
            __builtin_amdgcn_mov_dpp(static_cast<int>(__float_as_uint(v)), 0x4E, 0xF, 0xF, true))));
        v = fmaxf(v, swizzleXorFloat1024<4>(v));
        v = fmaxf(v, swizzleXorFloat1024<8>(v));
        v = fmaxf(v, swizzleXorFloat1024<16>(v));
        return v;
#else
        v = fmaxf(v, swizzleXorFloat1024<16>(v));
        v = fmaxf(v, swizzleXorFloat1024<8>(v));
        v = fmaxf(v, swizzleXorFloat1024<4>(v));
        v = fmaxf(v, swizzleXorFloat1024<2>(v));
        v = fmaxf(v, swizzleXorFloat1024<1>(v));
        return v;
#endif
    }

    /** @brief Exact 0-ULP width-32 TwoTermQ8 quantization directly into L2-hot global scratch (`sc.downP/R`). */
    __device__ __forceinline__ void quantizeTwoTermBlock32ToGlobal(
        float value,
        const VerifierHCScratch &sc,
        int blk_idx,
        int wl) noexcept
    {
        const float maximum = max32Prefix1024(fabsf(value));
        const float p_scale = fastCanonicalQ8Scale(maximum);
        const int p_q = rocm::decode_equivalent::quantizeQ8(value, 1.0f / p_scale);
        {
            const unsigned b0 = static_cast<unsigned>(p_q) & 0xFFu;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            const unsigned b1 = static_cast<unsigned>(__builtin_amdgcn_mov_dpp(p_q, 0xB1, 0xF, 0xF, true)) & 0xFFu;
            const unsigned b2 = static_cast<unsigned>(__builtin_amdgcn_mov_dpp(p_q, 0x4E, 0xF, 0xF, true)) & 0xFFu;
            const unsigned b3 = static_cast<unsigned>(__builtin_amdgcn_mov_dpp(p_q, 0x1B, 0xF, 0xF, true)) & 0xFFu;
#else
            const unsigned b1 = static_cast<unsigned>(swizzleXorInt1024<1>(p_q)) & 0xFFu;
            const unsigned b2 = static_cast<unsigned>(swizzleXorInt1024<2>(p_q)) & 0xFFu;
            const unsigned b3 = static_cast<unsigned>(swizzleXorInt1024<3>(p_q)) & 0xFFu;
#endif
            if ((wl & 3) == 0)
                *reinterpret_cast<unsigned *>(sc.downP() + static_cast<std::size_t>(blk_idx) * 32u + wl) =
                    b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
        if (wl == 0)
            sc.downPMeta()[blk_idx] = make_float2(p_scale, 0.0f);

        const float residual = device_fp32_contract::add(
            value, -device_fp32_contract::multiply(p_scale, static_cast<float>(p_q)));
        if (__builtin_expect(!isfinite(residual), 0))
            __builtin_trap();
        const float r_max = max32Prefix1024(fabsf(residual));
        const float r_scale = fastCanonicalQ8Scale(r_max);
        const int r_q = rocm::decode_equivalent::quantizeQ8(residual, 1.0f / r_scale);
        {
            const unsigned b0 = static_cast<unsigned>(r_q) & 0xFFu;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            const unsigned b1 = static_cast<unsigned>(__builtin_amdgcn_mov_dpp(r_q, 0xB1, 0xF, 0xF, true)) & 0xFFu;
            const unsigned b2 = static_cast<unsigned>(__builtin_amdgcn_mov_dpp(r_q, 0x4E, 0xF, 0xF, true)) & 0xFFu;
            const unsigned b3 = static_cast<unsigned>(__builtin_amdgcn_mov_dpp(r_q, 0x1B, 0xF, 0xF, true)) & 0xFFu;
#else
            const unsigned b1 = static_cast<unsigned>(swizzleXorInt1024<1>(r_q)) & 0xFFu;
            const unsigned b2 = static_cast<unsigned>(swizzleXorInt1024<2>(r_q)) & 0xFFu;
            const unsigned b3 = static_cast<unsigned>(swizzleXorInt1024<3>(r_q)) & 0xFFu;
#endif
            if ((wl & 3) == 0)
                *reinterpret_cast<unsigned *>(sc.downR() + static_cast<std::size_t>(blk_idx) * 32u + wl) =
                    b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
        if (wl == 0)
            sc.downRMeta()[blk_idx] = make_float2(r_scale, 0.0f);
    }

    /** @brief General Q8_0 HC_Down + Injection fallback for synthetic geometries. */
    __device__ __forceinline__ void fallbackHCDownPrefix1024(
        const VerifierHCPrefixArgs &hc,
        const VerifierHCScratch &sc,
        int live,
        int H,
        int R,
        int blocks4h,
        int down_kb,
        float *raw_down_dst,
        float *lds_buf) noexcept
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int gdim = static_cast<int>(gridDim.x);
        const std::int8_t *norm_q8 = fast_cb::uniformPtr(sc.normQ8());
        const float2 *norm_meta = fast_cb::uniformPtr(sc.normMeta());
        const int stride = (blocks4h + down_kb - 1) / down_kb;
        const int actual_parts = (blocks4h + stride - 1) / stride;
        const auto up = fast_cb::hoistUniformPlanes(hc.hc_down.quantised, static_cast<std::uint32_t>(R));
        const int total = live * R;
        for (int idx = bid * kThreads1024 + tid; idx < total; idx += gdim * kThreads1024)
        {
            const int row = idx / R;
            const int col = idx - row * R;
            float tot = 0.0f;
            for (int p = 0; p < actual_parts; ++p)
            {
                const int b0 = p * stride;
                const int b1 = (b0 + stride < blocks4h) ? (b0 + stride) : blocks4h;
                float part = 0.0f;
                for (int b = b0; b < b1; ++b)
                {
                    const auto cur = fast_cb::prefetchFastBlock<19, false>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                    const std::int32_t w[8] = {
                        static_cast<std::int32_t>(cur.p0.x), static_cast<std::int32_t>(cur.p0.y),
                        static_cast<std::int32_t>(cur.p0.z), static_cast<std::int32_t>(cur.p0.w),
                        static_cast<std::int32_t>(cur.p1.x), static_cast<std::int32_t>(cur.p1.y),
                        static_cast<std::int32_t>(cur.p1.z), static_cast<std::int32_t>(cur.p1.w)};
                    const float s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(cur.sc_raw)));
                    const std::size_t qoff = static_cast<std::size_t>(row) * static_cast<std::size_t>(4 * H) + static_cast<std::size_t>(b) * 32u;
                    const std::size_t moff = static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks4h) + static_cast<std::size_t>(b);
                    part = fast_cb::accumulateFastBlockSingleRow<19>(
                        part, w, s_lo, 0.0f,
                        fast_cb::loadActInt4(norm_q8 + qoff), fast_cb::loadActInt4(norm_q8 + qoff + 16u), norm_meta[moff]);
                }
                tot = device_fp32_contract::add(tot, part);
            }
            raw_down_dst[idx] = tot;
        }
        if (hc.injection_out && hc.injection.n > 0)
        {
            if (hc.injection.encoding == WeightEncoding::NativeQuantised)
            {
                q8Injection1024(hc.injection, live, norm_q8, norm_meta, hc.injection_out, lds_buf, tid);
            }
            else
            {
                const int inj_n = __builtin_amdgcn_readfirstlane(hc.injection.n);
                const int inj_tasks = live * inj_n;
                for (int ti = bid; ti < inj_tasks; ti += gdim)
                {
                    const int r = ti / inj_n;
                    const int c = ti - r * inj_n;
                    floatingProjOneTask1024(hc.injection, r, c, hc.normalized_out, hc.injection_out, lds_buf, tid);
                }
            }
        }
    }

    /** @brief General HC_Up fallback for R > 320. */
    template <bool TwoTermUp = true>
    __device__ __forceinline__ void fallbackHCUpPrefix1024(
        const VerifierHCPrefixArgs &hc,
        const VerifierHCScratch &sc,
        int live,
        int H,
        int R,
        int blocks_r,
        const float *raw_down_dst,
        unsigned &barrier_phase) noexcept
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int gdim = static_cast<int>(gridDim.x);
        const auto up = fast_cb::hoistUniformPlanes(hc.hc_up.quantised, static_cast<std::uint32_t>(4 * H));
        const std::uint8_t *wp = up.payload;
        const auto *ws = static_cast<const std::uint16_t *>(up.scales);
        const int sg = tid >> 5;
        const int wl = tid & 31;
        const int total_r_blks = live * blocks_r;
        std::int8_t *down_p = sc.downP();
        float2 *down_p_meta = sc.downPMeta();
        std::int8_t *down_r = sc.downR();
        float2 *down_r_meta = sc.downRMeta();
        for (int b = bid * 32 + sg; b < total_r_blks; b += gdim * 32)
        {
            const std::size_t off = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
            const float raw = raw_down_dst[off];
            const float scaled = raw * 0.25f;
            const float value = scaled * (1.0f / (1.0f + expf(-scaled)));
            if (hc.activated_down_out) hc.activated_down_out[off] = value;
            if (!isfinite(value)) __builtin_trap();
            quantizeBlock32Exact<false>(value, down_p, down_p_meta, off, static_cast<std::size_t>(b));
            if constexpr (TwoTermUp)
            {
                const float p_scale = down_p_meta[b].x;
                const int p_q = static_cast<int>(down_p[off]);
                const float residual = device_fp32_contract::add(
                    value, -device_fp32_contract::multiply(p_scale, static_cast<float>(p_q)));
                if (!isfinite(residual)) __builtin_trap();
                quantizeBlock32Exact<false>(residual, down_r, down_r_meta, off, static_cast<std::size_t>(b));
            }
        }
        gridBarrier1024(sc.bar, gridDim.x, barrier_phase, true);
        const int total_out = live * H;
        for (int idx = bid * kThreads1024 + tid; idx < total_out; idx += gdim * kThreads1024)
        {
            const int row = idx / H;
            const int ch = idx - row * H;
            const std::size_t row4 = static_cast<std::size_t>(row) * static_cast<std::size_t>(4 * H);
            float mixed = 0.0f;
            const int up_kb = __builtin_amdgcn_readfirstlane(
                (hc.hc_up.k_partitions < 1) ? 1 : ((hc.hc_up.k_partitions > blocks_r) ? blocks_r : hc.hc_up.k_partitions));
            const int up_bpp = __builtin_amdgcn_readfirstlane((blocks_r + up_kb - 1) / up_kb);
            for (int br = 0; br < 4; ++br)
            {
                const int col = br * H + ch;
                float sp = 0.0f, sr = 0.0f;
                int in_p = 0;
                for (int b = 0; b < blocks_r; ++b)
                {
                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                    const uint4 w0 = fast_cb::loadG4<false>(wp + static_cast<std::size_t>(lin) * 32u);
                    const uint4 w1 = fast_cb::loadG4<false>(wp + static_cast<std::size_t>(lin) * 32u + 16u);
                    const float ws_f = __half2float(__ushort_as_half(fast_cb::loadG16<false>(ws + lin)));
                    const std::size_t qoff = static_cast<std::size_t>(row) * static_cast<std::size_t>(R) + static_cast<std::size_t>(b) * 32u;
                    const std::size_t moff = static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks_r) + static_cast<std::size_t>(b);
                    const int4 pa0 = fast_cb::loadActInt4(down_p + qoff), pa1 = fast_cb::loadActInt4(down_p + qoff + 16u);
                    int dp = 0;
                    dp = rocm_integer_contract::signedDot4(pa0.x, static_cast<int>(w0.x), dp);
                    dp = rocm_integer_contract::signedDot4(pa0.y, static_cast<int>(w0.y), dp);
                    dp = rocm_integer_contract::signedDot4(pa0.z, static_cast<int>(w0.z), dp);
                    dp = rocm_integer_contract::signedDot4(pa0.w, static_cast<int>(w0.w), dp);
                    dp = rocm_integer_contract::signedDot4(pa1.x, static_cast<int>(w1.x), dp);
                    dp = rocm_integer_contract::signedDot4(pa1.y, static_cast<int>(w1.y), dp);
                    dp = rocm_integer_contract::signedDot4(pa1.z, static_cast<int>(w1.z), dp);
                    dp = rocm_integer_contract::signedDot4(pa1.w, static_cast<int>(w1.w), dp);
                    const float term_p = device_native_quantised_contract::singleScaleBlock(dp, ws_f, down_p_meta[moff].x);
                    if constexpr (TwoTermUp)
                    {
                        sp = device_fp32_contract::add(sp, term_p);
                        const int4 ra0 = fast_cb::loadActInt4(down_r + qoff), ra1 = fast_cb::loadActInt4(down_r + qoff + 16u);
                        int dq = 0;
                        dq = rocm_integer_contract::signedDot4(ra0.x, static_cast<int>(w0.x), dq);
                        dq = rocm_integer_contract::signedDot4(ra0.y, static_cast<int>(w0.y), dq);
                        dq = rocm_integer_contract::signedDot4(ra0.z, static_cast<int>(w0.z), dq);
                        dq = rocm_integer_contract::signedDot4(ra0.w, static_cast<int>(w0.w), dq);
                        dq = rocm_integer_contract::signedDot4(ra1.x, static_cast<int>(w1.x), dq);
                        dq = rocm_integer_contract::signedDot4(ra1.y, static_cast<int>(w1.y), dq);
                        dq = rocm_integer_contract::signedDot4(ra1.z, static_cast<int>(w1.z), dq);
                        dq = rocm_integer_contract::signedDot4(ra1.w, static_cast<int>(w1.w), dq);
                        sr = device_fp32_contract::add(sr, device_native_quantised_contract::singleScaleBlock(dq, ws_f, down_r_meta[moff].x));
                    }
                    else
                    {
                        sr = device_fp32_contract::add(sr, term_p);
                        ++in_p;
                        if (in_p == up_bpp || b + 1 == blocks_r)
                        {
                            sp = device_fp32_contract::add(sp, sr);
                            sr = 0.0f;
                            in_p = 0;
                        }
                    }
                }
                const float v = TwoTermUp ? device_fp32_contract::add(sp, sr) : sp;
                if (hc.read_logits_out) hc.read_logits_out[row4 + static_cast<std::size_t>(col)] = v;
                mixed = qwen4exp::branch_norm_native::appendReadBranch(mixed, v, hc.normalized_out[row4 + static_cast<std::size_t>(col)]);
            }
            hc.mixed_out[idx] = mixed * 0.25f;
        }
    }

    /**
     * @brief Exact 0-ULP 1024-thread (60-CTA) HyperConnection Prefix across M = 1..16 live rows.
     *
     * Executes only THREE grid barriers total (P1 -> P2 -> P3), completely eliminating `P2c`
     * and the global 160 KB `partials` buffer for canonical Q8_0 QFN geometry (`H=2560, R=320, kb=16`),
     * writing compact `10 KB` `raw_down` directly in Phase 2 with ONLY 1 CTA `s_barrier`!
     */
    template <bool WriteGlobalMixedQ8 = false, bool MoEMixedReciprocal = false, bool TwoTermUp = true>
    __device__ __forceinline__ void executeVerifierHCPrefix1024Q8(
        const VerifierHCPrefixArgs &hc,
        const VerifierHCScratch &sc,
        int live,
        float *lds_buf, // >= kPrefix1024LdsFloats (15,360 floats = 61,440 B)
        unsigned &barrier_phase) noexcept
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int gdim = static_cast<int>(gridDim.x);
        const unsigned grid_size = gridDim.x;
        const int H = __builtin_amdgcn_readfirstlane(hc.hidden);
        const int R = __builtin_amdgcn_readfirstlane(hc.low_rank);
        const int blocks4h = __builtin_amdgcn_readfirstlane((4 * H) >> 5);
        const int blocks_r = __builtin_amdgcn_readfirstlane(R >> 5);

        // =====================================================================
        // Phase 1: Single-Pass 640-Quad Vectorized BranchRMSNorm (+ PrevWrite) + normQ8
        // =====================================================================
        {
            const int total_branches = live * 4;
            std::int8_t *norm_q8 = sc.normQ8();
            float2 *norm_meta = sc.normMeta();
            for (int task = bid; task < total_branches; task += gdim)
            {
                const int row = task >> 2;
                const int branch = task & 3;
                const std::size_t base = static_cast<std::size_t>(task) * static_cast<std::size_t>(H);
                const float *branch_gain = fast_cb::uniformPtr(
                    hc.norm_gain + static_cast<std::size_t>(branch) * static_cast<std::size_t>(H));

                if (__builtin_expect(H == 2560, 1))
                {
                    float *lds_vals = lds_buf + 256;
                    auto *lds_vals4 = reinterpret_cast<float4 *>(lds_vals);
                    float4 my_g4{};
                    float4 my_p4{};
                    if (tid < 640)
                    {
                        const uint4 gu = fast_cb::loadG4<false>(branch_gain + (tid << 2));
                        my_g4 = make_float4(__uint_as_float(gu.x), __uint_as_float(gu.y),
                                            __uint_as_float(gu.z), __uint_as_float(gu.w));
                        if (hc.has_previous_write)
                        {
                            const float *res = fast_cb::uniformPtr(hc.prev_write_residual + base);
                            const float *blk = fast_cb::uniformPtr(
                                hc.prev_write_block + static_cast<std::size_t>(row) * 2560u);
                            const uint4 rvu = fast_cb::loadG4<false>(res + (tid << 2));
                            const uint4 bvu = fast_cb::loadG4<false>(blk + (tid << 2));
                            const float gate = qwen4exp::branch_norm_native::residualGate(
                                __uint_as_float(__builtin_amdgcn_readfirstlane(
                                    fast_cb::loadG32<false>(hc.prev_write_gates + task))));
                            my_p4.x = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.x), gate, __uint_as_float(bvu.x));
                            my_p4.y = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.y), gate, __uint_as_float(bvu.y));
                            my_p4.z = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.z), gate, __uint_as_float(bvu.z));
                            my_p4.w = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.w), gate, __uint_as_float(bvu.w));
                            lds_vals4[tid] = my_p4;
                            reinterpret_cast<float4 *>(hc.trunk_out + base)[tid] = my_p4;
                        }
                        else
                        {
                            const uint4 svu = fast_cb::loadG4<false>(fast_cb::uniformPtr(hc.trunk_out + base) + (tid << 2));
                            my_p4 = make_float4(__uint_as_float(svu.x), __uint_as_float(svu.y),
                                                __uint_as_float(svu.z), __uint_as_float(svu.w));
                            lds_vals4[tid] = my_p4;
                        }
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
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3), "+v"(v4),
                                          "+v"(v5), "+v"(v6), "+v"(v7), "+v"(v8), "+v"(v9));
#endif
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
                        const float inv = qwen4exp::branch_norm_native::normalizationInverse(
                            lds_buf[0], 2560, hc.hc_eps);
                        float4 nv4;
                        nv4.x = qwen4exp::branch_norm_native::normalizedElement(my_p4.x, inv, my_g4.x);
                        nv4.y = qwen4exp::branch_norm_native::normalizedElement(my_p4.y, inv, my_g4.y);
                        nv4.z = qwen4exp::branch_norm_native::normalizedElement(my_p4.z, inv, my_g4.z);
                        nv4.w = qwen4exp::branch_norm_native::normalizedElement(my_p4.w, inv, my_g4.w);
                        reinterpret_cast<float4 *>(hc.normalized_out + base)[tid] = nv4;
                        quantizeQuad8LaneExact(
                            nv4, norm_q8 + base + static_cast<std::size_t>(tid << 2),
                            norm_meta, (base >> 5) + static_cast<std::size_t>(tid >> 3), tid & 7);
                    }
                }
                else
                {
                    const int quads = H >> 2;
                    if (hc.has_previous_write)
                    {
                        const float gate = qwen4exp::branch_norm_native::residualGate(
                            __uint_as_float(fast_cb::loadG32<false>(hc.prev_write_gates + task)));
                        const float *res = hc.prev_write_residual + base;
                        const float *blk = hc.prev_write_block + static_cast<std::size_t>(row) * static_cast<std::size_t>(H);
                        float *dst = hc.trunk_out + base;
                        for (int q = tid; q < quads; q += kThreads1024)
                        {
                            const uint4 rvu = fast_cb::loadG4<false>(res + (q << 2));
                            const uint4 bvu = fast_cb::loadG4<false>(blk + (q << 2));
                            float4 v4;
                            v4.x = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.x), gate, __uint_as_float(bvu.x));
                            v4.y = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.y), gate, __uint_as_float(bvu.y));
                            v4.z = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.z), gate, __uint_as_float(bvu.z));
                            v4.w = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.w), gate, __uint_as_float(bvu.w));
                            reinterpret_cast<float4 *>(dst)[q] = v4;
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                    float partial = 0.0f;
                    if (tid < 256)
                    {
                        const float *src = hc.trunk_out + base;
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
                    for (int q = tid; q < quads; q += kThreads1024)
                    {
                        const uint4 svu = fast_cb::loadG4<false>(src + (q << 2));
                        const uint4 gu = fast_cb::loadG4<false>(branch_gain + (q << 2));
                        float4 nv4;
                        nv4.x = qwen4exp::branch_norm_native::normalizedElement(__uint_as_float(svu.x), inv, __uint_as_float(gu.x));
                        nv4.y = qwen4exp::branch_norm_native::normalizedElement(__uint_as_float(svu.y), inv, __uint_as_float(gu.y));
                        nv4.z = qwen4exp::branch_norm_native::normalizedElement(__uint_as_float(svu.z), inv, __uint_as_float(gu.z));
                        nv4.w = qwen4exp::branch_norm_native::normalizedElement(__uint_as_float(svu.w), inv, __uint_as_float(gu.w));
                        reinterpret_cast<float4 *>(hc.normalized_out + base)[q] = nv4;
                        quantizeQuad8LaneExact(
                            nv4, norm_q8 + base + static_cast<std::size_t>(q << 2),
                            norm_meta, (base >> 5) + static_cast<std::size_t>(q >> 3), q & 7);
                    }
                }
                if (task + gdim < total_branches)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            gridBarrier1024(sc.bar, grid_size, barrier_phase, bid < total_branches);
        }

        // =====================================================================
        // Phase 2: 10..12-Wave/CU 320-Task (20 col16 x 16 K-parts) x 2 Row-Halves
        //          512B-Zero-Hole `slc`-Only + DPP `pairSumXor1Prefix` + 1-VGPR `acc`
        //          + Unconditional `vmcnt(2)` Ping-Pong + 40-CTA Concurrent Injection!
        // =====================================================================
        float *raw_down_dst = hc.raw_down_out ? hc.raw_down_out : sc.hcDownPartials();
        const int down_kb = __builtin_amdgcn_readfirstlane(
            (hc.hc_down.k_partitions > 0)
                ? ((hc.hc_down.k_partitions > blocks4h) ? blocks4h : hc.hc_down.k_partitions)
                : 1);
#if defined(__GFX9__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64))
        const bool fast_q8_down = (blocks4h == 320) && (down_kb == 16) && (R == 320) && (gdim == 60);
#else
        const bool fast_q8_down = false;
#endif
        {
            const std::int8_t *norm_q8 = fast_cb::uniformPtr(sc.normQ8());
            const float2 *norm_meta = fast_cb::uniformPtr(sc.normMeta());

            if (__builtin_expect(fast_q8_down, 1))
            {
                const std::uint8_t *wp = fast_cb::uniformPtr(hc.hc_down.quantised.payload);
                const auto *ws = fast_cb::uniformPtr(
                    static_cast<const std::uint16_t *>(hc.hc_down.quantised.scales));
                float *down_partials = sc.hcDownPartials();
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                const auto r_wp = fast_cb::makeSlcBufferRsrc(wp);
                const auto r_ws = fast_cb::makeSlcBufferRsrc(ws);
#endif
                // 320 tasks (20 col16 tiles x 16 K-parts) x 2 row-half waves/task across 60 CTAs:
                //   bid 0..19 own 6 tasks = 12 waves/CU; bid 20..59 own 5 tasks = 10 waves/CU + concurrent injection!
                //   Both row-half waves share the same CU L1D (`slc`-only -> 1.00x HBM2), each lane holds ONLY
                //   ONE `float acc` VGPR, 512B zero-hole coalesced bursts, unconditional `vmcnt(2)` Ping-Pong!
                const int n_tasks = (bid < 20) ? 6 : 5;
                const int task_base = (bid < 20) ? (bid * 6) : (120 + (bid - 20) * 5);
                const int wave = __builtin_amdgcn_readfirstlane(tid >> 6); // 0..15
                const int t_slot = __builtin_amdgcn_readfirstlane(wave >> 1); // 0..7
                const int w_r = __builtin_amdgcn_readfirstlane(wave & 1);     // 0 = rows 0..3, 1 = rows 4..7
                const bool t_act = (t_slot < n_tasks);
                const int task_id = t_act ? (task_base + t_slot) : 0;
                const int col_tile = task_id >> 4; // 0..19 (16 contiguous cols each!)
                const int part = task_id & 15;     // 0..15
                const int p_blk0 = part * 20;
                const int lane = tid & 63;
                const int rg = lane >> 5;          // 0 = rows {0,1}, 1 = rows {2,3}
                const int lc = (lane >> 1) & 15;   // 0..15 (16 contiguous cols -> 512B zero-hole, 2x wave-dedup!)
                const int hp = lane & 1;           // 0 = lo 16B (owns even row), 1 = hi 16B (owns odd row)
                const int col = (col_tile << 4) + lc;

                // Wave-private LDS slices: 12 x 720 floats = 34,560 B << 61,440 B!
                float *my_lds = lds_buf + wave * 720;
                auto *task_q8_u4 = reinterpret_cast<uint4 *>(my_lds);
                const auto *task_q8_i4 = reinterpret_cast<const int4 *>(my_lds);
                float *task_sc = my_lds + 640;

                // Concurrent Q8_0 / FP32 injection on free waves 10..11 of bid 20..59 (40 CTAs, 80 free waves -> ALL M<=16!).
                const bool has_inj = (hc.injection_out != nullptr && hc.injection.n > 0);
                const bool q8_inj_concurrent =
                    has_inj && (hc.injection.encoding == WeightEncoding::NativeQuantised) &&
                    (__builtin_amdgcn_readfirstlane(hc.injection.n) == 4);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                const bool fp32_inj_concurrent =
                    has_inj && (hc.injection.encoding == WeightEncoding::FP32) &&
                    (__builtin_amdgcn_readfirstlane(hc.injection.n) == 4) &&
                    (live * 4 <= (gdim - 20) * 2);
#else
                const bool fp32_inj_concurrent = false;
#endif

                if (t_act)
                {
                    const int r_row0 = (rg << 1);
                    const int r_row1 = r_row0 | 1;
                    const int r_mine = r_row0 | hp;
#pragma unroll 1
                    for (int r_base = 0; r_base < live; r_base += 8)
                    {
                        const int w_r_base = r_base + (w_r << 2);
                        const int w_r_cnt = __builtin_amdgcn_readfirstlane(
                            (w_r_base < live) ? (((live - w_r_base) < 4) ? (live - w_r_base) : 4) : 0);
                        if (w_r_cnt <= 0)
                            continue;
                        // Wave-private staging: 64 lanes load w_r_cnt * 40 uint4s (<= 2.5 loads/lane!) + w_r_cnt * 20 scales!
                        const int total_u4 = w_r_cnt * 40;
                        for (int idx = lane; idx < total_u4; idx += 64)
                        {
                            const int rs = static_cast<int>((static_cast<unsigned>(idx) * 1639u) >> 16u);
                            const int rem40 = idx - rs * 40;
                            const int jb = rem40 >> 1;
                            const int jh = rem40 & 1;
                            const std::size_t qoff =
                                static_cast<std::size_t>(w_r_base + rs) * static_cast<std::size_t>(4 * H) +
                                static_cast<std::size_t>(p_blk0 + jb) * 32u +
                                static_cast<std::size_t>(jh) * 16u;
                            task_q8_u4[idx] = fast_cb::loadG4<false>(norm_q8 + qoff);
                        }
                        const int total_sc = w_r_cnt * 20;
                        for (int idx = lane; idx < total_sc; idx += 64)
                        {
                            const int rs = static_cast<int>((static_cast<unsigned>(idx) * 3277u) >> 16u);
                            const int jb = idx - rs * 20;
                            task_sc[idx] = norm_meta[
                                static_cast<std::size_t>(w_r_base + rs) * 320u +
                                static_cast<std::size_t>(p_blk0 + jb)].x;
                        }
#if defined(__HIP_DEVICE_COMPILE__)
                        __builtin_amdgcn_wave_barrier();
#endif
                        const int rr0 = (r_row0 < w_r_cnt) ? r_row0 : 0;
                        const int rr1 = (r_row1 < w_r_cnt) ? r_row1 : 0;
                        const int rr_mine = (hp == 0) ? rr0 : rr1;
                        float acc = 0.0f;
                        auto loadHalf = [&](int j, uint4 &wv, std::uint16_t &sv) __attribute__((always_inline)) {
                            const std::uint32_t lin =
                                static_cast<std::uint32_t>(p_blk0 + j) * 320u + static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                            wv = fast_cb::loadBufSlc4(r_wp, (lin << 5u) | (static_cast<std::uint32_t>(hp) << 4u));
                            sv = fast_cb::loadBufSlc16(r_ws, lin << 1u);
#else
                            const std::uint32_t boff = (lin << 5u) | (static_cast<std::uint32_t>(hp) << 4u);
                            wv = fast_cb::loadG4<true>(wp + boff);
                            sv = fast_cb::loadG16<false>(ws + lin);
#endif
                        };
                        auto consumeHalf = [&](int j, const uint4 &wv, std::uint16_t sv) __attribute__((always_inline)) {
                            const float ws_f = __half2float(__ushort_as_half(sv));
                            const int w0 = static_cast<int>(wv.x);
                            const int w1 = static_cast<int>(wv.y);
                            const int w2 = static_cast<int>(wv.z);
                            const int w3 = static_cast<int>(wv.w);
                            const int4 a0 = task_q8_i4[(rr0 * 20 + j) * 2 + hp];
                            const float asc = task_sc[rr_mine * 20 + j];
                            int d_mine;
                            if (__builtin_expect(w_r_cnt > 1, 1))
                            {
                                const int4 a1 = task_q8_i4[(rr1 * 20 + j) * 2 + hp];
                                int d0 = 0;
                                d0 = rocm_integer_contract::signedDot4(a0.x, w0, d0);
                                d0 = rocm_integer_contract::signedDot4(a0.y, w1, d0);
                                d0 = rocm_integer_contract::signedDot4(a0.z, w2, d0);
                                d0 = rocm_integer_contract::signedDot4(a0.w, w3, d0);
                                int d1 = 0;
                                d1 = rocm_integer_contract::signedDot4(a1.x, w0, d1);
                                d1 = rocm_integer_contract::signedDot4(a1.y, w1, d1);
                                d1 = rocm_integer_contract::signedDot4(a1.z, w2, d1);
                                d1 = rocm_integer_contract::signedDot4(a1.w, w3, d1);
                                const int f0 = pairSumXor1Prefix(d0);
                                const int f1 = pairSumXor1Prefix(d1);
                                d_mine = (hp == 0) ? f0 : f1;
                            }
                            else
                            {
                                int d0 = 0;
                                d0 = rocm_integer_contract::signedDot4(a0.x, w0, d0);
                                d0 = rocm_integer_contract::signedDot4(a0.y, w1, d0);
                                d0 = rocm_integer_contract::signedDot4(a0.z, w2, d0);
                                d0 = rocm_integer_contract::signedDot4(a0.w, w3, d0);
                                d_mine = pairSumXor1Prefix(d0);
                            }
                            acc = device_fp32_contract::add(
                                acc, device_native_quantised_contract::singleScaleBlock(d_mine, ws_f, asc));
                        };

                        // Pre-primed 2-in-flight Ping-Pong A/B (ZERO `vmcnt(0)` at loop header -> true `vmcnt(2)`!).
#if defined(__GFX9__)
                        uint4 wA{}, wB{};
                        std::uint16_t sA = 0u, sB = 0u;
                        loadHalf(0, wA, sA);
                        loadHalf(1, wB, sB);
#pragma unroll 1
                        for (int j = 0; j < 18; j += 2)
                        {
                            consumeHalf(j, wA, sA);
                            loadHalf(j + 2, wA, sA);
                            consumeHalf(j + 1, wB, sB);
                            loadHalf(j + 3, wB, sB);
                        }
                        consumeHalf(18, wA, sA);
                        consumeHalf(19, wB, sB);
#else
#pragma unroll 1
                        for (int j = 0; j < 20; ++j)
                        {
                            uint4 wA{};
                            std::uint16_t sA = 0u;
                            loadHalf(j, wA, sA);
                            consumeHalf(j, wA, sA);
                        }
#endif

                        if (r_mine < w_r_cnt)
                        {
                            // Coalesced col-innermost layout: `(row * 16 + part) * 320 + col` (1x 64B line vs 16x!).
                            down_partials[(static_cast<std::size_t>(w_r_base + r_mine) * 16u + static_cast<std::size_t>(part)) * 320u +
                                          static_cast<std::size_t>(col)] = acc;
                        }
                    }
                }
                // CTAs 20..59 (40 lighter CTAs): Q8_0 / FP32 injection runs 100% CONCURRENTLY on free waves 10..11!
                if (bid >= 20 && has_inj)
                {
                    const int inj_ctas = gdim - 20;
                    const int inj_bid = bid - 20;
                    if (q8_inj_concurrent)
                    {
                        const int K = __builtin_amdgcn_readfirstlane(hc.injection.k);
                        const int blocks = K >> 5;
                        const int kb = (hc.injection.k_partitions > 0) ? ((hc.injection.k_partitions > blocks) ? blocks : hc.injection.k_partitions) : 1;
                        const int stride = (blocks + kb - 1) / kb;
                        const int actual_parts = (blocks + stride - 1) / stride;
                        const auto up = fast_cb::hoistUniformPlanes(hc.injection.quantised, 4u);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                        if (__builtin_expect(actual_parts <= 16 && live <= inj_ctas, 1))
                        {
                            // Free wave 10 uses disjoint wave-private LDS `lds_buf + 10 * 720`!
                            if (wave == 10 && inj_bid < live)
                            {
                                const int row = inj_bid;
                                const int p = lane >> 2;  // 0..15
                                const int col_i = lane & 3; // 0..3
                                float psum = 0.0f;
                                if (p < actual_parts)
                                {
                                    const int b0 = p * stride;
                                    const int b1 = (b0 + stride < blocks) ? (b0 + stride) : blocks;
                                    const auto r_ip = fast_cb::makeSlcBufferRsrc(up.payload);
                                    const auto r_is = fast_cb::makeSlcBufferRsrc(up.scales);
                                    const std::int8_t *rq = norm_q8 + static_cast<std::size_t>(row) * static_cast<std::size_t>(K);
                                    const float2 *rm = norm_meta + static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks);
                                    auto loadInj = [&](int b, uint4 &w0, uint4 &w1, std::uint16_t &ws_u) __attribute__((always_inline)) {
                                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * 4u + static_cast<std::uint32_t>(col_i);
                                        w0 = fast_cb::loadBufSlc4(r_ip, lin * 32u);
                                        w1 = fast_cb::loadBufSlc4(r_ip, lin * 32u + 16u);
                                        ws_u = fast_cb::loadBufSlc16(r_is, lin * 2u);
                                    };
                                    auto consumeInj = [&](int b, const uint4 &w0, const uint4 &w1, std::uint16_t ws_u) __attribute__((always_inline)) {
                                        const int4 a0 = fast_cb::loadActInt4(rq + static_cast<std::size_t>(b) * 32u);
                                        const int4 a1 = fast_cb::loadActInt4(rq + static_cast<std::size_t>(b) * 32u + 16u);
                                        const float as = rm[b].x;
                                        const float ws = __half2float(__ushort_as_half(ws_u));
                                        int d = 0;
                                        d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), d);
                                        d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                                        d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                                        d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                                        d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                                        d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                                        d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                                        d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                                        psum = device_fp32_contract::add(
                                            psum, device_native_quantised_contract::singleScaleBlock(d, ws, as));
                                    };
                                    uint4 w0A{}, w1A{}, w0B{}, w1B{};
                                    std::uint16_t sA = 0u, sB = 0u;
                                    if (b0 < b1)
                                    {
                                        loadInj(b0, w0A, w1A, sA);
                                        int b = b0;
#pragma unroll 1
                                        for (; b + 2 < b1; b += 2)
                                        {
                                            loadInj(b + 1, w0B, w1B, sB);
                                            consumeInj(b, w0A, w1A, sA);
                                            loadInj(b + 2, w0A, w1A, sA);
                                            consumeInj(b + 1, w0B, w1B, sB);
                                        }
                                        if (b + 1 < b1)
                                        {
                                            loadInj(b + 1, w0B, w1B, sB);
                                            consumeInj(b, w0A, w1A, sA);
                                            consumeInj(b + 1, w0B, w1B, sB);
                                        }
                                        else
                                        {
                                            consumeInj(b, w0A, w1A, sA);
                                        }
                                    }
                                }
                                float *inj_lds = lds_buf + 10 * 720;
                                inj_lds[lane] = psum;
                                __builtin_amdgcn_wave_barrier();
                                if (lane < 4)
                                {
                                    float tot = 0.0f;
                                    for (int pi = 0; pi < actual_parts; ++pi)
                                        tot = device_fp32_contract::add(tot, inj_lds[pi * 4 + lane]);
                                    hc.injection_out[static_cast<std::size_t>(row) * 4u + static_cast<std::size_t>(lane)] = tot;
                                }
                            }
                        }
                        else
#endif
                        {
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                            const int total_tasks = live * 4;
                            const int p = tid >> 6;
                            const int l64 = tid & 63;
                            for (int task = inj_bid; task < total_tasks; task += inj_ctas)
                            {
                                const int row = task >> 2;
                                const int col_i = task & 3;
                                float psum = 0.0f;
                                if (p < actual_parts && l64 == 0)
                                {
                                    const int b0 = p * stride;
                                    const int b1 = (b0 + stride < blocks) ? (b0 + stride) : blocks;
                                    for (int b = b0; b < b1; ++b)
                                    {
                                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * 4u + static_cast<std::uint32_t>(col_i);
                                        const uint4 w0 = fast_cb::loadG4<false>(up.payload + static_cast<std::size_t>(lin) * 32u);
                                        const uint4 w1 = fast_cb::loadG4<false>(up.payload + static_cast<std::size_t>(lin) * 32u + 16u);
                                        const float ws = __half2float(__ushort_as_half(
                                            fast_cb::loadG16<false>(static_cast<const std::uint16_t *>(up.scales) + lin)));
                                        const std::size_t qoff = static_cast<std::size_t>(row) * static_cast<std::size_t>(K) + static_cast<std::size_t>(b) * 32u;
                                        const int4 a0 = fast_cb::loadActInt4(norm_q8 + qoff);
                                        const int4 a1 = fast_cb::loadActInt4(norm_q8 + qoff + 16u);
                                        int d = 0;
                                        d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), d);
                                        d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                                        d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                                        d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                                        d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                                        d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                                        d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                                        d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                                        const float as = norm_meta[static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks) + b].x;
                                        psum = device_fp32_contract::add(
                                            psum, device_native_quantised_contract::singleScaleBlock(d, ws, as));
                                    }
                                    lds_buf[p] = psum;
                                }
                                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                                if (tid == 0)
                                {
                                    float tot = 0.0f;
                                    for (int pi = 0; pi < actual_parts; ++pi)
                                        tot = device_fp32_contract::add(tot, lds_buf[pi]);
                                    hc.injection_out[static_cast<std::size_t>(row) * 4u + static_cast<std::size_t>(col_i)] = tot;
                                }
                                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                            }
                        }
                    }
                    else if (fp32_inj_concurrent)
                    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                        // 100% concurrent single-wave64 FP32 injection on free waves 10..11 of bid 20..59 (ZERO workgroupJoin!).
                        // Covers all live <= 16 (64 <= 80 free waves) while preserving exact 256-lane reduction order:
                        //   s0 = lane, s1 = lane+64, s2 = lane+128, s3 = lane+192 -> (s0+s2) + (s1+s3) -> shfl_down 32..1!
                        const int inj_tasks = live * 4;
                        if (wave == 10 || wave == 11)
                        {
                            const int ti = (wave - 10) * inj_ctas + inj_bid;
                            if (ti < inj_tasks)
                            {
                                const int inj_k = __builtin_amdgcn_readfirstlane(hc.injection.k);
                                const int r = ti >> 2;
                                const int c = ti & 3;
                                const float *x_g = fast_cb::uniformPtr(
                                    hc.normalized_out + static_cast<std::size_t>(r) * static_cast<std::size_t>(inj_k));
                                const float *w_g = fast_cb::uniformPtr(
                                    static_cast<const float *>(hc.injection.floating_weights) +
                                    static_cast<std::size_t>(c) * static_cast<std::size_t>(inj_k));
                                // Both x_g (320 KB, shared 4x) and w_g (164 KB, shared 8x) fit 100% in L2 -> cached loadG32<false>
                                // + unconditional Ping-Pong A/B (8 loads in flight -> ~3 us total, 100% hidden inside hc_down!).
                                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                                auto loadStep = [&](int base, float &x0, float &w0, float &x1, float &w1,
                                                    float &x2, float &w2, float &x3, float &w3) __attribute__((always_inline)) {
                                    x0 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane));
                                    w0 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane));
                                    x1 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 64));
                                    w1 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 64));
                                    x2 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 128));
                                    w2 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 128));
                                    x3 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 192));
                                    w3 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 192));
                                };
                                const int full_end = inj_k & ~255;
                                int base = 0;
                                if (full_end > 0)
                                {
                                    float x0A, w0A, x1A, w1A, x2A, w2A, x3A, w3A;
                                    float x0B, w0B, x1B, w1B, x2B, w2B, x3B, w3B;
                                    loadStep(0, x0A, w0A, x1A, w1A, x2A, w2A, x3A, w3A);
#pragma unroll 1
                                    for (; base + 512 < full_end; base += 512)
                                    {
                                        loadStep(base + 256, x0B, w0B, x1B, w1B, x2B, w2B, x3B, w3B);
                                        s0 += x0A * w0A; s1 += x1A * w1A; s2 += x2A * w2A; s3 += x3A * w3A;
                                        loadStep(base + 512, x0A, w0A, x1A, w1A, x2A, w2A, x3A, w3A);
                                        s0 += x0B * w0B; s1 += x1B * w1B; s2 += x2B * w2B; s3 += x3B * w3B;
                                    }
                                    if (base + 256 < full_end)
                                    {
                                        loadStep(base + 256, x0B, w0B, x1B, w1B, x2B, w2B, x3B, w3B);
                                        s0 += x0A * w0A; s1 += x1A * w1A; s2 += x2A * w2A; s3 += x3A * w3A;
                                        s0 += x0B * w0B; s1 += x1B * w1B; s2 += x2B * w2B; s3 += x3B * w3B;
                                        base += 512;
                                    }
                                    else
                                    {
                                        s0 += x0A * w0A; s1 += x1A * w1A; s2 += x2A * w2A; s3 += x3A * w3A;
                                        base += 256;
                                    }
                                }
                                if (base < inj_k)
                                {
                                    const int i0 = base + lane;
                                    const int i1 = base + lane + 64;
                                    const int i2 = base + lane + 128;
                                    const int i3 = base + lane + 192;
                                    if (i0 < inj_k) s0 += __uint_as_float(fast_cb::loadG32<false>(x_g + i0)) * __uint_as_float(fast_cb::loadG32<false>(w_g + i0));
                                    if (i1 < inj_k) s1 += __uint_as_float(fast_cb::loadG32<false>(x_g + i1)) * __uint_as_float(fast_cb::loadG32<false>(w_g + i1));
                                    if (i2 < inj_k) s2 += __uint_as_float(fast_cb::loadG32<false>(x_g + i2)) * __uint_as_float(fast_cb::loadG32<false>(w_g + i2));
                                    if (i3 < inj_k) s3 += __uint_as_float(fast_cb::loadG32<false>(x_g + i3)) * __uint_as_float(fast_cb::loadG32<false>(w_g + i3));
                                }
                                float val = (s0 + s2) + (s1 + s3);
#pragma unroll
                                for (unsigned stride = 32u; stride > 0u; stride >>= 1u)
                                {
                                    const float partner = __shfl_down(val, stride, 64);
                                    if (static_cast<unsigned>(lane) < stride)
                                        val += partner;
                                }
                                if (lane == 0)
                                    hc.injection_out[static_cast<std::size_t>(r) * 4u + static_cast<std::size_t>(c)] = val;
                            }
                        }
#endif
                    }
                    else if (hc.injection.encoding == WeightEncoding::NativeQuantised)
                    {
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        q8Injection1024(hc.injection, live, norm_q8, norm_meta, hc.injection_out, lds_buf, tid);
                    }
                    else
                    {
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        const int inj_n = __builtin_amdgcn_readfirstlane(hc.injection.n);
                        const int inj_k = __builtin_amdgcn_readfirstlane(hc.injection.k);
                        const int inj_tasks = live * inj_n;
                        const int team4 = tid >> 8;     // 0..3
                        const int t256 = tid & 255;     // 0..255
                        float *my_lds = lds_buf + team4 * 256;
                        for (int base_t = inj_bid * 4; base_t < inj_tasks; base_t += inj_ctas * 4)
                        {
                            const int ti = base_t + team4;
                            const bool active = (ti < inj_tasks);
                            const int r = active ? (ti / inj_n) : 0;
                            const int c = active ? (ti - r * inj_n) : 0;
                            const float *x = fast_cb::uniformPtr(
                                hc.normalized_out + static_cast<std::size_t>(r) * static_cast<std::size_t>(inj_k));
                            float val = 0.0f;
                            if (hc.injection.encoding == WeightEncoding::FP32)
                            {
                                const float *w = fast_cb::uniformPtr(
                                    static_cast<const float *>(hc.injection.floating_weights) +
                                    static_cast<std::size_t>(c) * static_cast<std::size_t>(inj_k));
                                val = floating_projection_native::row<8>(
                                    x, w, inj_k, my_lds, static_cast<unsigned>(t256), active);
                            }
                            else
                            {
                                float partial = 0.0f;
                                if (active)
                                {
                                    const auto *w = fast_cb::uniformPtr(
                                        static_cast<const std::uint16_t *>(hc.injection.floating_weights) +
                                        static_cast<std::size_t>(c) * static_cast<std::size_t>(inj_k));
                                    if (hc.injection.encoding == WeightEncoding::FP16 && hc.injection.fp16_rne_activation)
                                    {
                                        for (int idx = t256; idx < inj_k; idx += 256)
                                        {
                                            const std::uint16_t hx = __half_as_ushort(__float2half_rn(x[idx]));
                                            partial += exactHalfWiden(hx) * exactHalfWiden(fast_cb::loadG16<false>(w + idx));
                                        }
                                    }
                                    else if (hc.injection.encoding == WeightEncoding::FP16)
                                    {
                                        for (int idx = t256; idx < inj_k; idx += 256)
                                            partial += x[idx] * __half2float(__ushort_as_half(fast_cb::loadG16<false>(w + idx)));
                                    }
                                    else if (hc.injection.encoding == WeightEncoding::BF16)
                                    {
                                        for (int idx = t256; idx < inj_k; idx += 256)
                                            partial += x[idx] * __uint_as_float(static_cast<std::uint32_t>(fast_cb::loadG16<false>(w + idx)) << 16u);
                                    }
                                }
                                my_lds[t256] = partial;
                                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                                for (int stride = 128; stride > 0; stride >>= 1)
                                {
                                    if (t256 < stride)
                                        my_lds[t256] += my_lds[t256 + stride];
                                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                                }
                                val = my_lds[0];
                            }
                            if (t256 == 0 && active)
                                hc.injection_out[static_cast<std::size_t>(r) * static_cast<std::size_t>(inj_n) + static_cast<std::size_t>(c)] = val;
                            if (base_t + inj_ctas * 4 < inj_tasks)
                                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        }
                    }
                }
            }
            else
            {
                fallbackHCDownPrefix1024(hc, sc, live, H, R, blocks4h, down_kb, raw_down_dst, lds_buf);
            }
            gridBarrier1024(sc.bar, grid_size, barrier_phase, true);
        }

        // =====================================================================
        // Phase 3: 60-CTA Parallel `P3a` (`live >= 4`: 1x L2 read 164 KB -> 5.76 KB `downP/R`)
        //          + 8-Wave 1-Pass 32-Col x 2-Half `slc`-Only + DPP `HC_Up` + `ResidualRead`!
        // =====================================================================
        {
            const auto up = fast_cb::hoistUniformPlanes(hc.hc_up.quantised, static_cast<std::uint32_t>(4 * H));
            const std::uint8_t *wp = up.payload;
            const auto *ws = static_cast<const std::uint16_t *>(up.scales);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            const auto r_wp = fast_cb::makeSlcBufferRsrc(wp);
            const auto r_ws = fast_cb::makeSlcBufferRsrc(ws);
#endif
            const bool use_fast_up = (blocks_r <= 10);
            if (__builtin_expect(use_fast_up, 1))
            {
                const int ch_begin = (bid * H) / gdim;
                const int ch_end = ((bid + 1) * H) / gdim;

                // Disjoint 13.9 KB LDS layout:
                auto *lds_p = reinterpret_cast<std::int8_t *>(lds_buf);
                auto *lds_r = reinterpret_cast<std::int8_t *>(lds_buf + 640);
                const auto *lds_p_i4 = reinterpret_cast<const int4 *>(lds_p);
                const auto *lds_r_i4 = reinterpret_cast<const int4 *>(lds_r);
                float *lds_ps = lds_buf + 1280;
                float *lds_rs = lds_buf + 1360;
                float *lds_logits = lds_buf + 1440;

                // Step 3a: 60-CTA parallel fold + /4-SiLU + TwoTermQ8 -> L2-hot `sc.downP/R/meta` (ALL M = 1..16!).
                // Every block of `live * blocks_r` executes ONCE across the chip (1x L2 read instead of 60x!).
                {
                    const int all_blks = live * blocks_r;
                    const int sg = tid >> 5;   // 0..31
                    const int wl = tid & 31;   // 0..31
                    const float *down_partials_in = fast_cb::uniformPtr(sc.hcDownPartials());
                    for (int b = bid + sg * gdim; b < all_blks; b += gdim * 32)
                    {
                        const std::size_t off =
                            static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                        float raw;
                        if (__builtin_expect(fast_q8_down, 1))
                        {
                            // Exact `(b / 10)` for `b < 160` (`M <= 16`): `(b * 6554) >> 16`.
                            const int r_idx = static_cast<int>((static_cast<unsigned>(b) * 6554u) >> 16u);
                            const int col_idx = (b - r_idx * 10) * 32 + wl;
                            const float *pp = down_partials_in +
                                              static_cast<std::size_t>(r_idx) * (16u * 320u) +
                                              static_cast<std::size_t>(col_idx);
                            raw = 0.0f;
#pragma unroll
                            for (int pi = 0; pi < 16; pi += 4)
                            {
                                float v0 = __uint_as_float(fast_cb::loadG32<false>(pp + static_cast<std::size_t>(pi + 0) * 320u));
                                float v1 = __uint_as_float(fast_cb::loadG32<false>(pp + static_cast<std::size_t>(pi + 1) * 320u));
                                float v2 = __uint_as_float(fast_cb::loadG32<false>(pp + static_cast<std::size_t>(pi + 2) * 320u));
                                float v3 = __uint_as_float(fast_cb::loadG32<false>(pp + static_cast<std::size_t>(pi + 3) * 320u));
#if defined(__HIP_DEVICE_COMPILE__)
                                asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
#endif
                                raw = device_fp32_contract::add(raw, v0);
                                raw = device_fp32_contract::add(raw, v1);
                                raw = device_fp32_contract::add(raw, v2);
                                raw = device_fp32_contract::add(raw, v3);
                            }
                            if (hc.raw_down_out)
                                hc.raw_down_out[off] = raw;
                        }
                        else
                        {
                            raw = __uint_as_float(fast_cb::loadG32<false>(raw_down_dst + off));
                        }
                        const float scaled = raw * 0.25f;
                        const float value = scaled * (1.0f / (1.0f + expf(-scaled)));
                        if (hc.activated_down_out)
                            hc.activated_down_out[off] = value;
                        if (__builtin_expect(!isfinite(value), 0))
                            __builtin_trap();
                        if constexpr (TwoTermUp)
                        {
                            quantizeTwoTermBlock32ToGlobal(value, sc, b, wl);
                        }
                        else
                        {
                            quantizeBlock32Exact<false>(value, sc.downP(), sc.downPMeta(), off, static_cast<std::size_t>(b));
                        }
                    }
                    gridBarrier1024(sc.bar, grid_size, barrier_phase, bid < all_blks);
                }

#pragma unroll 1
                for (int r_base = 0; r_base < live; r_base += 8)
                {
                    const int r_cnt = __builtin_amdgcn_readfirstlane(
                        (live - r_base < 8) ? (live - r_base) : 8);
                    const int total_blks = r_cnt * blocks_r;

                    // Single-step vectorized uint4 load of L2-hot 5.76 KB `downP/R/meta` -> LDS (`~0.2 us`).
                    {
                        const int total_u4 = total_blks * 2; // <= 160 <= 1024
                        if (tid < total_u4)
                        {
                            const auto *gp = reinterpret_cast<const uint4 *>(
                                sc.downP() + static_cast<std::size_t>(r_base * blocks_r) * 32u);
                            reinterpret_cast<uint4 *>(lds_p)[tid] = fast_cb::loadG4<false>(gp + tid);
                            if constexpr (TwoTermUp)
                            {
                                const auto *gr = reinterpret_cast<const uint4 *>(
                                    sc.downR() + static_cast<std::size_t>(r_base * blocks_r) * 32u);
                                reinterpret_cast<uint4 *>(lds_r)[tid] = fast_cb::loadG4<false>(gr + tid);
                            }
                        }
                        if (tid < total_blks)
                        {
                            lds_ps[tid] = sc.downPMeta()[r_base * blocks_r + tid].x;
                            if constexpr (TwoTermUp)
                                lds_rs[tid] = sc.downRMeta()[r_base * blocks_r + tid].x;
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    // Step 3b: 12-Wave (4 branches x 3 col16 waves) 16-Col x 4-Row-Group `slc`-Only (ZERO DPP!):
                    //   4x hardware wave-coalesced 1.00x HBM2, HALF the LDS reads (only 2 rows/lane!),
                    //   ZERO `vmcnt(0)` loop-header stall (`load(0); load(1)` pre-primed -> true `vmcnt(3)`!).
#pragma unroll 1
                    for (int c0 = ch_begin; c0 < ch_end; c0 += 64)
                    {
                        const int chunk_ch = __builtin_amdgcn_readfirstlane(
                            (ch_end - c0 < 64) ? (ch_end - c0) : 64);
                        const int branch = __builtin_amdgcn_readfirstlane(tid >> 8);        // 0..3 (wave-uniform!)
                        const int w_in_br = __builtin_amdgcn_readfirstlane((tid >> 6) & 3); // 0..3 (4 x 16 = 64 ch!)
                        if ((w_in_br << 4) < chunk_ch && r_cnt > 0 && blocks_r > 0)
                        {
                            const int lane = tid & 63;
                            const int col_loc = lane & 15; // 0..15 (16 contiguous cols -> 512 B, 4x wave-dedup!)
                            const int r_grp = lane >> 4;   // 0..3 (owns rows r_grp and r_grp + 4!)
                            const int lc = (w_in_br << 4) + col_loc;
                            if (lc < chunk_ch)
                            {
                                const int ch = c0 + lc;
                                const int col = branch * H + ch;
                                const bool has_r0 = (r_grp < r_cnt);
                                const bool has_r1 = (r_grp + 4 < r_cnt);
                                const int rr0 = has_r0 ? r_grp : 0;
                                const int rr1 = has_r1 ? (r_grp + 4) : 0;
                                auto loadUp = [&](int bk, uint4 &w0, uint4 &w1, std::uint16_t &sv) __attribute__((always_inline)) {
                                    const std::uint32_t lin =
                                        static_cast<std::uint32_t>(bk) * up.n + static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                                    w0 = fast_cb::loadBufSlc4(r_wp, lin << 5u);
                                    w1 = fast_cb::loadBufSlc4(r_wp, (lin << 5u) | 16u);
                                    sv = fast_cb::loadBufSlc16(r_ws, lin << 1u);
#else
                                    const std::uint32_t boff = lin << 5u;
                                    w0 = fast_cb::loadG4<true>(wp + boff);
                                    w1 = fast_cb::loadG4<true>(wp + boff + 16u);
                                    sv = fast_cb::loadG16<false>(ws + lin);
#endif
                                };
                                float sp0 = 0.0f, sr0 = 0.0f;
                                float sp1 = 0.0f, sr1 = 0.0f;
                                const int up_kb = TwoTermUp ? 1 : __builtin_amdgcn_readfirstlane(
                                    (hc.hc_up.k_partitions < 1) ? 1
                                                                : ((hc.hc_up.k_partitions > blocks_r) ? blocks_r : hc.hc_up.k_partitions));
                                const int up_bpp = TwoTermUp ? blocks_r : __builtin_amdgcn_readfirstlane((blocks_r + up_kb - 1) / up_kb);
                                int in_p = 0;
                                auto consumeRow = [&](int rr, int bk, const uint4 &w0, const uint4 &w1, float ws_f,
                                                      float &sp, float &sr, bool fold_part) __attribute__((always_inline)) {
                                    const int lidx = rr * blocks_r + bk;
                                    const float ps = lds_ps[lidx];
                                    const int4 pa0 = lds_p_i4[lidx * 2];
                                    const int4 pa1 = lds_p_i4[lidx * 2 + 1];
                                    int dp = 0;
                                    dp = rocm_integer_contract::signedDot4(pa0.x, static_cast<int>(w0.x), dp);
                                    dp = rocm_integer_contract::signedDot4(pa0.y, static_cast<int>(w0.y), dp);
                                    dp = rocm_integer_contract::signedDot4(pa0.z, static_cast<int>(w0.z), dp);
                                    dp = rocm_integer_contract::signedDot4(pa0.w, static_cast<int>(w0.w), dp);
                                    dp = rocm_integer_contract::signedDot4(pa1.x, static_cast<int>(w1.x), dp);
                                    dp = rocm_integer_contract::signedDot4(pa1.y, static_cast<int>(w1.y), dp);
                                    dp = rocm_integer_contract::signedDot4(pa1.z, static_cast<int>(w1.z), dp);
                                    dp = rocm_integer_contract::signedDot4(pa1.w, static_cast<int>(w1.w), dp);
                                    const float term_p = device_native_quantised_contract::singleScaleBlock(dp, ws_f, ps);
                                    if constexpr (TwoTermUp)
                                    {
                                        (void)fold_part;
                                        sp = device_fp32_contract::add(sp, term_p);
                                        const float rs = lds_rs[lidx];
                                        const int4 ra0 = lds_r_i4[lidx * 2];
                                        const int4 ra1 = lds_r_i4[lidx * 2 + 1];
                                        int dq = 0;
                                        dq = rocm_integer_contract::signedDot4(ra0.x, static_cast<int>(w0.x), dq);
                                        dq = rocm_integer_contract::signedDot4(ra0.y, static_cast<int>(w0.y), dq);
                                        dq = rocm_integer_contract::signedDot4(ra0.z, static_cast<int>(w0.z), dq);
                                        dq = rocm_integer_contract::signedDot4(ra0.w, static_cast<int>(w0.w), dq);
                                        dq = rocm_integer_contract::signedDot4(ra1.x, static_cast<int>(w1.x), dq);
                                        dq = rocm_integer_contract::signedDot4(ra1.y, static_cast<int>(w1.y), dq);
                                        dq = rocm_integer_contract::signedDot4(ra1.z, static_cast<int>(w1.z), dq);
                                        dq = rocm_integer_contract::signedDot4(ra1.w, static_cast<int>(w1.w), dq);
                                        sr = device_fp32_contract::add(
                                            sr, device_native_quantised_contract::singleScaleBlock(dq, ws_f, rs));
                                    }
                                    else
                                    {
                                        sr = device_fp32_contract::add(sr, term_p);
                                        if (fold_part)
                                        {
                                            sp = device_fp32_contract::add(sp, sr);
                                            sr = 0.0f;
                                        }
                                    }
                                };
                                auto consumeUp = [&](int bk, const uint4 &w0, const uint4 &w1, std::uint16_t sv) __attribute__((always_inline)) {
                                    const float ws_f = __half2float(__ushort_as_half(sv));
                                    bool fold_part = false;
                                    if constexpr (!TwoTermUp)
                                    {
                                        ++in_p;
                                        fold_part = (in_p == up_bpp || bk + 1 == blocks_r);
                                        if (fold_part)
                                            in_p = 0;
                                    }
                                    consumeRow(rr0, bk, w0, w1, ws_f, sp0, sr0, fold_part);
                                    if (r_cnt > 4)
                                        consumeRow(rr1, bk, w0, w1, ws_f, sp1, sr1, fold_part);
                                };

                                // Pre-primed 2-in-flight Ping-Pong A/B (ZERO `vmcnt(0)` at loop header -> true `vmcnt(3)`!).
#if defined(__GFX9__)
                                uint4 w0A{}, w1A{}, w0B{}, w1B{};
                                std::uint16_t sA = 0u, sB = 0u;
                                loadUp(0, w0A, w1A, sA);
                                int b = 0;
                                if (blocks_r > 1)
                                {
                                    loadUp(1, w0B, w1B, sB);
#pragma unroll 1
                                    for (; b + 3 < blocks_r; b += 2)
                                    {
                                        consumeUp(b, w0A, w1A, sA);
                                        loadUp(b + 2, w0A, w1A, sA);
                                        consumeUp(b + 1, w0B, w1B, sB);
                                        loadUp(b + 3, w0B, w1B, sB);
                                    }
                                    consumeUp(b, w0A, w1A, sA);
                                    if (b + 2 < blocks_r)
                                        loadUp(b + 2, w0A, w1A, sA);
                                    consumeUp(b + 1, w0B, w1B, sB);
                                    b += 2;
                                }
                                if (b < blocks_r)
                                    consumeUp(b, w0A, w1A, sA);
#else
#pragma unroll 1
                                for (int b = 0; b < blocks_r; ++b)
                                {
                                    uint4 w0A{}, w1A{};
                                    std::uint16_t sA = 0u;
                                    loadUp(b, w0A, w1A, sA);
                                    consumeUp(b, w0A, w1A, sA);
                                }
#endif

                                if (has_r0)
                                {
                                    const float v0 = TwoTermUp ? device_fp32_contract::add(sp0, sr0) : sp0;
                                    if (hc.read_logits_out)
                                    {
                                        const std::size_t row4 =
                                            static_cast<std::size_t>(r_base + r_grp) * static_cast<std::size_t>(4 * H);
                                        hc.read_logits_out[row4 + static_cast<std::size_t>(col)] = v0;
                                    }
                                    lds_logits[(r_grp * 4 + branch) * chunk_ch + lc] = v0;
                                }
                                if (has_r1)
                                {
                                    const float v1 = TwoTermUp ? device_fp32_contract::add(sp1, sr1) : sp1;
                                    if (hc.read_logits_out)
                                    {
                                        const std::size_t row4 =
                                            static_cast<std::size_t>(r_base + r_grp + 4) * static_cast<std::size_t>(4 * H);
                                        hc.read_logits_out[row4 + static_cast<std::size_t>(col)] = v1;
                                    }
                                    lds_logits[((r_grp + 4) * 4 + branch) * chunk_ch + lc] = v1;
                                }
                            }
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                        // Parallel 1-step ResidualRead -> mixed_out (r_cnt * chunk_ch <= 512 <= 1024 threads!).
                        const int total_out = r_cnt * chunk_ch;
                        if (tid < total_out)
                        {
                            const int r = tid / chunk_ch;
                            const int lc = tid - r * chunk_ch;
                            const int ch = c0 + lc;
                            const int row = r_base + r;
                            const std::size_t row4 = static_cast<std::size_t>(row) * static_cast<std::size_t>(4 * H);
                            const float *norm_row = hc.normalized_out + row4 + static_cast<std::size_t>(ch);
                            float n0 = __uint_as_float(fast_cb::loadG32<false>(norm_row));
                            float n1 = __uint_as_float(fast_cb::loadG32<false>(norm_row + static_cast<std::size_t>(H)));
                            float n2 = __uint_as_float(fast_cb::loadG32<false>(norm_row + static_cast<std::size_t>(2 * H)));
                            float n3 = __uint_as_float(fast_cb::loadG32<false>(norm_row + static_cast<std::size_t>(3 * H)));
#if defined(__HIP_DEVICE_COMPILE__)
                            asm volatile("" : "+v"(n0), "+v"(n1), "+v"(n2), "+v"(n3));
#endif
                            float mixed = 0.0f;
                            mixed = appendReadBranch0ULP(mixed, lds_logits[(r * 4 + 0) * chunk_ch + lc], n0);
                            mixed = appendReadBranch0ULP(mixed, lds_logits[(r * 4 + 1) * chunk_ch + lc], n1);
                            mixed = appendReadBranch0ULP(mixed, lds_logits[(r * 4 + 2) * chunk_ch + lc], n2);
                            mixed = appendReadBranch0ULP(mixed, lds_logits[(r * 4 + 3) * chunk_ch + lc], n3);
                            mixed *= 0.25f;
                            hc.mixed_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(H) +
                                         static_cast<std::size_t>(ch)] = mixed;
                        }
                        if (c0 + 64 < ch_end)
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                    if (r_base + 8 < live)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
            else
            {
                fallbackHCUpPrefix1024<TwoTermUp>(hc, sc, live, H, R, blocks_r, raw_down_dst, barrier_phase);
            }
            gridBarrier1024(sc.bar, grid_size, barrier_phase, true);

            if constexpr (WriteGlobalMixedQ8)
            {
                const int h_blks = H >> 5;
                const int total_h_blks = live * h_blks;
                const int sg = tid >> 5;
                const int wl = tid & 31;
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
                gridBarrier1024(sc.bar, grid_size, barrier_phase, bid < total_h_blks);
            }
        }
        barrier_phase = __builtin_amdgcn_readfirstlane(barrier_phase);
    }

    /**
     * @brief Zero-`workgroupJoin` 4-wave (`waves 4..7`, `256` threads) exact 0-ULP FP32 Injection
     *        matching `floating_projection_native::row<8>` bit-for-bit!
     *
     * Runs 100% concurrently with zero-LDS phases (`GDN Phase 6b GatedRMSNorm`, `QSA Phase 5 NormRoPE`)
     * using a 257-float LDS scratch slot (`lds_inj[256]` must be zero-initialized before entry).
     */
    __device__ __forceinline__ void runDeferredFP32Injection4Wave1024(
        const VerifierHCPrefixArgs &hc,
        int live,
        float *lds_inj) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        const int bid = static_cast<int>(blockIdx.x);
        const int tid = static_cast<int>(threadIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;
        if (wave < 4 || wave >= 8 || bid >= (live << 2) ||
            hc.injection_out == nullptr || hc.injection.encoding != WeightEncoding::FP32)
        {
            return;
        }
        const int w4 = wave - 4; // 0..3
        const int t256 = (w4 << 6) | lane;
        const int r = bid >> 2;
        const int c = bid & 3;
        const float *x_g = fast_cb::uniformPtr(hc.normalized_out + static_cast<std::size_t>(r) * 10240u);
        const float *w_g = fast_cb::uniformPtr(
            static_cast<const float *>(hc.injection.floating_weights) + static_cast<std::size_t>(c) * 10240u);
        // Ping-Pong 4+4 L2-cached overlap hides HBM2/L2 latency across all 10x 1024-float chunks
        // while keeping x_g (4x shared across c=0..3) and w_g (8x shared across r=0..7) hot in L2!
        auto ld4 = [&](int base,
                       float &x0, float &x1, float &x2, float &x3,
                       float &w0, float &w1, float &w2, float &w3) __attribute__((always_inline)) {
            x0 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + 0 * 256 + t256));
            w0 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + 0 * 256 + t256));
            x1 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + 1 * 256 + t256));
            w1 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + 1 * 256 + t256));
            x2 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + 2 * 256 + t256));
            w2 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + 2 * 256 + t256));
            x3 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + 3 * 256 + t256));
            w3 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + 3 * 256 + t256));
        };
        float partial = 0.0f;
        float xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3;
        float xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3;
        ld4(0, xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
#pragma unroll 1
        for (int base = 0; base < 8192; base += 2048)
        {
            ld4(base + 1024, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
            partial += xa0 * wa0;
            partial += xa1 * wa1;
            partial += xa2 * wa2;
            partial += xa3 * wa3;
            ld4(base + 2048, xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
            partial += xb0 * wb0;
            partial += xb1 * wb1;
            partial += xb2 * wb2;
            partial += xb3 * wb3;
        }
        ld4(9216, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
        partial += xa0 * wa0;
        partial += xa1 * wa1;
        partial += xa2 * wa2;
        partial += xa3 * wa3;
        partial += xb0 * wb0;
        partial += xb1 * wb1;
        partial += xb2 * wb2;
        partial += xb3 * wb3;
        lds_inj[t256] = partial;
        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        unsigned arr = 0u;
        if (lane == 0)
            arr = atomicAdd(reinterpret_cast<std::uint32_t *>(lds_inj + 256), 1u);
        if (__builtin_amdgcn_readfirstlane(arr) == 3u)
        {
            float v = (lds_inj[lane] + lds_inj[lane + 128]) + (lds_inj[lane + 64] + lds_inj[lane + 192]);
#pragma unroll
            for (unsigned stride = 32u; stride > 0u; stride >>= 1u)
            {
                const float partner = __shfl_down(v, stride, 64);
                if (static_cast<unsigned>(lane) < stride)
                    v += partner;
            }
            if (lane == 0)
                hc.injection_out[static_cast<std::size_t>(r) * 4u + static_cast<std::size_t>(c)] = v;
        }
#else
        (void)hc; (void)live; (void)lds_inj;
#endif
    }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    /**
     * @brief Exact 0-ULP 8-lane Q8_0 quad quantizer omitting the unused `meta.y` sum field.
     *        Used strictly for `P1` `normQ8` feeding symmetric `Q8_0` (`codebook_id = 19`) `HC_Down`.
     */
    __device__ __forceinline__ void quantizeQuad8LaneNoSumExact(
        float4 v,
        std::int8_t *dst_q8_quad,
        float2 *dst_meta,
        std::size_t blk_off,
        int lane8) noexcept
    {
#if defined(__gfx906__)
        const float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.z)), fmaxf(fabsf(v.y), fabsf(v.w)));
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
        const float scale = fastCanonicalQ8Scale(r);
        const float inv = 1.0f / scale;
        const int q0 = rocm::decode_equivalent::quantizeQ8(v.x, inv);
        const int q1 = rocm::decode_equivalent::quantizeQ8(v.y, inv);
        const int q2 = rocm::decode_equivalent::quantizeQ8(v.z, inv);
        const int q3 = rocm::decode_equivalent::quantizeQ8(v.w, inv);
        *reinterpret_cast<unsigned *>(dst_q8_quad) =
            (static_cast<unsigned>(q0) & 0xFFu) |
            ((static_cast<unsigned>(q1) & 0xFFu) << 8u) |
            ((static_cast<unsigned>(q2) & 0xFFu) << 16u) |
            ((static_cast<unsigned>(q3) & 0xFFu) << 24u);
        if (lane8 == 0)
            dst_meta[blk_off].x = scale;
#else
        quantizeQuad8LaneExact(v, dst_q8_quad, dst_meta, blk_off, lane8);
#endif
    }

    /**
     * @brief Exact 0-ULP 32-lane TwoTermQ8 quantizer packing primary (`[0..31]`) and residual
     *        (`[32..63]`) bytes into one 64-byte cache line per block plus `float2(p_scale, r_scale)`.
     *        Enables single-instruction `s_load_dwordx16` + `s_load_dwordx2` SMEM reads in `P3b_Up`.
     */
    __device__ __forceinline__ void quantizeTwoTermInterleaved64B(
        float value,
        std::int8_t *pr_base,
        float2 *meta_base,
        int blk_idx,
        int wl) noexcept
    {
        const float maximum = max32Prefix1024(fabsf(value));
        const float p_scale = fastCanonicalQ8Scale(maximum);
        const int p_q = rocm::decode_equivalent::quantizeQ8(value, 1.0f / p_scale);
        {
            const unsigned b0 = static_cast<unsigned>(p_q) & 0xFFu;
            const unsigned b1 = static_cast<unsigned>(__builtin_amdgcn_mov_dpp(p_q, 0xB1, 0xF, 0xF, true)) & 0xFFu;
            const unsigned b2 = static_cast<unsigned>(__builtin_amdgcn_mov_dpp(p_q, 0x4E, 0xF, 0xF, true)) & 0xFFu;
            const unsigned b3 = static_cast<unsigned>(__builtin_amdgcn_mov_dpp(p_q, 0x1B, 0xF, 0xF, true)) & 0xFFu;
            if ((wl & 3) == 0)
                *reinterpret_cast<unsigned *>(pr_base + static_cast<std::size_t>(blk_idx) * 64u + wl) =
                    b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
        const float residual = device_fp32_contract::add(
            value, -device_fp32_contract::multiply(p_scale, static_cast<float>(p_q)));
        if (__builtin_expect(!isfinite(residual), 0))
            __builtin_trap();
        const float r_max = max32Prefix1024(fabsf(residual));
        const float r_scale = fastCanonicalQ8Scale(r_max);
        const int r_q = rocm::decode_equivalent::quantizeQ8(residual, 1.0f / r_scale);
        {
            const unsigned b0 = static_cast<unsigned>(r_q) & 0xFFu;
            const unsigned b1 = static_cast<unsigned>(__builtin_amdgcn_mov_dpp(r_q, 0xB1, 0xF, 0xF, true)) & 0xFFu;
            const unsigned b2 = static_cast<unsigned>(__builtin_amdgcn_mov_dpp(r_q, 0x4E, 0xF, 0xF, true)) & 0xFFu;
            const unsigned b3 = static_cast<unsigned>(__builtin_amdgcn_mov_dpp(r_q, 0x1B, 0xF, 0xF, true)) & 0xFFu;
            if ((wl & 3) == 0)
                *reinterpret_cast<unsigned *>(pr_base + static_cast<std::size_t>(blk_idx) * 64u + 32u + wl) =
                    b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
        if (wl == 0)
            meta_base[blk_idx] = make_float2(p_scale, r_scale);
    }

    /** @brief Uniform `address_space(4)` constant pointer conversion for GFX9 scalar K$ loads. */
    __device__ __forceinline__ const std::uint8_t __attribute__((address_space(4))) *toPrefixSmemPtr(
        const void *p) noexcept
    {
        return reinterpret_cast<const std::uint8_t __attribute__((address_space(4))) *>(
            reinterpret_cast<std::uintptr_t>(
                fast_cb::uniformPtr(reinterpret_cast<const std::uint8_t *>(p))));
    }

    /** @brief SGPR-src0 `v_dot4_i32_i8` avoiding vector broadcast copies and saving VGPRs. */
    __device__ __forceinline__ int prefixSignedDot4SV(std::uint32_t s_a, std::uint32_t v_b, int acc) noexcept
    {
        int out;
        __asm__("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(out) : "s"(s_a), "v"(v_b), "v"(acc));
        return out;
    }
#endif

    /**
     * @brief L1I-compact, 100%-0-ULP, pure-SLC (`aux=2`) + scalar-K$ (`s_load_dwordx16`) MI50
     *        HyperConnection Prefix for canonical QFN grouped verification (`M <= 8`, `H = 2560`,
     *        `R = 320`, `down_kb = 16`, `gdim = 60`, `TwoTermQ8` `Q8_0` HC_Down/Up, `Absent` or
     *        `FP32 [4, 10240]` injection, `read_logits_out == null`).
     *
     * Key micro-architectural invariants (`V <= 45, S <= 84, PRIV = 0` on `gfx906`):
     *   - **P1 (`do_norm` CTAs `0..4*live-1`):** `rvu`/`bvu` loaded before cold `branch_gain`,
     *     `SLC` `buffer_store_dwordx4` for write-once `trunk_out` (preserves 4 MB L2 for hot
     *     `normalized_out`/`normQ8`), `quantizeQuad8LaneNoSumExact` (symmetric `Q8_0` omits `meta.y`).
     *   - **P1 idle CTAs (`4*live..59`):** cooperatively preload `1.000x` even-pair `HC_Down`
     *     FP16 scales (`lds_p2sc`) + `K = 10` payload blocks (`lds_p2pay`, `27.5 KB`) via `SLC`
     *     plus `j = 10..12` in flight across `Bar1` (`drain_vm = do_norm && wave < 10`).
     *   - **P2 (`HC_Down`):** 12-wave lockstep `2L/col` `Pipe=4` `SLC` with scalar `soffset`
     *     (`10,240 B`/block) and LDS-cached `HC_Down` FP16 scales (`3,520 B`).
     *   - **P3a (`Fold + /4-SiLU + TwoTermQ8`):** runs on high-priority `waves 0..1` while idle
     *     `waves 2..15` preload `1.000x` even-pair `HC_Up` FP16 scales (`lds_p3sc`); writes
     *     64B-aligned interleaved `(P, R)` + `float2(ps, rs)` (`5,760 B <= 10,240 B * row_cap`)
     *     into dead `sc.normQ8()` (`Bar2` drains all `P2` readers before reuse).
     *   - **P3b (`HC_Up + ResidualRead`):** eliminates `P3b_StageTTQ8` and all `ds_read_b128`
     *     broadcasts via `s_dcache_inv` (`Bar3`) + `2x s_load_dwordx16` + `2x s_load_dwordx2`
     *     into `v_dot4_i32_i8 v, s, v, v` (`Pipe=2` `ld(1)` hoisted, scalar `soffset` `327,680 B`).
     *     Idle `waves 12..15` concurrently preload `normalized_out` into free `lds_raw[0..5632)`.
     *   - **P3c (`WriteGlobalMixedQ8`):** 8-lane `loadG4` + `quantizeQuad8LaneExact` when
     *     `!MoEMixedReciprocal` (exact `mixed_q8` and `mixed_meta.{x,y}`) with wave-uniform drain.
     */
    template <bool WriteGlobalMixedQ8 = false, bool MoEMixedReciprocal = false,
              bool DeferFP32Injection = false, bool WriteMixedHalf2 = false>
    __device__ __forceinline__ void executeVerifierHCPrefix1024Compact8(
        const VerifierHCPrefixArgs &hc,
        const VerifierHCScratch &sc,
        int live,
        float *lds_buf, // >= kPrefix1024LdsFloats (15,360 floats = 61,440 B)
        unsigned &barrier_phase) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        using U2 = std::uint32_t __attribute__((ext_vector_type(2)));
        using U4 = std::uint32_t __attribute__((ext_vector_type(4)));
        using U16 = std::uint32_t __attribute__((ext_vector_type(16)));
        using SmemU2 = const U2 __attribute__((address_space(4))) *;
        using SmemU16 = const U16 __attribute__((address_space(4))) *;

        constexpr int H = 2560;
        constexpr int kGrid = 60;
        constexpr int kP1IdleBlocks = 10;
        constexpr std::uint32_t kLdsBytes = static_cast<std::uint32_t>(kPrefix1024LdsFloats) * sizeof(float);
        constexpr std::uint32_t kP2ScOff = 12288u;   // 20 * 44 * 4 = 3,520 B -> ends 15,808
        constexpr std::uint32_t kP2PayOff = 15872u;  // 10 * 172 * 16 = 27,520 B -> ends 43,392
        constexpr std::uint32_t kP3OutOff = 5760u;   // 8 * 4 * 44 * 4 = 5,632 B -> ends 11,392
        constexpr std::uint32_t kP3ScOff = 11392u;   // 40 * 22 * 4 = 3,520 B -> ends 14,912
        static_assert(10240u + 1280u <= kP2ScOff, "P2 normQ8/normMeta overlaps lds_p2sc");
        static_assert(kP2ScOff + 20u * 44u * 4u <= kP2PayOff, "lds_p2sc overlaps lds_p2pay");
        static_assert(kP2PayOff + static_cast<std::uint32_t>(kP1IdleBlocks) * 172u * 16u <= kLdsBytes,
                      "lds_p2pay exceeds kPrefix1024LdsFloats");
        static_assert(8u * 4u * 44u * 4u <= kP3OutOff, "P3b lnorm overlaps lout");
        static_assert(kP3OutOff + 8u * 4u * 44u * 4u <= kP3ScOff, "P3b lout overlaps lds_p3sc");
        static_assert(kP3ScOff + 40u * 22u * 4u <= kLdsBytes, "P3b lds_p3sc exceeds kPrefix1024LdsFloats");
        static_assert(80u * 64u + 80u * 8u <= 4u * static_cast<std::uint32_t>(H),
                      "Packed TwoTermQ8 PR+meta must fit inside 1-row sc.normQ8() (10,240 B)");

        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6); // 0..15
        const int lane = tid & 63;
        auto *lds_raw = reinterpret_cast<std::uint8_t *>(lds_buf);
        auto *lds_p2sc = reinterpret_cast<std::uint16_t *>(lds_raw + kP2ScOff);
        auto *lds_p3sc = reinterpret_cast<std::uint16_t *>(lds_raw + kP3ScOff);

        const int pc0 = __builtin_amdgcn_readfirstlane((bid * 5120) / kGrid);
        const int pc1 = __builtin_amdgcn_readfirstlane(((bid + 1) * 5120) / kGrid);
        const int pc_cnt = pc1 - pc0; // 85 or 86
        const int pc0_ev = pc0 & ~1;
        const int n_pairs = ((pc1 + 1) >> 1) - (pc0_ev >> 1); // 43 or 44
        const int tot_p2p = n_pairs * 20;
        const int p2_sc_bias = pc0 & 1;
        const int total_branches = live << 2;
        const bool do_norm = (bid < total_branches);
        const auto r_dws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_down.quantised.scales));
        const auto r_dwp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_down.quantised.payload));

        uint4 p1_w0{}, p1_w1{}, p1_w2{};
        bool p2_has_lds_pay = false;

        // =====================================================================
        // Phase 1: Single-Pass 640-Quad BranchRMSNorm (CTAs 0..4*live-1)
        //          || Idle-CTA 1.000x SLC Preload of HC_Down Scales + j=0..12
        // =====================================================================
        if (do_norm)
        {
            const std::size_t norm_base = static_cast<std::size_t>(bid) * 2560u;
            const int row = bid >> 2;
            const int branch = bid & 3;
            const float *branch_gain = fast_cb::uniformPtr(
                hc.norm_gain + static_cast<std::size_t>(branch) * 2560u);
            float *lds_vals = lds_buf + 256; // [1024..11264) < kP2ScOff
            uint4 gu{};
            float4 p4{};
            if (tid < 640)
            {
                if (hc.has_previous_write)
                {
                    const uint4 rvu = fast_cb::loadG4<false>(
                        fast_cb::uniformPtr(hc.prev_write_residual + norm_base) + (tid << 2));
                    const uint4 bvu = fast_cb::loadG4<false>(
                        fast_cb::uniformPtr(hc.prev_write_block + static_cast<std::size_t>(row) * 2560u) + (tid << 2));
                    const float gate = qwen4exp::branch_norm_native::residualGate(
                        __uint_as_float(__builtin_amdgcn_readfirstlane(
                            fast_cb::loadG32<false>(hc.prev_write_gates + bid))));
                    p4.x = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.x), gate, __uint_as_float(bvu.x));
                    p4.y = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.y), gate, __uint_as_float(bvu.y));
                    p4.z = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.z), gate, __uint_as_float(bvu.z));
                    p4.w = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.w), gate, __uint_as_float(bvu.w));
                    // SLC store (aux=2): trunk_out is consumed by the next layer (after 18-45 MB weights
                    // evict L2), so bypassing L2 retains normalized_out & normQ8 for this layer.
                    const auto r_trk = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.trunk_out + norm_base));
                    const U4 pv{__float_as_uint(p4.x), __float_as_uint(p4.y),
                                __float_as_uint(p4.z), __float_as_uint(p4.w)};
                    __builtin_amdgcn_raw_buffer_store_b128(pv, r_trk, static_cast<std::uint32_t>(tid << 4), 0, 2);
                }
                else
                {
                    const uint4 svu = fast_cb::loadG4<false>(
                        fast_cb::uniformPtr(hc.trunk_out + norm_base) + (tid << 2));
                    p4 = make_float4(__uint_as_float(svu.x), __uint_as_float(svu.y),
                                     __uint_as_float(svu.z), __uint_as_float(svu.w));
                }
                reinterpret_cast<float4 *>(lds_vals)[tid] = p4;
                // Issue cold branch_gain load after hot rvu/bvu so LDS write isn't delayed by gain miss.
                gu = fast_cb::loadG4<false>(branch_gain + (tid << 2));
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
                const float inv = qwen4exp::branch_norm_native::normalizationInverse(lds_buf[0], 2560, hc.hc_eps);
                float4 n4{};
                n4.x = qwen4exp::branch_norm_native::normalizedElement(p4.x, inv, __uint_as_float(gu.x));
                n4.y = qwen4exp::branch_norm_native::normalizedElement(p4.y, inv, __uint_as_float(gu.y));
                n4.z = qwen4exp::branch_norm_native::normalizedElement(p4.z, inv, __uint_as_float(gu.z));
                n4.w = qwen4exp::branch_norm_native::normalizedElement(p4.w, inv, __uint_as_float(gu.w));
                reinterpret_cast<float4 *>(hc.normalized_out + norm_base)[tid] = n4;
                quantizeQuad8LaneNoSumExact(
                    n4, sc.normQ8() + norm_base + static_cast<std::size_t>(tid << 2),
                    sc.normMeta(), (norm_base >> 5) + static_cast<std::size_t>(tid >> 3), tid & 7);
            }
        }
        else
        {
            if (tid < tot_p2p)
            {
                int jj = (n_pairs == 43) ? ((tid * 1525) >> 16) : ((tid * 1490) >> 16);
                int pp = tid - jj * n_pairs;
                if (pp < 0) { --jj; pp += n_pairs; }
                const int pc = pc0_ev + (pp << 1);
                const int part = ((pc >> 5) * 6554) >> 16;
                const int col = pc - part * 320;
                reinterpret_cast<std::uint32_t *>(lds_p2sc)[jj * 44 + pp] =
                    fast_cb::loadBufSlc32(r_dws, (static_cast<std::uint32_t>(part * 20 + jj) * 320u +
                                                  static_cast<std::uint32_t>(col)) << 1u);
            }
            {
                auto *lp2 = reinterpret_cast<uint4 *>(lds_raw + kP2PayOff);
                const int row_u4 = pc_cnt << 1; // 170 or 172
                const int tot_u4 = kP1IdleBlocks * row_u4; // 1700 or 1720 (<= 2 per thread)
                uint4 t0{}, t1{};
                int o0 = -1, o1 = -1;
                auto issuePay = [&](int idx, uint4 &dst, int &oo) __attribute__((always_inline)) {
                    if (idx < tot_u4)
                    {
                        int jj = (row_u4 == 170) ? ((idx * 386) >> 16) : ((idx * 382) >> 16);
                        int rem = idx - jj * row_u4;
                        if (rem < 0) { --jj; rem += row_u4; }
                        else if (rem >= row_u4) { ++jj; rem -= row_u4; }
                        const int pc = pc0 + (rem >> 1);
                        const int part = ((pc >> 5) * 6554) >> 16;
                        const int col = pc - part * 320;
                        dst = fast_cb::loadBufSlc4(
                            r_dwp,
                            ((static_cast<std::uint32_t>(part * 20 + jj) * 320u +
                              static_cast<std::uint32_t>(col)) << 5u) |
                                (static_cast<std::uint32_t>(rem & 1) << 4u));
                        oo = jj * 172 + rem;
                    }
                };
                issuePay(tid, t0, o0);
                issuePay(tid + 1024, t1, o1);
                if (o0 >= 0) lp2[o0] = t0;
                if (o1 >= 0) lp2[o1] = t1;
                p2_has_lds_pay = true;
            }
            if (wave < 12)
            {
                const int wc = __builtin_amdgcn_readfirstlane(wave >> 2);
                const int wr = __builtin_amdgcn_readfirstlane((live > 2) ? (wave & 3) : ((wave + wc) & 3));
                const int r0 = wr << 1, lc = lane >> 1, hp = lane & 1, pc_loc = (wc << 5) + lc;
                if (r0 < live && pc_loc < pc_cnt)
                {
                    const int pc = pc0 + pc_loc;
                    const int part = ((pc >> 5) * 6554) >> 16;
                    const int col = pc - part * 320;
                    const std::uint32_t vb =
                        ((static_cast<std::uint32_t>(part * 20 + kP1IdleBlocks) * 320u +
                          static_cast<std::uint32_t>(col)) << 5u) |
                        (static_cast<std::uint32_t>(hp) << 4u);
                    const U4 x0 = __builtin_amdgcn_raw_buffer_load_b128(r_dwp, vb, 0u, 2);
                    const U4 x1 = __builtin_amdgcn_raw_buffer_load_b128(r_dwp, vb, 10240u, 2);
                    const U4 x2 = __builtin_amdgcn_raw_buffer_load_b128(r_dwp, vb, 20480u, 2);
                    p1_w0 = make_uint4(x0[0], x0[1], x0[2], x0[3]);
                    p1_w1 = make_uint4(x1[0], x1[1], x1[2], x1[3]);
                    p1_w2 = make_uint4(x2[0], x2[1], x2[2], x2[3]);
                }
            }
        }
        gridBarrier1024<false, true>(sc.bar, kGrid, barrier_phase, do_norm && (wave < 10));

        // =====================================================================
        // Phase 2: 100%-0-ULP Direct 12-Wave Lockstep SLC (`aux=2`) `Pipe=4`
        //          `HC_Down` with LDS-Broadcast FP16 Scales + Scalar `soffset`
        // =====================================================================
        {
            const int p_min = __builtin_amdgcn_readfirstlane(((pc0 >> 5) * 6554) >> 16);
            const int p_max = __builtin_amdgcn_readfirstlane((((pc1 - 1) >> 5) * 6554) >> 16);
            const int blk_base = p_min * 20;
            const int blk_cnt = (p_max - p_min + 1) * 20; // 20 or 40 blocks
            const int blk_u4 = blk_cnt << 1;              // 40 or 80
            const int total_u4 = live * blk_u4;
            const int total_sc = live * blk_cnt;
            uint4 sq4{};
            std::uint32_t ssc = 0u, ws_u = 0u;
            int jj = 0, pp = 0;
            if (tid < total_u4)
            {
                const int r = (blk_cnt == 20) ? ((tid * 1639) >> 16) : ((tid * 820) >> 16);
                sq4 = fast_cb::loadG4<false>(
                    reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.normQ8())) +
                    r * 640 + (blk_base << 1) + (tid - r * blk_u4));
            }
            if (tid < total_sc)
            {
                const int r = (blk_cnt == 20) ? ((tid * 3277) >> 16) : ((tid * 1639) >> 16);
                ssc = fast_cb::loadG32<false>(
                    &(fast_cb::uniformPtr(sc.normMeta())[r * 320 + blk_base + (tid - r * blk_cnt)].x));
            }
            if (do_norm && tid < tot_p2p)
            {
                jj = (n_pairs == 43) ? ((tid * 1525) >> 16) : ((tid * 1490) >> 16);
                pp = tid - jj * n_pairs;
                if (pp < 0) { --jj; pp += n_pairs; }
                const int pc = pc0_ev + (pp << 1);
                const int part = ((pc >> 5) * 6554) >> 16;
                const int col = pc - part * 320;
                ws_u = fast_cb::loadBufSlc32(
                    r_dws, (static_cast<std::uint32_t>(part * 20 + jj) * 320u +
                            static_cast<std::uint32_t>(col)) << 1u);
            }
            if (tid < total_u4)
                reinterpret_cast<uint4 *>(lds_raw)[tid] = sq4;
            if (tid < total_sc)
                reinterpret_cast<float *>(lds_raw + 10240u)[tid] = __uint_as_float(ssc);
            if (do_norm && tid < tot_p2p)
                reinterpret_cast<std::uint32_t *>(lds_p2sc)[jj * 44 + pp] = ws_u;
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_raw);
            const float *lds_sc = reinterpret_cast<const float *>(lds_raw + 10240u);
            if (wave < 12)
            {
                const int wc = __builtin_amdgcn_readfirstlane(wave >> 2); // 0..2 (32 cols/wave)
                const int wr = __builtin_amdgcn_readfirstlane((live > 2) ? (wave & 3) : ((wave + wc) & 3));
                const int r0 = wr << 1;
                const int lc = lane >> 1;
                const int hp = lane & 1;
                const int pc_loc = (wc << 5) + lc;
                if (r0 < live && pc_loc < pc_cnt)
                {
                    const int r1 = (r0 + 1 < live) ? (r0 + 1) : r0;
                    const int rm = (hp == 0) ? r0 : r1;
                    const int pc = pc0 + pc_loc;
                    const int part = ((pc >> 5) * 6554) >> 16; // exact `pc / 320` for `pc < 5120`
                    const int col = pc - part * 320;
                    const int b_off = (part - p_min) * 20;
                    const int g_blk0 = part * 20;
                    const int sc_col = pc_loc + p2_sc_bias;
                    const std::uint32_t v_base =
                        ((static_cast<std::uint32_t>(g_blk0) * 320u + static_cast<std::uint32_t>(col)) << 5u) |
                        (static_cast<std::uint32_t>(hp) << 4u);
                    auto ld = [&](int j, uint4 &wv) __attribute__((always_inline)) {
                        const U4 v = __builtin_amdgcn_raw_buffer_load_b128(
                            r_dwp, v_base, static_cast<std::uint32_t>(j) * 10240u, 2);
                        wv = make_uint4(v[0], v[1], v[2], v[3]);
                    };
                    float acc = 0.0f;
                    auto cs = [&](int j, const uint4 &wv) __attribute__((always_inline)) {
                        const float wsf = __half2float(__ushort_as_half(lds_p2sc[j * 88 + sc_col]));
                        const int4 a0 = lds_q8_i4[((r0 * blk_cnt + b_off + j) << 1) + hp];
                        const int4 a1 = lds_q8_i4[((r1 * blk_cnt + b_off + j) << 1) + hp];
                        int d0 = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(wv.x), 0);
                        int d1 = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(wv.x), 0);
                        d0 = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(wv.y), d0);
                        d1 = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(wv.y), d1);
                        d0 = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(wv.z), d0);
                        d1 = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(wv.z), d1);
                        d0 = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(wv.w), d0);
                        d1 = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(wv.w), d1);
                        const int f0 = pairSumXor1Prefix(d0);
                        const int f1 = pairSumXor1Prefix(d1);
                        acc = device_fp32_contract::add(
                            acc, device_native_quantised_contract::singleScaleBlock(
                                     (hp != 0) ? f1 : f0, wsf, lds_sc[rm * blk_cnt + b_off + j]));
                    };
                    uint4 w0{}, w1{}, w2{}, w3{};
                    if (p2_has_lds_pay)
                    {
                        const auto *lp2 = reinterpret_cast<const uint4 *>(lds_raw + kP2PayOff);
                        const int lo = (pc_loc << 1) + hp;
                        w0 = p1_w0; w1 = p1_w1; w2 = p1_w2;
                        ld(kP1IdleBlocks + 3, w3);
#pragma unroll 1
                        for (int j = 0; j < kP1IdleBlocks; ++j)
                            cs(j, lp2[j * 172 + lo]);
                        cs(10, w0); ld(14, w0);
                        cs(11, w1); ld(15, w1);
                        cs(12, w2); ld(16, w2);
                        cs(13, w3); ld(17, w3);
                        cs(14, w0); ld(18, w0);
                        cs(15, w1); ld(19, w1);
                        cs(16, w2); cs(17, w3); cs(18, w0); cs(19, w1);
                    }
                    else
                    {
                        ld(0, w0); ld(1, w1); ld(2, w2); ld(3, w3);
#pragma unroll 1
                        for (int j = 0; j < 16; j += 4)
                        {
                            cs(j + 0, w0); ld(j + 4, w0);
                            cs(j + 1, w1); ld(j + 5, w1);
                            cs(j + 2, w2); ld(j + 6, w2);
                            cs(j + 3, w3); ld(j + 7, w3);
                        }
                        cs(16, w0); cs(17, w1); cs(18, w2); cs(19, w3);
                    }
                    if (r0 + hp < live)
                        sc.hcDownPartials()[static_cast<std::size_t>(rm) * 5120u + static_cast<std::size_t>(pc)] = acc;
                }
            }
        }
        gridBarrier1024<false, true>(sc.bar, kGrid, barrier_phase, wave < 12);

        // =====================================================================
        // Phase 3a: Priority `waves 0..1` 16-In-Flight Burst Fold + `/4-SiLU` +
        //           64B-Interleaved `TwoTermQ8` (in dead `sc.normQ8()`)
        //           || `waves 2..15` 1.000x SLC Preload of `HC_Up` FP16 Scales
        // =====================================================================
        const int ch0 = __builtin_amdgcn_readfirstlane((bid * H) / kGrid);
        const int ch1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / kGrid);
        const int n_ch = ch1 - ch0; // 42 or 43
        const int tot_k = n_ch * 4; // 168 or 172
        const int ch0_ev = ch0 & ~1;
        const int ch_pairs = ((ch1 + 1) >> 1) - (ch0_ev >> 1); // 21 or 22
        const int p3_sc_bias = ch0 & 1;
        const auto r_uws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_up.quantised.scales));
        const auto r_uwp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_up.quantised.payload));
        std::int8_t *pr_buf = sc.normQ8(); // dead after Bar2; 64B-aligned, [0..5120) PR, [5120..5760) float2(ps,rs)
        float2 *pr_meta = reinterpret_cast<float2 *>(sc.normQ8() + 5120u);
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
                    const int r = (b_idx * 6554) >> 16; // exact `b_idx / 10` for `b_idx < 80`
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
                    quantizeTwoTermInterleaved64B(val, pr_buf, pr_meta, b_idx, lane);
                }
            }
            else
            {
                const int tot_p = 40 * ch_pairs;
                auto doSc = [&](int it, int str) __attribute__((always_inline)) {
                    for (int idx = it; idx < tot_p; idx += str)
                    {
                        int tb = (ch_pairs == 21) ? ((idx * 3121) >> 16) : ((idx * 2979) >> 16);
                        int pp = idx - tb * ch_pairs;
                        if (pp < 0) { --tb; pp += ch_pairs; }
                        reinterpret_cast<std::uint32_t *>(lds_p3sc)[tb * 22 + pp] = fast_cb::loadBufSlc32(
                            r_uws, (static_cast<std::uint32_t>(tb >> 2) * 10240u +
                                    static_cast<std::uint32_t>((tb & 3) * H + ch0_ev + (pp << 1))) << 1u);
                    }
                };
                if constexpr (DeferFP32Injection)
                {
                    doSc(tid - 128, 896);
                }
                else
                {
                    // Reserve waves 4..7 for runDeferredFP32Injection4Wave1024 (uses lds_buf[0..256]).
                    if (wave < 4)
                        doSc(tid - 128, 640);
                    else if (wave >= 8)
                        doSc(tid - 384, 640);
                }
            }
            if constexpr (!DeferFP32Injection)
                runDeferredFP32Injection4Wave1024(hc, live, lds_buf);
            const bool drain_p3a =
                (wave < 2 && (bid + wave * kGrid) < all_r_blks) ||
                (!DeferFP32Injection && wave >= 4 && wave < 8 && bid < total_branches);
            // Invalidate scalar K$ (`InvScalarCache=true`) so P3b s_load_dwordx16 observes pr_buf/pr_meta.
            gridBarrier1024<true, true>(sc.bar, kGrid, barrier_phase, drain_p3a);
        }

        // =====================================================================
        // Phase 3b: Zero-Staging Scalar-K$ (`s_load_dwordx16` + `s_load_dwordx2`)
        //           12-Wave Lockstep SLC `Pipe=2` `HC_Up`
        //           || Idle `waves 12..15` `normalized_out` LDS Preload -> `ResidualRead`
        // =====================================================================
        {
            float *lnorm = reinterpret_cast<float *>(lds_raw);            // [0..5632)
            float *lds_logits = reinterpret_cast<float *>(lds_raw + kP3OutOff); // [5760..11392)
            if (wave < 12)
            {
                const int wc = __builtin_amdgcn_readfirstlane(wave >> 2); // 0..2 (64 cols/wave)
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
                    const std::uint32_t v_col0 = static_cast<std::uint32_t>(br * H + ch0 + c) << 5u;
                    const std::uint32_t v_col1 = v_col0 | 16u;
                    const std::uint16_t *sc_base = lds_p3sc + br * 44 + c + p3_sc_bias;
                    const auto *s_pr0 = toPrefixSmemPtr(pr_buf + static_cast<std::size_t>(r0) * 640u);
                    const auto *s_pr1 = toPrefixSmemPtr(pr_buf + static_cast<std::size_t>(r1) * 640u);
                    const auto *s_m0 = toPrefixSmemPtr(pr_meta + static_cast<std::size_t>(r0) * 10u);
                    const auto *s_m1 = toPrefixSmemPtr(pr_meta + static_cast<std::size_t>(r1) * 10u);
                    auto ld = [&](std::uint32_t bk, uint4 &w0, uint4 &w1) __attribute__((always_inline)) {
                        const std::uint32_t so = __builtin_amdgcn_readfirstlane(bk * (10240u * 32u));
                        const U4 x0 = __builtin_amdgcn_raw_buffer_load_b128(r_uwp, v_col0, so, 2);
                        const U4 x1 = __builtin_amdgcn_raw_buffer_load_b128(r_uwp, v_col1, so, 2);
                        w0 = make_uint4(x0[0], x0[1], x0[2], x0[3]);
                        w1 = make_uint4(x1[0], x1[1], x1[2], x1[3]);
                    };
                    float sp0 = 0.0f, sr0 = 0.0f, sp1 = 0.0f, sr1 = 0.0f;
                    auto cs = [&](std::uint32_t bk, const uint4 &w0, const uint4 &w1) __attribute__((always_inline)) {
                        const std::uint32_t bo = __builtin_amdgcn_readfirstlane(bk << 6u);
                        const std::uint32_t mo = __builtin_amdgcn_readfirstlane(bk << 3u);
                        const U16 pr0 = *reinterpret_cast<SmemU16>(s_pr0 + bo);
                        const U16 pr1 = *reinterpret_cast<SmemU16>(s_pr1 + bo);
                        const U2 ms0 = *reinterpret_cast<SmemU2>(s_m0 + mo);
                        const U2 ms1 = *reinterpret_cast<SmemU2>(s_m1 + mo);
                        const float wsf = __half2float(__ushort_as_half(sc_base[bk * 176u]));
                        int d0 = prefixSignedDot4SV(pr0[0], w0.x, 0);
                        int d1 = prefixSignedDot4SV(pr1[0], w0.x, 0);
                        d0 = prefixSignedDot4SV(pr0[1], w0.y, d0); d1 = prefixSignedDot4SV(pr1[1], w0.y, d1);
                        d0 = prefixSignedDot4SV(pr0[2], w0.z, d0); d1 = prefixSignedDot4SV(pr1[2], w0.z, d1);
                        d0 = prefixSignedDot4SV(pr0[3], w0.w, d0); d1 = prefixSignedDot4SV(pr1[3], w0.w, d1);
                        d0 = prefixSignedDot4SV(pr0[4], w1.x, d0); d1 = prefixSignedDot4SV(pr1[4], w1.x, d1);
                        d0 = prefixSignedDot4SV(pr0[5], w1.y, d0); d1 = prefixSignedDot4SV(pr1[5], w1.y, d1);
                        d0 = prefixSignedDot4SV(pr0[6], w1.z, d0); d1 = prefixSignedDot4SV(pr1[6], w1.z, d1);
                        d0 = prefixSignedDot4SV(pr0[7], w1.w, d0); d1 = prefixSignedDot4SV(pr1[7], w1.w, d1);
                        sp0 = device_fp32_contract::add(
                            sp0, device_native_quantised_contract::singleScaleBlock(d0, wsf, __uint_as_float(ms0[0])));
                        sp1 = device_fp32_contract::add(
                            sp1, device_native_quantised_contract::singleScaleBlock(d1, wsf, __uint_as_float(ms1[0])));
                        int e0 = prefixSignedDot4SV(pr0[8], w0.x, 0);
                        int e1 = prefixSignedDot4SV(pr1[8], w0.x, 0);
                        e0 = prefixSignedDot4SV(pr0[9], w0.y, e0); e1 = prefixSignedDot4SV(pr1[9], w0.y, e1);
                        e0 = prefixSignedDot4SV(pr0[10], w0.z, e0); e1 = prefixSignedDot4SV(pr1[10], w0.z, e1);
                        e0 = prefixSignedDot4SV(pr0[11], w0.w, e0); e1 = prefixSignedDot4SV(pr1[11], w0.w, e1);
                        e0 = prefixSignedDot4SV(pr0[12], w1.x, e0); e1 = prefixSignedDot4SV(pr1[12], w1.x, e1);
                        e0 = prefixSignedDot4SV(pr0[13], w1.y, e0); e1 = prefixSignedDot4SV(pr1[13], w1.y, e1);
                        e0 = prefixSignedDot4SV(pr0[14], w1.z, e0); e1 = prefixSignedDot4SV(pr1[14], w1.z, e1);
                        e0 = prefixSignedDot4SV(pr0[15], w1.w, e0); e1 = prefixSignedDot4SV(pr1[15], w1.w, e1);
                        sr0 = device_fp32_contract::add(
                            sr0, device_native_quantised_contract::singleScaleBlock(e0, wsf, __uint_as_float(ms0[1])));
                        sr1 = device_fp32_contract::add(
                            sr1, device_native_quantised_contract::singleScaleBlock(e1, wsf, __uint_as_float(ms1[1])));
                    };
                    // Pre-primed Pipe=2 (hoisted ld(1) prevents vmcnt(0) stall on loop entry).
                    uint4 wA0{}, wA1{}, wB0{}, wB1{};
                    ld(0u, wA0, wA1);
                    ld(1u, wB0, wB1);
#pragma unroll 1
                    for (std::uint32_t b = 0u; b < 8u; b += 2u)
                    {
                        cs(b, wA0, wA1);
                        ld(b + 2u, wA0, wA1);
                        cs(b + 1u, wB0, wB1);
                        if (b + 3u < 10u)
                            ld(b + 3u, wB0, wB1);
                    }
                    cs(8u, wA0, wA1);
                    cs(9u, wB0, wB1);
                    lds_logits[(r0 * 4 + br) * 44 + c] = device_fp32_contract::add(sp0, sr0);
                    if (r0 + 1 < live)
                        lds_logits[(r1 * 4 + br) * 44 + c] = device_fp32_contract::add(sp1, sr1);
                }
            }
            else
            {
                // Idle waves 12..15 preload normalized_out into freed lds_raw[0..5632) during HC_Up.
                const int iw = wave - 12; // 0..3 -> rows iw and iw + 4
                if (lane < n_ch)
                {
                    const int ch = ch0 + lane;
                    const float *norm_base_ptr = fast_cb::uniformPtr(hc.normalized_out) + static_cast<std::size_t>(ch);
                    if (iw < live)
                    {
                        const float *nr = norm_base_ptr + static_cast<std::size_t>(iw) * 10240u;
                        const std::uint32_t x0 = fast_cb::loadG32<false>(nr);
                        const std::uint32_t x1 = fast_cb::loadG32<false>(nr + 2560u);
                        const std::uint32_t x2 = fast_cb::loadG32<false>(nr + 5120u);
                        const std::uint32_t x3 = fast_cb::loadG32<false>(nr + 7680u);
                        lnorm[(iw * 4 + 0) * 44 + lane] = __uint_as_float(x0);
                        lnorm[(iw * 4 + 1) * 44 + lane] = __uint_as_float(x1);
                        lnorm[(iw * 4 + 2) * 44 + lane] = __uint_as_float(x2);
                        lnorm[(iw * 4 + 3) * 44 + lane] = __uint_as_float(x3);
                    }
                    const int r2 = iw + 4;
                    if (r2 < live)
                    {
                        const float *nr = norm_base_ptr + static_cast<std::size_t>(r2) * 10240u;
                        const std::uint32_t x0 = fast_cb::loadG32<false>(nr);
                        const std::uint32_t x1 = fast_cb::loadG32<false>(nr + 2560u);
                        const std::uint32_t x2 = fast_cb::loadG32<false>(nr + 5120u);
                        const std::uint32_t x3 = fast_cb::loadG32<false>(nr + 7680u);
                        lnorm[(r2 * 4 + 0) * 44 + lane] = __uint_as_float(x0);
                        lnorm[(r2 * 4 + 1) * 44 + lane] = __uint_as_float(x1);
                        lnorm[(r2 * 4 + 2) * 44 + lane] = __uint_as_float(x2);
                        lnorm[(r2 * 4 + 3) * 44 + lane] = __uint_as_float(x3);
                    }
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (wave < live && lane < n_ch)
            {
                float mixed = 0.0f;
                mixed = appendReadBranch0ULP(mixed, lds_logits[(wave * 4 + 0) * 44 + lane], lnorm[(wave * 4 + 0) * 44 + lane]);
                mixed = appendReadBranch0ULP(mixed, lds_logits[(wave * 4 + 1) * 44 + lane], lnorm[(wave * 4 + 1) * 44 + lane]);
                mixed = appendReadBranch0ULP(mixed, lds_logits[(wave * 4 + 2) * 44 + lane], lnorm[(wave * 4 + 2) * 44 + lane]);
                mixed = appendReadBranch0ULP(mixed, lds_logits[(wave * 4 + 3) * 44 + lane], lnorm[(wave * 4 + 3) * 44 + lane]);
                mixed *= 0.25f;
                const std::size_t mix_off = static_cast<std::size_t>(wave) * 2560u + static_cast<std::size_t>(ch0 + lane);
                hc.mixed_out[mix_off] = mixed;
                if constexpr (WriteMixedHalf2)
                    reinterpret_cast<__half *>(sc.mixedHalf2())[mix_off] = __float2half_rn(mixed);
            }
        }
        gridBarrier1024<false, true>(sc.bar, kGrid, barrier_phase, wave < live);
        if constexpr (WriteGlobalMixedQ8)
        {
            const int total_blks = live * 80; // <= 640
            const int b0 = __builtin_amdgcn_readfirstlane((bid * total_blks) / kGrid);
            const int b1 = __builtin_amdgcn_readfirstlane(((bid + 1) * total_blks) / kGrid);
            if constexpr (!MoEMixedReciprocal)
            {
                // Vectorized 8-lane quad quantization (128-bit loadG4 + exact meta.{x,y}).
                const int b = b0 + (tid >> 3);
                const int q = tid & 7;
                if (b < b1)
                {
                    const std::size_t elem = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(q << 2);
                    const uint4 u = fast_cb::loadG4<false>(fast_cb::uniformPtr(hc.mixed_out) + elem);
                    const float4 v{__uint_as_float(u.x), __uint_as_float(u.y),
                                   __uint_as_float(u.z), __uint_as_float(u.w)};
                    quantizeQuad8LaneExact(v, sc.mixed_q8 + elem, sc.mixed_meta, static_cast<std::size_t>(b), q);
                }
                const int active_waves = __builtin_amdgcn_readfirstlane((b1 - b0 + 7) >> 3);
                gridBarrier1024<false, true>(sc.bar, kGrid, barrier_phase, wave < active_waves);
            }
            else
            {
                const int sg = tid >> 5;
                const int wl = tid & 31;
                const int b = b0 + sg;
                if (b < b1)
                {
                    const std::size_t elem = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                    const float v = __uint_as_float(fast_cb::loadG32<false>(hc.mixed_out + elem));
                    quantizeBlock32Exact<true>(v, sc.mixed_q8, sc.mixed_meta, elem, static_cast<std::size_t>(b));
                }
                gridBarrier1024<false, true>(sc.bar, kGrid, barrier_phase, b0 < b1);
            }
        }
        barrier_phase = __builtin_amdgcn_readfirstlane(barrier_phase);
#else
        (void)hc; (void)sc; (void)live; (void)lds_buf; (void)barrier_phase;
        __builtin_trap();
#endif
    }

#endif // defined(__HIPCC__)
} // namespace llaminar2::rocm::grouped_verifier

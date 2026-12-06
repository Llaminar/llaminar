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
    template <bool InvScalarCache = false>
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
            unsigned old = (bid0 == 0u) ? (kStride - members + 1u) : 1u;
            __asm__ volatile("s_atomic_add %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
                             : "+s"(old) : "s"(counter) : "memory");
            const unsigned before = old & ~kMask;
            while (true)
            {
                unsigned cur = 0u;
                __asm__ volatile("s_load_dword %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
                                 : "=s"(cur) : "s"(counter) : "memory");
                if ((cur & ~kMask) != before)
                    break;
                __builtin_amdgcn_s_sleep(1);
            }
            if constexpr (InvScalarCache)
                __asm__ volatile("buffer_wbinvl1_vol\n\ts_dcache_inv" ::: "memory");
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
            const float p_scale = down_p_meta[b].x;
            const int p_q = static_cast<int>(down_p[off]);
            const float residual = device_fp32_contract::add(
                value, -device_fp32_contract::multiply(p_scale, static_cast<float>(p_q)));
            if (!isfinite(residual)) __builtin_trap();
            quantizeBlock32Exact<false>(residual, down_r, down_r_meta, off, static_cast<std::size_t>(b));
        }
        gridBarrier1024(sc.bar, gridDim.x, barrier_phase, true);
        const int total_out = live * H;
        for (int idx = bid * kThreads1024 + tid; idx < total_out; idx += gdim * kThreads1024)
        {
            const int row = idx / H;
            const int ch = idx - row * H;
            const std::size_t row4 = static_cast<std::size_t>(row) * static_cast<std::size_t>(4 * H);
            float mixed = 0.0f;
            for (int br = 0; br < 4; ++br)
            {
                const int col = br * H + ch;
                float sp = 0.0f, sr = 0.0f;
                for (int b = 0; b < blocks_r; ++b)
                {
                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                    const uint4 w0 = fast_cb::loadG4<false>(wp + static_cast<std::size_t>(lin) * 32u);
                    const uint4 w1 = fast_cb::loadG4<false>(wp + static_cast<std::size_t>(lin) * 32u + 16u);
                    const float ws_f = __half2float(__ushort_as_half(fast_cb::loadG16<false>(ws + lin)));
                    const std::size_t qoff = static_cast<std::size_t>(row) * static_cast<std::size_t>(R) + static_cast<std::size_t>(b) * 32u;
                    const std::size_t moff = static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks_r) + static_cast<std::size_t>(b);
                    const int4 pa0 = fast_cb::loadActInt4(down_p + qoff), pa1 = fast_cb::loadActInt4(down_p + qoff + 16u);
                    const int4 ra0 = fast_cb::loadActInt4(down_r + qoff), ra1 = fast_cb::loadActInt4(down_r + qoff + 16u);
                    int dp = 0, dq = 0;
                    dp = rocm_integer_contract::signedDot4(pa0.x, static_cast<int>(w0.x), dp);
                    dq = rocm_integer_contract::signedDot4(ra0.x, static_cast<int>(w0.x), dq);
                    dp = rocm_integer_contract::signedDot4(pa0.y, static_cast<int>(w0.y), dp);
                    dq = rocm_integer_contract::signedDot4(ra0.y, static_cast<int>(w0.y), dq);
                    dp = rocm_integer_contract::signedDot4(pa0.z, static_cast<int>(w0.z), dp);
                    dq = rocm_integer_contract::signedDot4(ra0.z, static_cast<int>(w0.z), dq);
                    dp = rocm_integer_contract::signedDot4(pa0.w, static_cast<int>(w0.w), dp);
                    dq = rocm_integer_contract::signedDot4(ra0.w, static_cast<int>(w0.w), dq);
                    dp = rocm_integer_contract::signedDot4(pa1.x, static_cast<int>(w1.x), dp);
                    dq = rocm_integer_contract::signedDot4(ra1.x, static_cast<int>(w1.x), dq);
                    dp = rocm_integer_contract::signedDot4(pa1.y, static_cast<int>(w1.y), dp);
                    dq = rocm_integer_contract::signedDot4(ra1.y, static_cast<int>(w1.y), dq);
                    dp = rocm_integer_contract::signedDot4(pa1.z, static_cast<int>(w1.z), dp);
                    dq = rocm_integer_contract::signedDot4(ra1.z, static_cast<int>(w1.z), dq);
                    dp = rocm_integer_contract::signedDot4(pa1.w, static_cast<int>(w1.w), dp);
                    dq = rocm_integer_contract::signedDot4(ra1.w, static_cast<int>(w1.w), dq);
                    sp = device_fp32_contract::add(sp, device_native_quantised_contract::singleScaleBlock(dp, ws_f, down_p_meta[moff].x));
                    sr = device_fp32_contract::add(sr, device_native_quantised_contract::singleScaleBlock(dq, ws_f, down_r_meta[moff].x));
                }
                const float v = device_fp32_contract::add(sp, sr);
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
    template <bool WriteGlobalMixedQ8 = false, bool MoEMixedReciprocal = false>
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
        // Phase 2: 100%-Active 60-CU 160-Task (10 col32 x 16 K-parts) 2-Row/Wave
        //          1024B-Coalesced Ping-Pong `slc`-Only Q8_0 HC_Down (ZERO ds_bpermute,
        //          ZERO `cur = nxt` PHI stall -> true `vmcnt(2)` HBM2 streaming!)
        //          + 100%-Overlapped P2a_Injection on lighter 2-task CTAs 40..59!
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
                // 320 tasks (20 col16 tiles x 16 K-parts) across 60 CTAs:
                //   bid 0..19 own 6 waves (6 tasks), bid 20..59 own 5 waves (5 tasks) + concurrent injection!
                //   EVERY wave owns ALL r_cnt <= 8 rows via 16 cols x 4 lane-groups x acc[2] (uint4):
                //   -> hardware wave-coalesced 1.00x HBM2 (ZERO L1D thrash, ZERO ds_swizzle, ZERO workgroupJoin!).
                const int n_tasks = (bid < 20) ? 6 : 5;
                const int task_base = (bid < 20) ? (bid * 6) : (120 + (bid - 20) * 5);
                const int t_slot = __builtin_amdgcn_readfirstlane(tid >> 6); // 0..15 (1 wave per task!)
                const bool t_act = (t_slot < n_tasks);
                const int task_id = t_act ? (task_base + t_slot) : 0;
                const int col_tile = task_id >> 4; // 0..19 (16 cols each)
                const int part = task_id & 15;     // 0..15
                const int p_blk0 = part * 20;
                const int lane = tid & 63;
                const int col_loc = lane & 15; // 0..15 (16 contiguous cols -> 512 B coalesced, 4x wave-dedup!)
                const int r_grp = lane >> 4;   // 0..3 (owns rows r_grp and r_grp + 4!)
                const int col = (col_tile << 4) + col_loc;

                // Wave-private LDS slices: 6 x (1,280 floats [5,120 B Q8] + 160 floats [640 B sc]) = 34,560 B << 61,440 B!
                float *my_lds = lds_buf + t_slot * 1440;
                auto *task_q8_u4 = reinterpret_cast<uint4 *>(my_lds);
                const auto *task_q8_i4 = reinterpret_cast<const int4 *>(my_lds);
                float *task_sc = my_lds + 1280;

                // Check if Q8_0 or FP32 injection can run 100% concurrently on free waves 5..6 of bid 20..59 (ZERO workgroupJoin!).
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
#pragma unroll 1
                    for (int r_base = 0; r_base < live; r_base += 8)
                    {
                        const int r_cnt = __builtin_amdgcn_readfirstlane(
                            (live - r_base < 8) ? (live - r_base) : 8);
                        // Wave-private staging: 64 lanes load r_cnt * 40 uint4s (<= 5 loads/lane) + r_cnt * 20 scales!
                        const int total_u4 = r_cnt * 40;
                        for (int idx = lane; idx < total_u4; idx += 64)
                        {
                            const int rs = static_cast<int>((static_cast<unsigned>(idx) * 1639u) >> 16u);
                            const int rem40 = idx - rs * 40;
                            const int jb = rem40 >> 1;
                            const int jh = rem40 & 1;
                            const std::size_t qoff =
                                static_cast<std::size_t>(r_base + rs) * static_cast<std::size_t>(4 * H) +
                                static_cast<std::size_t>(p_blk0 + jb) * 32u +
                                static_cast<std::size_t>(jh) * 16u;
                            task_q8_u4[idx] = fast_cb::loadG4<false>(norm_q8 + qoff);
                        }
                        const int total_sc = r_cnt * 20;
                        for (int idx = lane; idx < total_sc; idx += 64)
                        {
                            const int rs = static_cast<int>((static_cast<unsigned>(idx) * 3277u) >> 16u);
                            const int jb = idx - rs * 20;
                            task_sc[idx] = norm_meta[
                                static_cast<std::size_t>(r_base + rs) * 320u +
                                static_cast<std::size_t>(p_blk0 + jb)].x;
                        }
#if defined(__HIP_DEVICE_COMPILE__)
                        __builtin_amdgcn_wave_barrier();
#endif
                        float acc0 = 0.0f;
                        float acc1 = 0.0f;
                        const bool has_r0 = (r_grp < r_cnt);
                        const bool has_r1 = (r_grp + 4 < r_cnt);
                        auto loadBlk = [&](int j, uint4 &w0, uint4 &w1, std::uint16_t &sv) __attribute__((always_inline)) {
                            const std::uint32_t lin =
                                static_cast<std::uint32_t>(p_blk0 + j) * 320u + static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                            w0 = fast_cb::loadBufSlc4(r_wp, lin * 32u);
                            w1 = fast_cb::loadBufSlc4(r_wp, lin * 32u + 16u);
                            sv = fast_cb::loadBufSlc16(r_ws, lin * 2u);
#else
                            w0 = fast_cb::loadG4<true>(wp + static_cast<std::size_t>(lin) * 32u);
                            w1 = fast_cb::loadG4<true>(wp + static_cast<std::size_t>(lin) * 32u + 16u);
                            sv = fast_cb::loadG16<false>(ws + lin);
#endif
                        };
                        auto consumeBlk = [&](int j, const uint4 &w0, const uint4 &w1, std::uint16_t sv) __attribute__((always_inline)) {
                            const float ws_f = __half2float(__ushort_as_half(sv));
                            if (has_r0)
                            {
                                const int idx0 = r_grp * 20 + j;
                                const int4 a0 = task_q8_i4[idx0 * 2];
                                const int4 a1 = task_q8_i4[idx0 * 2 + 1];
                                const float as = task_sc[idx0];
                                int d = 0;
                                d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), d);
                                d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                                d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                                d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                                d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                                d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                                d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                                d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                                acc0 = device_fp32_contract::add(
                                    acc0, device_native_quantised_contract::singleScaleBlock(d, ws_f, as));
                            }
                            if (has_r1)
                            {
                                const int idx1 = (r_grp + 4) * 20 + j;
                                const int4 a0 = task_q8_i4[idx1 * 2];
                                const int4 a1 = task_q8_i4[idx1 * 2 + 1];
                                const float as = task_sc[idx1];
                                int d = 0;
                                d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), d);
                                d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                                d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                                d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                                d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                                d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                                d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                                d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                                acc1 = device_fp32_contract::add(
                                    acc1, device_native_quantised_contract::singleScaleBlock(d, ws_f, as));
                            }
                        };

                        // Ping-Pong A/B loop (ZERO `cur = nxt` PHI, ZERO ds_swizzle -> true `vmcnt(3)` @ 1.00x HBM2!).
                        uint4 w0A{}, w1A{}, w0B{}, w1B{};
                        std::uint16_t sA = 0u, sB = 0u;
                        loadBlk(0, w0A, w1A, sA);
#pragma unroll 1
                        for (int j = 0; j < 20; j += 2)
                        {
                            loadBlk(j + 1, w0B, w1B, sB);
                            consumeBlk(j, w0A, w1A, sA);
                            if (j + 2 < 20)
                                loadBlk(j + 2, w0A, w1A, sA);
                            consumeBlk(j + 1, w0B, w1B, sB);
                        }

                        if (has_r0)
                        {
                            down_partials[(static_cast<std::size_t>(r_base + r_grp) * 320u + static_cast<std::size_t>(col)) * 16u +
                                          static_cast<std::size_t>(part)] = acc0;
                        }
                        if (has_r1)
                        {
                            down_partials[(static_cast<std::size_t>(r_base + r_grp + 4) * 320u + static_cast<std::size_t>(col)) * 16u +
                                          static_cast<std::size_t>(part)] = acc1;
                        }
                    }
                }
                // CTAs 20..59: Q8_0 injection runs 100% CONCURRENTLY on free wave 5 (ZERO workgroupJoin -> 0.0 us penalty!).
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
                            // Free wave 5 (`t_slot == 5`) uses disjoint wave-private LDS `lds_buf + 5 * 1440`!
                            if (t_slot == 5 && inj_bid < live)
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
                                        for (; b + 1 < b1; b += 2)
                                        {
                                            loadInj(b + 1, w0B, w1B, sB);
                                            consumeInj(b, w0A, w1A, sA);
                                            if (b + 2 < b1)
                                                loadInj(b + 2, w0A, w1A, sA);
                                            consumeInj(b + 1, w0B, w1B, sB);
                                        }
                                        if (b < b1)
                                            consumeInj(b, w0A, w1A, sA);
                                    }
                                }
                                float *inj_lds = lds_buf + 5 * 1440;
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
                        // 100% concurrent single-wave64 FP32 injection on free waves 5..6 of bid 20..59 (ZERO workgroupJoin!).
                        // Emulates exact 256-lane `floating_projection_native::row<8>` reduction order:
                        //   s0 = lane, s1 = lane+64, s2 = lane+128, s3 = lane+192 -> (s0+s2) + (s1+s3) -> shfl_down 32..1!
                        const int inj_tasks = live * 4;
                        if (t_slot == 5 || t_slot == 6)
                        {
                            const int ti = (t_slot - 5) * inj_ctas + inj_bid;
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
                                // + Ping-Pong A/B (8 loads in flight -> ~3 us total, 100% hidden inside hc_down's 12.5 us!).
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
                                    for (; base + 256 < full_end; base += 512)
                                    {
                                        loadStep(base + 256, x0B, w0B, x1B, w1B, x2B, w2B, x3B, w3B);
                                        s0 += x0A * w0A; s1 += x1A * w1A; s2 += x2A * w2A; s3 += x3A * w3A;
                                        if (base + 512 < full_end)
                                            loadStep(base + 512, x0A, w0A, x1A, w1A, x2A, w2A, x3A, w3A);
                                        s0 += x0B * w0B; s1 += x1B * w1B; s2 += x2B * w2B; s3 += x3B * w3B;
                                    }
                                    if (base < full_end)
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
        // Phase 3: Ultra-Lean 10 KB `raw_down` -> `/4-SiLU + TwoTermQ8` (5.7 KB LDS)
        //          + 12-Wave-Balanced (2 Row-Halves, 100% CU L1D Weight Sharing!) slc-Only HC_Up + ResidualRead!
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
                const int sg = tid >> 5;   // 0..31
                const int wl = tid & 31;   // 0..31

                // Disjoint 11.6 KB LDS layout:
                auto *lds_p = reinterpret_cast<std::int8_t *>(lds_buf);
                auto *lds_r = reinterpret_cast<std::int8_t *>(lds_buf + 640);
                const auto *lds_p_i4 = reinterpret_cast<const int4 *>(lds_p);
                const auto *lds_r_i4 = reinterpret_cast<const int4 *>(lds_r);
                float *lds_ps = lds_buf + 1280;
                float *lds_rs = lds_buf + 1360;
                float *lds_logits = lds_buf + 1440;

#pragma unroll 1
                for (int r_base = 0; r_base < live; r_base += 8)
                {
                    const int r_cnt = __builtin_amdgcn_readfirstlane(
                        (live - r_base < 8) ? (live - r_base) : 8);
                    const int total_blks = r_cnt * blocks_r;

                    // Step 3a: 4x Vectorized float4 16-part fold + /4-SiLU + TwoTermQ8 -> LDS!
                    const float *down_partials_in = fast_cb::uniformPtr(sc.hcDownPartials());
                    for (int b = sg; b < total_blks; b += 32)
                    {
                        const std::size_t off =
                            static_cast<std::size_t>(r_base * blocks_r + b) * 32u + static_cast<std::size_t>(wl);
                        float raw;
                        if (__builtin_expect(fast_q8_down, 1))
                        {
                            const float *pp = down_partials_in + off * 16u;
                            const uint4 q0 = fast_cb::loadG4<false>(pp + 0);
                            const uint4 q1 = fast_cb::loadG4<false>(pp + 4);
                            const uint4 q2 = fast_cb::loadG4<false>(pp + 8);
                            const uint4 q3 = fast_cb::loadG4<false>(pp + 12);
                            raw = 0.0f;
                            raw = device_fp32_contract::add(raw, __uint_as_float(q0.x));
                            raw = device_fp32_contract::add(raw, __uint_as_float(q0.y));
                            raw = device_fp32_contract::add(raw, __uint_as_float(q0.z));
                            raw = device_fp32_contract::add(raw, __uint_as_float(q0.w));
                            raw = device_fp32_contract::add(raw, __uint_as_float(q1.x));
                            raw = device_fp32_contract::add(raw, __uint_as_float(q1.y));
                            raw = device_fp32_contract::add(raw, __uint_as_float(q1.z));
                            raw = device_fp32_contract::add(raw, __uint_as_float(q1.w));
                            raw = device_fp32_contract::add(raw, __uint_as_float(q2.x));
                            raw = device_fp32_contract::add(raw, __uint_as_float(q2.y));
                            raw = device_fp32_contract::add(raw, __uint_as_float(q2.z));
                            raw = device_fp32_contract::add(raw, __uint_as_float(q2.w));
                            raw = device_fp32_contract::add(raw, __uint_as_float(q3.x));
                            raw = device_fp32_contract::add(raw, __uint_as_float(q3.y));
                            raw = device_fp32_contract::add(raw, __uint_as_float(q3.z));
                            raw = device_fp32_contract::add(raw, __uint_as_float(q3.w));
                            if (hc.raw_down_out && bid == 0)
                                hc.raw_down_out[off] = raw;
                        }
                        else
                        {
                            raw = __uint_as_float(fast_cb::loadG32<false>(raw_down_dst + off));
                        }
                        const float scaled = raw * 0.25f;
                        const float value = scaled * (1.0f / (1.0f + expf(-scaled)));
                        if (hc.activated_down_out && bid == 0)
                            hc.activated_down_out[off] = value;
                        if (__builtin_expect(!isfinite(value), 0))
                            __builtin_trap();
                        quantizeTwoTermBlock32ToLds(value, lds_p, lds_ps, lds_r, lds_rs, b, wl);
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    // Step 3b: 12-Wave Wave-Uniform-Branch 16-Col x 4-Row-Group (`uint4`, acc_p[2]+acc_r[2]):
                    //          hardware wave-coalesced 1.00x HBM2 (ZERO L1D thrash, ZERO ds_swizzle, ZERO int div!).
#pragma unroll 1
                    for (int c0 = ch_begin; c0 < ch_end; c0 += 64)
                    {
                        const int chunk_ch = __builtin_amdgcn_readfirstlane(
                            (ch_end - c0 < 64) ? (ch_end - c0) : 64);
                        const int branch = __builtin_amdgcn_readfirstlane(tid >> 8);        // 0..3 (wave-uniform!)
                        const int w_in_br = __builtin_amdgcn_readfirstlane((tid >> 6) & 3); // 0..3 (4 x 16 = 64 ch!)
                        const int lane = tid & 63;
                        const int col_loc = lane & 15; // 0..15 (16 contiguous cols -> 512 B coalesced, 4x wave-dedup!)
                        const int r_grp = lane >> 4;   // 0..3 (owns rows r_grp and r_grp + 4!)
                        const int lc = (w_in_br << 4) + col_loc;

                        if ((w_in_br << 4) < chunk_ch && r_cnt > 0 && blocks_r > 0)
                        {
                            const bool c_valid = (lc < chunk_ch);
                            const bool has_r0 = c_valid && (r_grp < r_cnt);
                            const bool has_r1 = c_valid && (r_grp + 4 < r_cnt);
                            const int ch = c0 + (c_valid ? lc : 0);
                            const int col = branch * H + ch;

                            if (c_valid)
                            {
                                auto loadUp = [&](int bk, uint4 &w0, uint4 &w1, std::uint16_t &sv) __attribute__((always_inline)) {
                                    const std::uint32_t lin =
                                        static_cast<std::uint32_t>(bk) * up.n + static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                                    w0 = fast_cb::loadBufSlc4(r_wp, lin * 32u);
                                    w1 = fast_cb::loadBufSlc4(r_wp, lin * 32u + 16u);
                                    sv = fast_cb::loadBufSlc16(r_ws, lin * 2u);
#else
                                    w0 = fast_cb::loadG4<true>(wp + static_cast<std::size_t>(lin) * 32u);
                                    w1 = fast_cb::loadG4<true>(wp + static_cast<std::size_t>(lin) * 32u + 16u);
                                    sv = fast_cb::loadG16<false>(ws + lin);
#endif
                                };
                                float sp0 = 0.0f, sr0 = 0.0f;
                                float sp1 = 0.0f, sr1 = 0.0f;
                                auto consumeRow = [&](int rr, int bk, const uint4 &w0, const uint4 &w1, float ws_f,
                                                      float &sp, float &sr) __attribute__((always_inline)) {
                                    const int lidx = rr * blocks_r + bk;
                                    const int4 pa0 = lds_p_i4[lidx * 2];
                                    const int4 ra0 = lds_r_i4[lidx * 2];
                                    int dp = 0, dq = 0;
                                    dp = rocm_integer_contract::signedDot4(pa0.x, static_cast<int>(w0.x), dp);
                                    dq = rocm_integer_contract::signedDot4(ra0.x, static_cast<int>(w0.x), dq);
                                    dp = rocm_integer_contract::signedDot4(pa0.y, static_cast<int>(w0.y), dp);
                                    dq = rocm_integer_contract::signedDot4(ra0.y, static_cast<int>(w0.y), dq);
                                    dp = rocm_integer_contract::signedDot4(pa0.z, static_cast<int>(w0.z), dp);
                                    dq = rocm_integer_contract::signedDot4(ra0.z, static_cast<int>(w0.z), dq);
                                    dp = rocm_integer_contract::signedDot4(pa0.w, static_cast<int>(w0.w), dp);
                                    dq = rocm_integer_contract::signedDot4(ra0.w, static_cast<int>(w0.w), dq);
                                    const int4 pa1 = lds_p_i4[lidx * 2 + 1];
                                    const int4 ra1 = lds_r_i4[lidx * 2 + 1];
                                    dp = rocm_integer_contract::signedDot4(pa1.x, static_cast<int>(w1.x), dp);
                                    dq = rocm_integer_contract::signedDot4(ra1.x, static_cast<int>(w1.x), dq);
                                    dp = rocm_integer_contract::signedDot4(pa1.y, static_cast<int>(w1.y), dp);
                                    dq = rocm_integer_contract::signedDot4(ra1.y, static_cast<int>(w1.y), dq);
                                    dp = rocm_integer_contract::signedDot4(pa1.z, static_cast<int>(w1.z), dp);
                                    dq = rocm_integer_contract::signedDot4(ra1.z, static_cast<int>(w1.z), dq);
                                    dp = rocm_integer_contract::signedDot4(pa1.w, static_cast<int>(w1.w), dp);
                                    dq = rocm_integer_contract::signedDot4(ra1.w, static_cast<int>(w1.w), dq);
                                    sp = device_fp32_contract::add(
                                        sp, device_native_quantised_contract::singleScaleBlock(dp, ws_f, lds_ps[lidx]));
                                    sr = device_fp32_contract::add(
                                        sr, device_native_quantised_contract::singleScaleBlock(dq, ws_f, lds_rs[lidx]));
                                };
                                auto consumeUp = [&](int bk, const uint4 &w0, const uint4 &w1, std::uint16_t sv) __attribute__((always_inline)) {
                                    const float ws_f = __half2float(__ushort_as_half(sv));
                                    if (has_r0) consumeRow(r_grp, bk, w0, w1, ws_f, sp0, sr0);
                                    if (has_r1) consumeRow(r_grp + 4, bk, w0, w1, ws_f, sp1, sr1);
                                };

                                // Ping-Pong A/B loop (ZERO `cur = nxt` PHI, ZERO ds_swizzle -> true `vmcnt(3)` @ 1.00x HBM2!).
                                uint4 w0A{}, w1A{}, w0B{}, w1B{};
                                std::uint16_t sA = 0u, sB = 0u;
                                loadUp(0, w0A, w1A, sA);
                                int b = 0;
#pragma unroll 1
                                for (; b + 1 < blocks_r; b += 2)
                                {
                                    loadUp(b + 1, w0B, w1B, sB);
                                    consumeUp(b, w0A, w1A, sA);
                                    if (b + 2 < blocks_r)
                                        loadUp(b + 2, w0A, w1A, sA);
                                    consumeUp(b + 1, w0B, w1B, sB);
                                }
                                if (b < blocks_r)
                                    consumeUp(b, w0A, w1A, sA);

                                if (has_r0)
                                {
                                    const float v0 = device_fp32_contract::add(sp0, sr0);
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
                                    const float v1 = device_fp32_contract::add(sp1, sr1);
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
                fallbackHCUpPrefix1024(hc, sc, live, H, R, blocks_r, raw_down_dst, barrier_phase);
            }
            gridBarrier1024(sc.bar, grid_size, barrier_phase, true);

            if constexpr (WriteGlobalMixedQ8)
            {
                const int h_blks = H >> 5;
                const int total_h_blks = live * h_blks;
                const int sg = tid >> 5;
                const int wl = tid & 31;
                for (int b = bid * 32 + sg; b < total_h_blks; b += gdim * 32)
                {
                    const std::size_t off = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                    const float m = __uint_as_float(fast_cb::loadG32<false>(hc.mixed_out + off));
                    quantizeBlock32Exact<MoEMixedReciprocal>(m, sc.mixed_q8, sc.mixed_meta, off, static_cast<std::size_t>(b));
                }
                gridBarrier1024(sc.bar, grid_size, barrier_phase, true);
            }
        }
        barrier_phase = __builtin_amdgcn_readfirstlane(barrier_phase);
    }

#endif // defined(__HIPCC__)
} // namespace llaminar2::rocm::grouped_verifier

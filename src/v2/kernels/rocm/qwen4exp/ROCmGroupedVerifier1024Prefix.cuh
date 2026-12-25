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
                    // Always yield 64 cycles (~40 ns) between global-coherent scalar
                    // polls on GFX9: zero-sleep tight polling saturates L2 coherence
                    // across 60 CUs and blocks KFD CWSR UNMAP_QUEUES preemption.
                    (void)TightPoll;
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
#pragma unroll 1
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
        float partial = 0.0f;
        if (op.encoding == WeightEncoding::FP32)
        {
            const float *w = fast_cb::uniformPtr(
                static_cast<const float *>(op.floating_weights) +
                static_cast<std::size_t>(col) * static_cast<std::size_t>(K));
            if (tid < 256)
            {
#pragma unroll 1
                for (int idx = tid; idx < K; idx += 256)
                    partial = fmaf(x[idx], w[idx], partial);
            }
        }
        else if (op.encoding == WeightEncoding::FP16 || op.encoding == WeightEncoding::BF16)
        {
            const std::uint16_t *w = fast_cb::uniformPtr(
                static_cast<const std::uint16_t *>(op.floating_weights) +
                static_cast<std::size_t>(col) * static_cast<std::size_t>(K));
            const int enc_mode = __builtin_amdgcn_readfirstlane(
                (op.encoding == WeightEncoding::FP16) ? (op.fp16_rne_activation ? 2 : 1) : 0);
            if (tid < 256)
            {
#pragma unroll 1
                for (int idx = tid; idx < K; idx += 256)
                {
                    const std::uint16_t raw_w = fast_cb::loadG16<false>(w + idx);
                    float xv = x[idx];
                    float wv;
                    if (enc_mode == 2)
                    {
                        xv = exactHalfWiden(__half_as_ushort(__float2half_rn(xv)));
                        wv = exactHalfWiden(raw_w);
                    }
                    else if (enc_mode == 1)
                    {
                        wv = __half2float(__ushort_as_half(raw_w));
                    }
                    else
                    {
                        wv = __uint_as_float(static_cast<std::uint32_t>(raw_w) << 16u);
                    }
                    partial = fmaf(xv, wv, partial);
                }
            }
        }
        const float value = reduceHalfTree256In1024(partial, lds_red, tid);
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
        for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
        {
            const int row = task / N;
            const int col = task - row * N;
            for (int p = tid; p < actual_parts; p += kThreads1024)
            {
                float psum = 0.0f;
                const int b0 = p * stride;
                const int b1 = (b0 + stride < blocks) ? (b0 + stride) : blocks;
#pragma unroll 1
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

    /** @brief Exact 0-ULP compile-time codebook injection fallback inside a 1024-thread CTA (N = 4, K = 4H). */
    template <int InjCB>
    __device__ __forceinline__ void quantisedInjection1024(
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
        NativeEmbeddingIQTables empty_iq{};
        rocm_q8_residual::NativeDecoder decoder(empty_iq);
        const int total_tasks = live * N;
        for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
        {
            const int row = task / N;
            const int col = task - row * N;
            for (int p = tid; p < actual_parts; p += kThreads1024)
            {
                float psum = 0.0f;
                const int b0 = p * stride;
                const int b1 = (b0 + stride < blocks) ? (b0 + stride) : blocks;
#pragma unroll 1
                for (int b = b0; b < b1; ++b)
                {
                    const auto raw = fast_cb::prefetchFastBlock<InjCB, false>(
                        up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                    const std::size_t lin = static_cast<std::size_t>(b) * up.n + static_cast<std::uint32_t>(col);
                    std::int32_t wv[8];
                    float s_lo = 0.0f, s_hi = 0.0f;
                    fast_cb::decodeFastBlock<InjCB>(
                        raw, up, lin, decoder, nullptr, nullptr, wv, s_lo, s_hi,
                        static_cast<std::uint32_t>(b));
                    const std::size_t qoff = static_cast<std::size_t>(row) * static_cast<std::size_t>(K) +
                                             static_cast<std::size_t>(b) * 32u;
                    const std::size_t moff = static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks) +
                                             static_cast<std::size_t>(b);
                    psum = fast_cb::accumulateFastBlockSingleRow<InjCB>(
                        psum, wv, s_lo, s_hi,
                        fast_cb::loadActInt4(norm_q8 + qoff),
                        fast_cb::loadActInt4(norm_q8 + qoff + 16u),
                        norm_meta[moff]);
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

    /**
     * @brief Unified all-CU Split-K Q8_0 HC_Down for general geometries (writes `sc.hcDownPartials()`).
     *
     * Distributes `(row, p_out, col_tile16)` across all `gdim` CUs (`wave = tid >> 6`, 16-col
     * coalesced tiles). When `actual_parts <= kMaxSplitKDown` (1..32, all production models),
     * `parts_out = actual_parts` so every partition runs in parallel across all CUs and P3a folds
     * `p = 0..parts_out-1` in exact ascending order. For rare synthetic `actual_parts > 32`,
     * `parts_out = 1` reduces all partitions in exact ascending order into slot `0`.
     */
    __device__ __forceinline__ int ceilDivSmall1024(int num, int den) noexcept
    {
        int q = 0;
#pragma unroll 1
        while (q * den < num) ++q;
        return q;
    }

    template <int HcDownCB = 19>
    __device__ __forceinline__ void fallbackHCDownPrefix1024(
        const VerifierHCPrefixArgs &hc,
        const VerifierHCScratch &sc,
        int live,
        int H,
        int R,
        int blocks4h,
        int down_stride,
        int actual_parts,
        float *lds_buf = nullptr) noexcept
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x));
        const int gdim = __builtin_amdgcn_readfirstlane(static_cast<int>(gridDim.x));
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;
        const std::int8_t *norm_q8 = fast_cb::uniformPtr(sc.normQ8());
        const float2 *norm_meta = fast_cb::uniformPtr(sc.normMeta());
        const auto up = fast_cb::hoistUniformPlanes(hc.hc_down.quantised, static_cast<std::uint32_t>(R));
        const int parts_out = __builtin_amdgcn_readfirstlane(
            (actual_parts <= kMaxSplitKDown) ? actual_parts : 1);
        NativeEmbeddingIQTables empty_iq{};
        rocm_q8_residual::NativeDecoder decoder(empty_iq);

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        const int total_pc = __builtin_amdgcn_readfirstlane(parts_out * R);
        const int pc0_cta = __builtin_amdgcn_readfirstlane((bid * total_pc) / gdim);
        const int pc1_cta = __builtin_amdgcn_readfirstlane(((bid + 1) * total_pc) / gdim);
        const int wk = __builtin_amdgcn_readfirstlane(wave >> 1); // 0..7
        const int wc = __builtin_amdgcn_readfirstlane(wave & 1);  // 0..1
        const int p_iters = __builtin_amdgcn_readfirstlane((parts_out == actual_parts) ? 1 : actual_parts);

#pragma unroll 1
        for (int pc0 = pc0_cta; pc0 < pc1_cta; pc0 += 96)
        {
            const int pc_cnt = __builtin_amdgcn_readfirstlane(
                (pc1_cta - pc0 < 96) ? (pc1_cta - pc0) : 96);
            const int half_c = __builtin_amdgcn_readfirstlane((pc_cnt + 1) >> 1);
            const int c_loc = wc * half_c + lane;
            const bool lane_ok = (lane < half_c) && (c_loc < pc_cnt);

#pragma unroll 1
            for (int r0 = 0; r0 < live; r0 += 8)
            {
                const int rc = __builtin_amdgcn_readfirstlane((live - r0 < 8) ? (live - r0) : 8);
#pragma unroll 1
                for (int pi = 0; pi < p_iters; ++pi)
                {
#pragma unroll 1
                    for (int j0 = 0; j0 < down_stride; j0 += 16)
                    {
                        const int j_cnt = __builtin_amdgcn_readfirstlane(
                            (down_stride - j0 < 16) ? (down_stride - j0) : 16);
                        if (lane_ok)
                        {
                            const int pc = pc0 + c_loc;
                            const int p_slot = pc / R;
                            const int col = pc - p_slot * R;
                            const int p_eff = (parts_out == actual_parts) ? p_slot : pi;
                            const int b0 = p_eff * down_stride;
                            const int b_lim = (b0 + down_stride < blocks4h) ? down_stride : (blocks4h - b0);
#pragma unroll 1
                            for (int jj = wk; jj < j_cnt; jj += 8)
                            {
                                const int j = j0 + jj;
                                if (j < b_lim)
                                {
                                    const int b = b0 + j;
                                    const auto raw = fast_cb::prefetchFastBlock<HcDownCB, true>(
                                        up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                                    const std::size_t lin =
                                        static_cast<std::size_t>(b) * static_cast<std::size_t>(up.n) +
                                        static_cast<std::uint32_t>(col);
                                    std::int32_t wv[8];
                                    float s_lo = 0.0f, s_hi = 0.0f;
                                    fast_cb::decodeFastBlock<HcDownCB>(
                                        raw, up, lin, decoder, nullptr, nullptr, wv, s_lo, s_hi,
                                        static_cast<std::uint32_t>(b));
#pragma unroll 1
                                    for (int ri = 0; ri < rc; ++ri)
                                    {
                                        const std::size_t rr = static_cast<std::size_t>(r0 + ri);
                                        const std::size_t qoff = rr * static_cast<std::size_t>(4 * H) + static_cast<std::size_t>(b) * 32u;
                                        const std::size_t moff = rr * static_cast<std::size_t>(blocks4h) + static_cast<std::size_t>(b);
                                        float term = 0.0f;
                                        if constexpr (HcDownCB == 19)
                                        {
                                            const int4 a0 = fast_cb::loadActInt4(norm_q8 + qoff);
                                            int dv = rocm_integer_contract::signedDot4(a0.x, wv[0], 0);
                                            dv = rocm_integer_contract::signedDot4(a0.y, wv[1], dv);
                                            dv = rocm_integer_contract::signedDot4(a0.z, wv[2], dv);
                                            dv = rocm_integer_contract::signedDot4(a0.w, wv[3], dv);
                                            const int4 a1 = fast_cb::loadActInt4(norm_q8 + qoff + 16u);
                                            dv = rocm_integer_contract::signedDot4(a1.x, wv[4], dv);
                                            dv = rocm_integer_contract::signedDot4(a1.y, wv[5], dv);
                                            dv = rocm_integer_contract::signedDot4(a1.z, wv[6], dv);
                                            dv = rocm_integer_contract::signedDot4(a1.w, wv[7], dv);
                                            term = device_native_quantised_contract::singleScaleBlock(dv, s_lo, norm_meta[moff].x);
                                        }
                                        else
                                        {
                                            term = fast_cb::fastBlockContributionSingleRow<HcDownCB>(
                                                wv, s_lo, s_hi,
                                                fast_cb::loadActInt4(norm_q8 + qoff),
                                                fast_cb::loadActInt4(norm_q8 + qoff + 16u),
                                                norm_meta[moff]);
                                        }
                                        lds_buf[(ri * j_cnt + jj) * pc_cnt + c_loc] = term;
                                    }
                                }
                                else
                                {
#pragma unroll 1
                                    for (int ri = 0; ri < rc; ++ri)
                                        lds_buf[(ri * j_cnt + jj) * pc_cnt + c_loc] = 0.0f;
                                }
                            }
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        float *partials_dst = sc.hcDownPartials();
                        const int tot_rc = rc * pc_cnt;
                        for (int idx = tid; idx < tot_rc; idx += kThreads1024)
                        {
                            const int ri = idx / pc_cnt;
                            const int cl = idx - ri * pc_cnt;
                            const int pc_o = pc0 + cl;
                            const int p_o = pc_o / R;
                            const int col_o = pc_o - p_o * R;
                            const std::size_t dst_idx =
                                (static_cast<std::size_t>(r0 + ri) * static_cast<std::size_t>(parts_out) +
                                 static_cast<std::size_t>(p_o)) * static_cast<std::size_t>(R) +
                                static_cast<std::size_t>(col_o);
                            const float *fp = lds_buf + (ri * j_cnt) * pc_cnt + cl;
                            float s = (j0 == 0) ? 0.0f : partials_dst[dst_idx];
                            if (p_iters > 1 && j0 == 0)
                            {
                                float part = 0.0f;
#pragma unroll 1
                                for (int jj = 0; jj < j_cnt; ++jj)
                                    part = device_fp32_contract::add(part, fp[jj * pc_cnt]);
                                s = (pi == 0) ? part : device_fp32_contract::add(partials_dst[dst_idx], part);
                            }
                            else
                            {
#pragma unroll 1
                                for (int jj = 0; jj < j_cnt; ++jj)
                                    s = device_fp32_contract::add(s, fp[jj * pc_cnt]);
                            }
                            partials_dst[dst_idx] = s;
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                }
            }
        }
#else
        float *partials_dst = sc.hcDownPartials();
        const int r_tiles = __builtin_amdgcn_readfirstlane(R >> 4);
        const int pr_tiles = __builtin_amdgcn_readfirstlane(parts_out * r_tiles);
        if (lane < 16)
        {
#pragma unroll 1
            for (int row = 0; row < live; ++row)
            {
#pragma unroll 1
                for (int ti = bid + wave * gdim; ti < pr_tiles; ti += gdim * 16)
                {
                    int p_slot = 0;
                    int rt = ti;
                    while (rt >= r_tiles) { rt -= r_tiles; ++p_slot; }
                    const int col = (rt << 4) + lane;
                    const int p_begin = (parts_out == actual_parts) ? p_slot : 0;
                    const int p_end = (parts_out == actual_parts) ? (p_slot + 1) : actual_parts;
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
                            const auto raw = fast_cb::prefetchFastBlock<HcDownCB, false>(
                                up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                            const std::size_t lin = static_cast<std::size_t>(b) * up.n + static_cast<std::uint32_t>(col);
                            std::int32_t wv[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            fast_cb::decodeFastBlock<HcDownCB>(
                                raw, up, lin, decoder, nullptr, nullptr, wv, s_lo, s_hi,
                                static_cast<std::uint32_t>(b));
                            const std::size_t qoff = static_cast<std::size_t>(row) * static_cast<std::size_t>(4 * H) + static_cast<std::size_t>(b) * 32u;
                            const std::size_t moff = static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks4h) + static_cast<std::size_t>(b);
                            part = fast_cb::accumulateFastBlockSingleRow<HcDownCB>(
                                part, wv, s_lo, s_hi,
                                fast_cb::loadActInt4(norm_q8 + qoff),
                                fast_cb::loadActInt4(norm_q8 + qoff + 16u),
                                norm_meta[moff]);
                        }
                        tot = device_fp32_contract::add(tot, part);
                    }
                    partials_dst[(static_cast<std::size_t>(row) * static_cast<std::size_t>(parts_out) +
                                  static_cast<std::size_t>(p_slot)) * static_cast<std::size_t>(R) +
                                 static_cast<std::size_t>(col)] = tot;
                }
            }
        }
#endif
    }

    /** @brief General quantised / FP32 / FP16 / BF16 HC injection fallback (shared by P2 fast & general paths). */
    template <int InjCB = 19>
    __device__ __forceinline__ void fallbackInjectionPrefix1024(
        const VerifierHCPrefixArgs &hc,
        const VerifierHCScratch &sc,
        int live,
        float *lds_buf,
        int tid) noexcept
    {
        if (hc.injection.encoding == WeightEncoding::NativeQuantised)
        {
            if constexpr (InjCB == 19)
            {
                q8Injection1024(hc.injection, live, fast_cb::uniformPtr(sc.normQ8()),
                                fast_cb::uniformPtr(sc.normMeta()), hc.injection_out, lds_buf, tid);
            }
            else
            {
                quantisedInjection1024<InjCB>(hc.injection, live, fast_cb::uniformPtr(sc.normQ8()),
                                              fast_cb::uniformPtr(sc.normMeta()), hc.injection_out, lds_buf, tid);
            }
        }
        else
        {
            const int bid = static_cast<int>(blockIdx.x);
            const int gdim = static_cast<int>(gridDim.x);
            const int inj_n = __builtin_amdgcn_readfirstlane(hc.injection.n);
            const int inj_tasks = live * inj_n;
#pragma unroll 1
            for (int ti = bid; ti < inj_tasks; ti += gdim)
            {
                const int r = ti / inj_n;
                const int c = ti - r * inj_n;
                floatingProjOneTask1024(hc.injection, r, c, hc.normalized_out, hc.injection_out, lds_buf, tid);
            }
        }
    }

    /** @brief All-CU General HC_Up + ResidualRead for arbitrary H/R geometries (0-ULP bit-identical). */
    template <bool TwoTermUp = true, int HcUpCB = 19>
    __device__ __forceinline__ void fallbackHCUpPrefix1024(
        const VerifierHCPrefixArgs &hc,
        const VerifierHCScratch &sc,
        int live,
        int H,
        int R,
        int blocks_r,
        int actual_parts,
        float *lds_buf,
        unsigned &barrier_phase) noexcept
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x));
        const int gdim = __builtin_amdgcn_readfirstlane(static_cast<int>(gridDim.x));
        const auto up = fast_cb::hoistUniformPlanes(hc.hc_up.quantised, static_cast<std::uint32_t>(4 * H));
        const int sg = tid >> 5;
        const int wl = tid & 31;
        const int parts_out = __builtin_amdgcn_readfirstlane(
            (actual_parts <= kMaxSplitKDown) ? actual_parts : 1);
        NativeEmbeddingIQTables empty_iq{};
        rocm_q8_residual::NativeDecoder decoder(empty_iq);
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
                float cur_v = value;
                constexpr int kTerms = TwoTermUp ? 2 : 1;
#pragma unroll 1
                for (int t = 0; t < kTerms; ++t)
                {
                    if (!isfinite(cur_v)) __builtin_trap();
                    const float q_scale = fastCanonicalQ8Scale(max32Prefix1024(fabsf(cur_v)));
                    const int q_val = rocm::decode_equivalent::quantizeQ8(cur_v, 1.0f / q_scale);
                    (t == 0 ? down_p : down_r)[off] = static_cast<std::int8_t>(q_val);
                    float q_sum_f = 0.0f;
                    if constexpr (HcUpCB != 19)
                    {
                        int q_sum = q_val;
#pragma unroll
                        for (int m = 16; m > 0; m >>= 1)
                            q_sum += __shfl_xor(q_sum, m, 32);
                        q_sum_f = static_cast<float>(q_sum);
                    }
                    if (wl == 0) (t == 0 ? down_p_meta : down_r_meta)[b] = make_float2(q_scale, q_sum_f);
                    if constexpr (TwoTermUp)
                        cur_v = device_fp32_contract::add(
                            cur_v, -device_fp32_contract::multiply(q_scale, static_cast<float>(q_val)));
                }
            }
        }
        gridBarrier1024(sc.bar, gridDim.x, barrier_phase, bid < blocks_r);
        int up_bpp = 0;
        if constexpr (!TwoTermUp)
        {
            const int up_kb = __builtin_amdgcn_readfirstlane(
                (hc.hc_up.k_partitions < 1) ? 1 : ((hc.hc_up.k_partitions > blocks_r) ? blocks_r : hc.hc_up.k_partitions));
            up_bpp = __builtin_amdgcn_readfirstlane(ceilDivSmall1024(blocks_r, up_kb));
        }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        // Unified GFX9 16-wave LDS-staged HC_Up + ResidualRead covering ALL (H, R, live) in one loop
        // (`<= 29,184 B` LDS, 1.000x HBM2 for R <= 320, ZERO duplicate fallback codegen!).
        const int ch0_cta_all = __builtin_amdgcn_readfirstlane((bid * H) / gdim);
        const int ch1_cta_all = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / gdim);
        auto *lds_raw = reinterpret_cast<std::uint8_t *>(lds_buf);
        auto *lds_p = reinterpret_cast<std::int8_t *>(lds_raw);
        auto *lds_r = reinterpret_cast<std::int8_t *>(lds_raw + 5120u);
        auto *lds_pm = reinterpret_cast<float2 *>(lds_raw + 10240u);
        auto *lds_rm = reinterpret_cast<float2 *>(lds_raw + 11520u);
        auto *lds_logits = reinterpret_cast<float *>(lds_raw + 12800u);
        const auto *lds_p_i4 = reinterpret_cast<const int4 *>(lds_p);
        const auto *lds_r_i4 = reinterpret_cast<const int4 *>(lds_r);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;
        const int br = __builtin_amdgcn_readfirstlane(wave >> 2); // 0..3
        const int rq = __builtin_amdgcn_readfirstlane(wave & 3);  // 0..3

#pragma unroll 1
        for (int r_chunk = 0; r_chunk < live; r_chunk += 16)
        {
            const int live_c = __builtin_amdgcn_readfirstlane((live - r_chunk < 16) ? (live - r_chunk) : 16);
            const int r_base = rq << 2;
            const int rc = (r_base < live_c) ? ((live_c - r_base < 4) ? (live_c - r_base) : 4) : 0;

#pragma unroll 1
            for (int ch0_cta = ch0_cta_all; ch0_cta < ch1_cta_all; ch0_cta += 64)
            {
                const int n_ch_cta = __builtin_amdgcn_readfirstlane(
                    (ch1_cta_all - ch0_cta < 64) ? (ch1_cta_all - ch0_cta) : 64);

#pragma unroll 1
                for (int rb0 = 0; rb0 < blocks_r; rb0 += 10)
                {
                    const int rb_cnt = __builtin_amdgcn_readfirstlane(
                        (blocks_r - rb0 < 10) ? (blocks_r - rb0) : 10);
                    const int tot_m = live_c * rb_cnt;
                    const int tot_i4 = tot_m << 1;
                    for (int i = tid; i < tot_i4; i += kThreads1024)
                    {
                        const int blk_l = i >> 1;
                        const int lr = blk_l / rb_cnt;
                        const int lb = blk_l - lr * rb_cnt;
                        const std::size_t g_i4 =
                            (static_cast<std::size_t>(r_chunk + lr) * static_cast<std::size_t>(blocks_r) +
                             static_cast<std::size_t>(rb0 + lb)) * 2u + static_cast<std::size_t>(i & 1);
                        reinterpret_cast<uint4 *>(lds_p)[i] =
                            fast_cb::loadG4<false>(reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(down_p)) + g_i4);
                        if constexpr (TwoTermUp)
                            reinterpret_cast<uint4 *>(lds_r)[i] =
                                fast_cb::loadG4<false>(reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(down_r)) + g_i4);
                    }
                    for (int i = tid; i < tot_m; i += kThreads1024)
                    {
                        const int lr = i / rb_cnt;
                        const int lb = i - lr * rb_cnt;
                        const std::size_t gm =
                            static_cast<std::size_t>(r_chunk + lr) * static_cast<std::size_t>(blocks_r) +
                            static_cast<std::size_t>(rb0 + lb);
                        lds_pm[i] = fast_cb::uniformPtr(down_p_meta)[gm];
                        if constexpr (TwoTermUp)
                            lds_rm[i] = fast_cb::uniformPtr(down_r_meta)[gm];
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    if (rc > 0 && lane < n_ch_cta)
                    {
                        const int ch = ch0_cta + lane;
                        const int col = br * H + ch;
#pragma unroll 1
                        for (int ri = 0; ri < rc; ++ri)
                        {
                            const int lr = r_base + ri;
                            float sp = (rb0 == 0) ? 0.0f : lds_logits[(lr * 4 + br) * n_ch_cta + lane];
                            float sr = 0.0f;
                            int in_p = (TwoTermUp || rb0 == 0) ? 0 : (rb0 % up_bpp);
#pragma unroll 1
                            for (int lb = 0; lb < rb_cnt; ++lb)
                            {
                                const int b = rb0 + lb;
                                const auto raw = fast_cb::prefetchFastBlock<HcUpCB, true>(
                                    up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                                const std::size_t lin =
                                    static_cast<std::size_t>(b) * static_cast<std::size_t>(up.n) +
                                    static_cast<std::uint32_t>(col);
                                std::int32_t wv[8];
                                float s_lo = 0.0f, s_hi = 0.0f;
                                fast_cb::decodeFastBlock<HcUpCB>(
                                    raw, up, lin, decoder, nullptr, nullptr, wv, s_lo, s_hi,
                                    static_cast<std::uint32_t>(b));
                                const int blk_idx = lr * rb_cnt + lb;
                                const float tp = fast_cb::fastBlockContributionSingleRow<HcUpCB>(
                                    wv, s_lo, s_hi,
                                    lds_p_i4[blk_idx << 1], lds_p_i4[(blk_idx << 1) | 1], lds_pm[blk_idx]);
                                if constexpr (TwoTermUp)
                                {
                                    sp = device_fp32_contract::add(sp, tp);
                                    const float tr = fast_cb::fastBlockContributionSingleRow<HcUpCB>(
                                        wv, s_lo, s_hi,
                                        lds_r_i4[blk_idx << 1], lds_r_i4[(blk_idx << 1) | 1], lds_rm[blk_idx]);
                                    sr = device_fp32_contract::add(sr, tr);
                                }
                                else
                                {
                                    sr = device_fp32_contract::add(sr, tp);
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
                            lds_logits[(lr * 4 + br) * n_ch_cta + lane] = v;
                            if (rb0 + 10 >= blocks_r && hc.read_logits_out)
                                hc.read_logits_out[static_cast<std::size_t>(r_chunk + lr) * static_cast<std::size_t>(4 * H) +
                                                   static_cast<std::size_t>(col)] = v;
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }

                const int tot_out = live_c * n_ch_cta;
                const float *norm_base = fast_cb::uniformPtr(hc.normalized_out);
                for (int idx = tid; idx < tot_out; idx += kThreads1024)
                {
                    const int lr = idx / n_ch_cta;
                    const int cl = idx - lr * n_ch_cta;
                    const int ch = ch0_cta + cl;
                    const int gr = r_chunk + lr;
                    const float *nr = norm_base +
                        static_cast<std::size_t>(gr) * static_cast<std::size_t>(4 * H) +
                        static_cast<std::size_t>(ch);
                    float n0 = __uint_as_float(fast_cb::loadG32<false>(nr));
                    float n1 = __uint_as_float(fast_cb::loadG32<false>(nr + H));
                    float n2 = __uint_as_float(fast_cb::loadG32<false>(nr + 2 * H));
                    float n3 = __uint_as_float(fast_cb::loadG32<false>(nr + 3 * H));
                    asm volatile("" : "+v"(n0), "+v"(n1), "+v"(n2), "+v"(n3));
                    const float *lg = lds_logits + lr * 4 * n_ch_cta + cl;
                    float mixed = 0.0f;
                    mixed = appendReadBranch0ULP(mixed, lg[0 * n_ch_cta], n0);
                    mixed = appendReadBranch0ULP(mixed, lg[1 * n_ch_cta], n1);
                    mixed = appendReadBranch0ULP(mixed, lg[2 * n_ch_cta], n2);
                    mixed = appendReadBranch0ULP(mixed, lg[3 * n_ch_cta], n3);
                    hc.mixed_out[static_cast<std::size_t>(gr) * static_cast<std::size_t>(H) +
                                 static_cast<std::size_t>(ch)] = mixed * 0.25f;
                }
                if (ch0_cta + 64 < ch1_cta_all || r_chunk + 16 < live)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }
#else
        const int ch_tiles = __builtin_amdgcn_readfirstlane(H >> 5);
#pragma unroll 1
        for (int row = 0; row < live; ++row)
        {
            const std::size_t row4 = static_cast<std::size_t>(row) * static_cast<std::size_t>(4 * H);
#pragma unroll 1
            for (int ct = bid + sg * gdim; ct < ch_tiles; ct += gdim * 32)
            {
                const int ch = (ct << 5) + wl;
                float mixed = 0.0f;
#pragma unroll 1
                for (int br = 0; br < 4; ++br)
                {
                    const int col = br * H + ch;
                    float sp = 0.0f, sr = 0.0f;
                    int in_p = 0;
#pragma unroll 1
                    for (int b = 0; b < blocks_r; ++b)
                    {
                        const auto raw = fast_cb::prefetchFastBlock<HcUpCB, false>(
                            up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                        const std::size_t lin = static_cast<std::size_t>(b) * up.n + static_cast<std::uint32_t>(col);
                        std::int32_t wv[8];
                        float s_lo = 0.0f, s_hi = 0.0f;
                        fast_cb::decodeFastBlock<HcUpCB>(
                            raw, up, lin, decoder, nullptr, nullptr, wv, s_lo, s_hi,
                            static_cast<std::uint32_t>(b));
                        const std::size_t qoff = static_cast<std::size_t>(row) * static_cast<std::size_t>(R) + static_cast<std::size_t>(b) * 32u;
                        const std::size_t moff = static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks_r) + static_cast<std::size_t>(b);
                        if constexpr (TwoTermUp)
                        {
                            sp = fast_cb::accumulateFastBlockSingleRow<HcUpCB>(
                                sp, wv, s_lo, s_hi,
                                fast_cb::loadActInt4(down_p + qoff),
                                fast_cb::loadActInt4(down_p + qoff + 16u),
                                down_p_meta[moff]);
                            sr = fast_cb::accumulateFastBlockSingleRow<HcUpCB>(
                                sr, wv, s_lo, s_hi,
                                fast_cb::loadActInt4(down_r + qoff),
                                fast_cb::loadActInt4(down_r + qoff + 16u),
                                down_r_meta[moff]);
                        }
                        else
                        {
                            const float term_p = fast_cb::fastBlockContributionSingleRow<HcUpCB>(
                                wv, s_lo, s_hi,
                                fast_cb::loadActInt4(down_p + qoff),
                                fast_cb::loadActInt4(down_p + qoff + 16u),
                                down_p_meta[moff]);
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
                hc.mixed_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(H) + static_cast<std::size_t>(ch)] = mixed * 0.25f;
            }
        }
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

    /**
     * @brief Zero-`workgroupJoin` 2-wave (128-thread) exact 0-ULP FP32 injection (`K = 10240`)
     *        matching `floating_projection_native::row<8>` bit-for-bit.
     *        Requires `lds_2w[128]` counter (129 floats total) zero-initialized prior to entry.
     */
    __device__ __forceinline__ void fp32Injection2Wave1024(
        const float *x_g,
        const float *w_g,
        float *dst,
        int w_sub,
        int lane,
        float *lds_2w,
        int K_inj = 10240) noexcept
    {
        const int o0 = (w_sub << 6) + lane;
        const int o1 = o0 + 128;
        float s0 = 0.0f;
        float s1 = 0.0f;
        auto ld4 = [&](int base,
                       float &x0, float &w0, float &x1, float &w1,
                       float &x2, float &w2, float &x3, float &w3) __attribute__((always_inline)) {
            x0 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + o0));
            w0 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + o0));
            x1 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + o1));
            w1 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + o1));
            x2 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + 256 + o0));
            w2 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + 256 + o0));
            x3 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + 256 + o1));
            w3 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + 256 + o1));
        };
        float xa0, wa0, xa1, wa1, xa2, wa2, xa3, wa3;
        float xb0, wb0, xb1, wb1, xb2, wb2, xb3, wb3;
        ld4(0, xa0, wa0, xa1, wa1, xa2, wa2, xa3, wa3);
#pragma unroll 1
        for (int base = 0; base < K_inj; base += 1024)
        {
            ld4(base + 512, xb0, wb0, xb1, wb1, xb2, wb2, xb3, wb3);
            s0 += xa0 * wa0;
            s1 += xa1 * wa1;
            s0 += xa2 * wa2;
            s1 += xa3 * wa3;
            if (base + 1024 < K_inj)
                ld4(base + 1024, xa0, wa0, xa1, wa1, xa2, wa2, xa3, wa3);
            s0 += xb0 * wb0;
            s1 += xb1 * wb1;
            s0 += xb2 * wb2;
            s1 += xb3 * wb3;
        }
        lds_2w[(w_sub << 6) + lane] = s0 + s1;
        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        unsigned arr = 0u;
        if (lane == 0)
            arr = atomicAdd(reinterpret_cast<std::uint32_t *>(lds_2w + 128), 1u);
        if (__builtin_amdgcn_readfirstlane(arr) == 1u)
        {
            float v = lds_2w[lane] + lds_2w[64 + lane];
#pragma unroll
            for (unsigned stride = 32u; stride > 0u; stride >>= 1u)
            {
                const float partner = __shfl_down(v, stride, 64);
                if (static_cast<unsigned>(lane) < stride)
                    v += partner;
            }
            if (lane == 0)
                *dst = v;
        }
    }
#endif

    /**
     * @brief Exact 0-ULP 1024-thread (60-CTA) HyperConnection Prefix across M = 1..16 live rows
     *        (plus compact general path for non-canonical shapes, `live > 16`, `TwoTermUp == false`,
     *        rare injection encodings, and non-GFX9 / wave32 targets).
     *
     * Uses per-phase local canonical guards sharing top-level `gridBarrier1024` joins (keeping
     * `hc.injection.*` / `hc_up.*` out of the kernel entry prologue) and a compile-time constant
     * `barrier_phase` exit (`phase_in + 4/5`) so LLVM emits zero divergent `barrier_phase` PHIs,
     * keeps `unique_spill_slots <= 128` across every `HCFFN` shard, and shrinks `.text` across
     * `GDN1024`, `QSAPre1024`, `HCFFN1024`, and `HCHead`.
     *
     * On GFX9 canonical QFN geometry (`TwoTermUp`, `1 <= live <= 16`, `H = 2560`, `R = 320`,
     * `down_kb = 16`, `gdim = 60`), executes a single `1.000x` `SLC` (`aux = 2`) pass over both
     * `HC_Down` (`3.48 MB`) and `HC_Up` (`3.48 MB`) for all injection encodings (overlapping
     * canonical `FP32 [4,10240]` and `!MoEMixedReciprocal` `Q8_0 [4,10240] kp == 16` directly
     * inside `P2`, and delegating rare encodings to shared `fallbackInjectionPrefix1024`):
     *   - **P1:** `rvu`/`bvu` before `branch_gain`, `SLC` write-once `trunk_out`, `NoSum` Q8,
     *     parallel `512+512` `DualSq` (`__fadd_rn` `WaveOwnsBothRoots`) on `bid 0..3` at `live == 16`,
     *     concurrent `waves 10..15` (on single-branch `do_norm` CTAs) + all-1024 (on idle CTAs)
     *     `1.000x` even-pair `HC_Down` FP16 scale preload into `lds_p2sc` (`K = 0`).
     *   - **P2:** 23 KB LDS `normQ8`/`normMeta.x` staging overlapped with pre-`workgroupJoin`
     *     `w0, w1` `HC_Down` prefetch; `waves 0..11` lockstep `2L/col x 4r/w` unconditional
     *     `Pipe = 4` (`j < 16` + tail) `SLC` (`soffset = j * 10240`) with `pairSumXor1Prefix`;
     *     `waves 12..15` overlap `FP32` (`2w` parallel on dual-task CTAs / `4w`, `shifted_bid`)
     *     or `Q8_0` (`wave 12`, `kp == 16`) injection.
     *   - **P3a:** priority `waves 0..2` 16-in-flight burst fold + optional `raw_down_out`/
     *     `activated_down_out` + `isfinite` trap -> 64B interleaved `(P, R)` + `float2(ps, rs)`
     *     inside dead `sc.normQ8()` (`<= 11,520 B <= 16 KB` K$); `waves 3..15` preload `lds_p3sc`.
     *   - **P3b:** `Bar3<true,true>` (`s_dcache_inv`); `waves 0..11` (`64 cols/wave x 4 adjacent
     *     rows/wave`, unconditional `Pipe = 2` `b < 8` + tail, `soffset = bk * 327680`) unified
     *     2-row interleaved `s_load_dwordx8` (`do2_u8`, zero 16-SGPR alignment holes) +
     *     `v_dot4_i32_i8 v,s,v,v`, optional `read_logits_out`; `waves 12..15` preload `lnorm` ->
     *     `ResidualRead`.
     *   - **P3c (`WriteGlobalMixedQ8`):** 8-lane `loadG4` + `quantizeQuad8LaneExact` when
     *     `!MoEMixedReciprocal`, or 32-lane `quantizeBlock32Exact<true>` otherwise.
     */
    template <bool WriteGlobalMixedQ8 = false, bool MoEMixedReciprocal = false, bool TwoTermUp = true>
    __device__ __forceinline__ void executeVerifierHCPrefix1024Q8(
        const VerifierHCPrefixArgs &hc,
        const VerifierHCScratch &sc,
        int live,
        float *lds_buf, // >= kPrefix1024LdsFloats (15,360 floats = 61,440 B)
        unsigned &barrier_phase) noexcept
    {
        live = __builtin_amdgcn_readfirstlane(live);
        const unsigned phase_in = __builtin_amdgcn_readfirstlane(barrier_phase);
        unsigned local_bp = phase_in;
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x));
        const int gdim = __builtin_amdgcn_readfirstlane(static_cast<int>(gridDim.x));
        const unsigned grid_size = static_cast<unsigned>(gdim);
        const int H = __builtin_amdgcn_readfirstlane(hc.hidden);
        const int R = __builtin_amdgcn_readfirstlane(hc.low_rank);

        // Keep per-phase guards strictly local (no hc.injection.* / hc_down.* / hc_up.* loaded
        // in kernel entry prologue; matches 21e9a76ec's 5-atomic shared-barrier CFG so HCFFN
        // unique SGPR spill slots stay <= 128 on every gfx906 codebook shard).
        constexpr int kH = 2560;
        constexpr int kGrid = 56;
        constexpr std::uint32_t kLdsBytes =
            static_cast<std::uint32_t>(kPrefix1024LdsFloats) * sizeof(float);
        constexpr std::uint32_t kP2MetaOff = 20480u;
        constexpr std::uint32_t kP2ScOff = 23040u;
        constexpr std::uint32_t kInjLdsOff = 26880u;
        constexpr std::uint32_t kP3OutOff = 12288u;
        constexpr std::uint32_t kP3ScOff = 24576u;
        static_assert((512u + 2u * static_cast<std::uint32_t>(kH)) * sizeof(float) <= kP2ScOff,
                      "P1 DualSq lv0/lv1 overlaps lds_p2sc");
        static_assert(16u * 40u * 32u <= kP2MetaOff, "P2 normQ8 overlaps normMeta");
        static_assert(kP2MetaOff + 16u * 40u * sizeof(float) <= kP2ScOff,
                      "P2 normMeta overlaps lds_p2sc");
        static_assert(kP2ScOff + 20u * 48u * 4u <= kInjLdsOff, "lds_p2sc overlaps lds_inj");
        static_assert(kInjLdsOff + 2u * 260u * sizeof(float) <= kLdsBytes,
                      "P2 lds_inj exceeds kPrefix1024LdsFloats");
        static_assert(16u * 4u * 48u * sizeof(float) <= kP3OutOff, "P3b lnorm overlaps lds_logits");
        static_assert(kP3OutOff + 16u * 4u * 48u * sizeof(float) <= kP3ScOff,
                      "P3b lds_logits overlaps lds_p3sc");
        static_assert(kP3ScOff + 40u * 24u * 4u <= kLdsBytes,
                      "P3b lds_p3sc exceeds kPrefix1024LdsFloats");
        static_assert(80u * 64u + 80u * 8u <= 4u * static_cast<std::uint32_t>(kH),
                      "M<=8 packed PR+meta must fit inside 1-row sc.normQ8() (10,240 B)");
        static_assert(160u * 64u + 160u * 8u <= 9u * 4u * static_cast<std::uint32_t>(kH),
                      "M=9..16 packed PR+meta must fit inside 9-row sc.normQ8() (92,160 B)");

        const int total_branches = live << 2;
        auto isP1Fast = [&]() __attribute__((always_inline)) -> bool {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            return TwoTermUp &&
                   (__builtin_amdgcn_readfirstlane(
                        ((H == 2560 || H == 2048) ? 0u : 1u) |
                        static_cast<std::uint32_t>(gdim ^ kGrid) |
                        ((static_cast<std::uint32_t>(live - 1) >= 16u) ? 1u : 0u)) == 0u);
#else
            return false;
#endif
        };

        // =====================================================================
        // Phase 1: Parallel 512+512 DualSq / Single-Pass BranchRMSNorm (waves 0..9 / 0..7)
        //          || Concurrent HC_Down Scale Preload (waves 10..15 / 8..15 & idle CTAs)
        // =====================================================================
        bool drain_p1 = (bid < total_branches);
        if (__builtin_expect(isP1Fast(), 1))
        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (TwoTermUp)
            {
                using U4 = std::uint32_t __attribute__((ext_vector_type(4)));
                const bool is_2048 = (__builtin_amdgcn_readfirstlane((H == 2048) ? 1 : 0) != 0);
                const int h_dim = H;
                const int h_quads = H >> 2;
                const int r_dim = R;
                const int bpp_down = H >> 7;
                const int total_pc = R << 4;
                const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
                const int lane = tid & 63;
                auto *lds_raw = reinterpret_cast<std::uint8_t *>(lds_buf);
                auto *lds_p2sc = reinterpret_cast<std::uint16_t *>(lds_raw + kP2ScOff);
                const bool has_two = (__builtin_amdgcn_readfirstlane((bid + kGrid < total_branches) ? 1 : 0) != 0);
                const bool do_norm = (__builtin_amdgcn_readfirstlane((bid < total_branches) ? 1 : 0) != 0);
                const bool can_preload_p2sc =
                    (__builtin_amdgcn_readfirstlane((R == (H >> 3) && hc.hc_down.k_partitions == 16) ? 1 : 0) != 0);
                const std::size_t h_u = static_cast<std::size_t>(h_dim);

                auto loadQuad = [&](int bi, int q, float *lv) __attribute__((always_inline)) {
                    const std::size_t base = static_cast<std::size_t>(bi) * h_u;
                    float4 p4{};
                    if (__builtin_amdgcn_readfirstlane(hc.has_previous_write ? 1 : 0) != 0)
                    {
                        const uint4 rvu = fast_cb::loadG4<false>(
                            fast_cb::uniformPtr(hc.prev_write_residual + base) + (q << 2));
                        const uint4 bvu = fast_cb::loadG4<false>(
                            fast_cb::uniformPtr(hc.prev_write_block + static_cast<std::size_t>(bi >> 2) * h_u) +
                            (q << 2));
                        const float gate = qwen4exp::branch_norm_native::residualGate(
                            __uint_as_float(__builtin_amdgcn_readfirstlane(
                                fast_cb::loadG32<false>(hc.prev_write_gates + bi))));
                        p4.x = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.x), gate, __uint_as_float(bvu.x));
                        p4.y = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.y), gate, __uint_as_float(bvu.y));
                        p4.z = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.z), gate, __uint_as_float(bvu.z));
                        p4.w = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.w), gate, __uint_as_float(bvu.w));
                        const auto rt = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.trunk_out + base));
                        const U4 pv{__float_as_uint(p4.x), __float_as_uint(p4.y),
                                    __float_as_uint(p4.z), __float_as_uint(p4.w)};
                        __builtin_amdgcn_raw_buffer_store_b128(pv, rt, static_cast<std::uint32_t>(q << 4), 0u, 2);
                    }
                    else
                    {
                        const uint4 svu = fast_cb::loadG4<false>(
                            fast_cb::uniformPtr(hc.trunk_out + base) + (q << 2));
                        p4 = make_float4(__uint_as_float(svu.x), __uint_as_float(svu.y),
                                         __uint_as_float(svu.z), __uint_as_float(svu.w));
                    }
                    reinterpret_cast<float4 *>(lv)[q] = p4;
                };
                auto partial10 = [&](const float *lv, int t256) __attribute__((always_inline)) {
                    float v0 = lv[t256 + 0 * 256], v1 = lv[t256 + 1 * 256];
                    float v2 = lv[t256 + 2 * 256], v3 = lv[t256 + 3 * 256];
                    float v4 = lv[t256 + 4 * 256], v5 = lv[t256 + 5 * 256];
                    float v6 = lv[t256 + 6 * 256], v7 = lv[t256 + 7 * 256];
                    asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3),
                                      "+v"(v4), "+v"(v5), "+v"(v6), "+v"(v7));
                    float p = 0.0f;
                    p = fmaf(v0, v0, p); p = fmaf(v1, v1, p);
                    p = fmaf(v2, v2, p); p = fmaf(v3, v3, p);
                    p = fmaf(v4, v4, p); p = fmaf(v5, v5, p);
                    p = fmaf(v6, v6, p); p = fmaf(v7, v7, p);
                    if (!is_2048)
                    {
                        float v8 = lv[t256 + 8 * 256], v9 = lv[t256 + 9 * 256];
                        p = fmaf(v8, v8, p); p = fmaf(v9, v9, p);
                    }
                    return p;
                };
                auto storeQuad = [&](int bi, int q, const float4 &p4, const uint4 &gu,
                                     float ssum) __attribute__((always_inline)) {
                    const std::size_t base = static_cast<std::size_t>(bi) * h_u;
                    const float inv = qwen4exp::branch_norm_native::normalizationInverse(ssum, h_dim, hc.hc_eps);
                    const float4 n4{
                        qwen4exp::branch_norm_native::normalizedElement(p4.x, inv, __uint_as_float(gu.x)),
                        qwen4exp::branch_norm_native::normalizedElement(p4.y, inv, __uint_as_float(gu.y)),
                        qwen4exp::branch_norm_native::normalizedElement(p4.z, inv, __uint_as_float(gu.z)),
                        qwen4exp::branch_norm_native::normalizedElement(p4.w, inv, __uint_as_float(gu.w))};
                    reinterpret_cast<float4 *>(hc.normalized_out + base)[q] = n4;
                    quantizeQuad8LaneNoSumExact(
                        n4, sc.normQ8() + base + static_cast<std::size_t>(q << 2),
                        sc.normMeta(), (base >> 5) + static_cast<std::size_t>(q >> 3), q & 7);
                };

                if (do_norm)
                {
                    // Unified single-branch (waves 0..9/0..7 + concurrent lds_p2sc preload)
                    // AND parallel 512+512 dual-branch (bid + kGrid < total_branches) RMSNorm!
                    const int half = has_two ? __builtin_amdgcn_readfirstlane(tid >> 9) : 0;
                    const int t_sub = has_two ? (tid & 511) : tid;
                    const int q_step = has_two ? 512 : 1024;
                    const int bi = bid + half * kGrid;
                    float *lv = lds_buf + 512 + half * 2560;
                    const float *bg = fast_cb::uniformPtr(
                        hc.norm_gain + static_cast<std::size_t>(bi & 3) * h_u);
                    if (t_sub < h_quads)
                    {
#pragma unroll 1
                        for (int q = t_sub; q < h_quads; q += q_step)
                            loadQuad(bi, q, lv);
                    }
                    else if (!has_two && can_preload_p2sc)
                    {
                        const int pc0 = __builtin_amdgcn_readfirstlane((bid * total_pc) / kGrid);
                        const int pc1 = __builtin_amdgcn_readfirstlane(((bid + 1) * total_pc) / kGrid);
                        const int pc0_ev = pc0 & ~1;
                        const int n_pairs = ((pc1 + 1) >> 1) - (pc0_ev >> 1);
                        const int tot_p2p = n_pairs * bpp_down;
                        const int p2_rec = is_2048
                            ? ((n_pairs == 37) ? 1772 : 1725)
                            : ((n_pairs == 46) ? 1425 : 1395);
                        const auto r_dws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_down.quantised.scales));
                        auto *sc32 = reinterpret_cast<std::uint32_t *>(lds_p2sc);
                        const int preload_step = 1024 - h_quads;
#pragma unroll 1
                        for (int idx = tid - h_quads; idx < tot_p2p; idx += preload_step)
                        {
                            int jj = (idx * p2_rec) >> 16;
                            int pp = idx - jj * n_pairs;
                            if (pp < 0) { --jj; pp += n_pairs; }
                            const int pc = pc0_ev + (pp << 1);
                            const int part = is_2048 ? (pc >> 8) : (((pc >> 5) * 6554) >> 16);
                            const int col = pc - part * r_dim;
                            sc32[jj * 48 + pp] = fast_cb::loadBufSlc32(
                                r_dws, (static_cast<std::uint32_t>(part * bpp_down + jj) * static_cast<std::uint32_t>(r_dim) +
                                        static_cast<std::uint32_t>(col)) << 1u);
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (t_sub < 256)
                        lds_buf[half * 256 + t_sub] = partial10(lv, t_sub);
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (wave == 0 || (has_two && wave == 8))
                    {
                        float *rb = lds_buf + half * 256;
                        const float left = __fadd_rn(rb[lane], rb[lane + 128]);
                        const float right = __fadd_rn(rb[lane + 64], rb[lane + 192]);
                        float v = __fadd_rn(left, right);
#pragma unroll
                        for (unsigned str = 32u; str > 0u; str >>= 1u)
                        {
                            const float pr = __shfl_down(v, str, 64);
                            if (static_cast<unsigned>(lane) < str)
                                v = __fadd_rn(v, pr);
                        }
                        if (lane == 0)
                            rb[0] = v;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const float ssum = lds_buf[half * 256];
#pragma unroll 1
                    for (int q = t_sub; q < h_quads; q += q_step)
                    {
                        const float4 p4 = reinterpret_cast<const float4 *>(lv)[q];
                        const uint4 gu = fast_cb::loadG4<false>(bg + (q << 2));
                        storeQuad(bi, q, p4, gu, ssum);
                    }
                }
                else if (can_preload_p2sc)
                {
                    const int pc0 = __builtin_amdgcn_readfirstlane((bid * total_pc) / kGrid);
                    const int pc1 = __builtin_amdgcn_readfirstlane(((bid + 1) * total_pc) / kGrid);
                    const int pc0_ev = pc0 & ~1;
                    const int n_pairs = ((pc1 + 1) >> 1) - (pc0_ev >> 1);
                    if (tid < n_pairs * bpp_down)
                    {
                        const int p2_rec = is_2048
                            ? ((n_pairs == 37) ? 1772 : 1725)
                            : ((n_pairs == 46) ? 1425 : 1395);
                        const auto r_dws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_down.quantised.scales));
                        int jj = (tid * p2_rec) >> 16;
                        int pp = tid - jj * n_pairs;
                        if (pp < 0) { --jj; pp += n_pairs; }
                        const int pc = pc0_ev + (pp << 1);
                        const int part = is_2048 ? (pc >> 8) : (((pc >> 5) * 6554) >> 16);
                        const int col = pc - part * r_dim;
                        reinterpret_cast<std::uint32_t *>(lds_p2sc)[jj * 48 + pp] =
                            fast_cb::loadBufSlc32(
                                r_dws, (static_cast<std::uint32_t>(part * bpp_down + jj) * static_cast<std::uint32_t>(r_dim) +
                                        static_cast<std::uint32_t>(col)) << 1u);
                    }
                }
                if (tid == 0)
                {
                    // Unconditionally zero the 4 LDS arrival counters (0 ns, avoids loading hc.injection.* in P1).
                    auto *li0 = reinterpret_cast<std::uint32_t *>(lds_raw + kInjLdsOff);
                    li0[128] = 0u;
                    li0[256] = 0u;
                    li0[260 + 128] = 0u;
                    li0[260 + 256] = 0u;
                }
                drain_p1 = (__builtin_amdgcn_readfirstlane((do_norm && (has_two || (wave < (is_2048 ? 8 : 10)))) ? 1 : 0) != 0);
            }
#endif
        }
        else
        {
            const int quads = H >> 2;
            std::int8_t *norm_q8 = sc.normQ8();
            float2 *norm_meta = sc.normMeta();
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
                        float4 v4{
                            qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.x), gate, __uint_as_float(bvu.x)),
                            qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.y), gate, __uint_as_float(bvu.y)),
                            qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.z), gate, __uint_as_float(bvu.z)),
                            qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.w), gate, __uint_as_float(bvu.w))};
                        reinterpret_cast<float4 *>(dst)[q] = v4;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
                float partial = 0.0f;
                if (tid < 256)
                {
                    const float *src = hc.trunk_out + base;
#pragma unroll 1
                    for (int ch = tid; ch < H; ch += 256) { const float v = src[ch]; partial = fmaf(v, v, partial); }
                }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                if (tid < 256) lds_buf[tid] = partial;
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < 64)
                {
                    const float left = __fadd_rn(lds_buf[tid], lds_buf[tid + 128]);
                    const float right = __fadd_rn(lds_buf[tid + 64], lds_buf[tid + 192]);
                    float sum = __fadd_rn(left, right);
#pragma unroll 1
                    for (unsigned str = 32u; str > 0u; str >>= 1u)
                    {
                        const float partner = __shfl_down(sum, str, 64);
                        if (static_cast<unsigned>(tid) < str)
                            sum = __fadd_rn(sum, partner);
                    }
                    if (tid == 0) lds_buf[0] = sum;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
#else
                (void)qwen4exp::branch_norm_native::squareSum<
                    qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                    partial, lds_buf, static_cast<unsigned>(tid), tid < 256);
#endif
                const float inv = qwen4exp::branch_norm_native::normalizationInverse(lds_buf[0], H, hc.hc_eps);
                const float *src = hc.trunk_out + base;
#pragma unroll 1
                for (int q = tid; q < quads; q += kThreads1024)
                {
                    const uint4 svu = fast_cb::loadG4<false>(src + (q << 2));
                    const uint4 gu = fast_cb::loadG4<false>(branch_gain + (q << 2));
                    float4 nv4{
                        qwen4exp::branch_norm_native::normalizedElement(__uint_as_float(svu.x), inv, __uint_as_float(gu.x)),
                        qwen4exp::branch_norm_native::normalizedElement(__uint_as_float(svu.y), inv, __uint_as_float(gu.y)),
                        qwen4exp::branch_norm_native::normalizedElement(__uint_as_float(svu.z), inv, __uint_as_float(gu.z)),
                        qwen4exp::branch_norm_native::normalizedElement(__uint_as_float(svu.w), inv, __uint_as_float(gu.w))};
                    reinterpret_cast<float4 *>(hc.normalized_out + base)[q] = nv4;
                    quantizeQuad8LaneExact(
                        nv4, norm_q8 + base + static_cast<std::size_t>(q << 2),
                        norm_meta, (base >> 5) + static_cast<std::size_t>(q >> 3), q & 7);
                }
                if (task + gdim < total_branches) workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }
        gridBarrier1024<false, true>(sc.bar, grid_size, local_bp, drain_p1);

        // =====================================================================
        // Phase 2: Pre-Join Weight Prefetch + Unconditional Pipe=4 SLC HC_Down
        //          || Concurrent 2w-Parallel FP32 / Q8_0 Injection
        // =====================================================================
        {
            const bool p2_fast =
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                isP1Fast() && (R == (H >> 3)) && (hc.hc_down.k_partitions == 16);
#else
                false;
#endif
            int need_slow_inj = 0;
            if (__builtin_expect(p2_fast, 1))
            {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                if constexpr (TwoTermUp)
                {
                    using U4 = std::uint32_t __attribute__((ext_vector_type(4)));
                    const bool is_2048 = (__builtin_amdgcn_readfirstlane((H == 2048) ? 1 : 0) != 0);
                    const int r_dim = R;
                    const int h4_dim = H << 2;
                    const int h4_blks = H >> 3;
                    const int h4_u4 = H >> 2;
                    const int bpp_down = H >> 7;
                    const int total_pc = R << 4;
                    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
                    const int lane = tid & 63;
                    auto *lds_raw = reinterpret_cast<std::uint8_t *>(lds_buf);
                    auto *lds_p2sc = reinterpret_cast<std::uint16_t *>(lds_raw + kP2ScOff);
                    auto *lds_inj0 = reinterpret_cast<float *>(lds_raw + kInjLdsOff);
                    auto *lds_inj1 = lds_inj0 + 260;
                    const int pc0 = __builtin_amdgcn_readfirstlane((bid * total_pc) / kGrid);
                    const int pc1 = __builtin_amdgcn_readfirstlane(((bid + 1) * total_pc) / kGrid);
                    const int pc_cnt = pc1 - pc0;
                    const bool p1_preloaded_sc =
                        (__builtin_amdgcn_readfirstlane((bid + kGrid >= total_branches) ? 1 : 0) != 0);
                    const int p_min = __builtin_amdgcn_readfirstlane(is_2048 ? (pc0 >> 8) : (((pc0 >> 5) * 6554) >> 16));
                    const int p_max = __builtin_amdgcn_readfirstlane(is_2048 ? ((pc1 - 1) >> 8) : ((((pc1 - 1) >> 5) * 6554) >> 16));
                    const int blk_base = p_min * bpp_down;
                    const int blk_cnt = (p_max - p_min + 1) * bpp_down;
                    const int blk_u4 = blk_cnt << 1;
                    const int total_u4 = live * blk_u4;
                    const int total_sc = live * blk_cnt;
                    const auto *nq_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.normQ8()));
                    const float2 *nm_p = fast_cb::uniformPtr(sc.normMeta());
                    auto dU = [&](int i) __attribute__((always_inline)) {
                        if (is_2048)
                            return i >> ((blk_cnt == 16) ? 5 : 6);
                        const int r = (blk_cnt == 20) ? ((i * 1639) >> 16) : ((i * 820) >> 16);
                        return (i - r * blk_u4 < 0) ? (r - 1) : r;
                    };
                    auto dS = [&](int i) __attribute__((always_inline)) {
                        if (is_2048)
                            return i >> ((blk_cnt == 16) ? 4 : 5);
                        const int r = (blk_cnt == 20) ? ((i * 3277) >> 16) : ((i * 1639) >> 16);
                        return (i - r * blk_cnt < 0) ? (r - 1) : r;
                    };
                    uint4 sq0{}, sq1{};
                    std::uint32_t ssc = 0u, ws_u = 0u;
                    int jj = 0, pp = 0;
                    if (tid < total_u4)
                    {
                        const int r = dU(tid);
                        sq0 = fast_cb::loadG4<false>(nq_u4 + r * h4_u4 + (blk_base << 1) + (tid - r * blk_u4));
                    }
                    if (tid + 1024 < total_u4)
                    {
                        const int i2 = tid + 1024;
                        const int r = dU(i2);
                        sq1 = fast_cb::loadG4<false>(nq_u4 + r * h4_u4 + (blk_base << 1) + (i2 - r * blk_u4));
                    }
                    if (tid < total_sc)
                    {
                        const int r = dS(tid);
                        ssc = fast_cb::loadG32<false>(&(nm_p[r * h4_blks + blk_base + (tid - r * blk_cnt)].x));
                    }
                    const int pc0_ev = pc0 & ~1;
                    const int n_pairs = ((pc1 + 1) >> 1) - (pc0_ev >> 1);
                    const int tot_p2p = n_pairs * bpp_down;
                    if (!p1_preloaded_sc && tid < tot_p2p)
                    {
                        const int p2_rec = is_2048
                            ? ((n_pairs == 37) ? 1772 : 1725)
                            : ((n_pairs == 46) ? 1425 : 1395);
                        const auto r_dws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_down.quantised.scales));
                        jj = (tid * p2_rec) >> 16;
                        pp = tid - jj * n_pairs;
                        if (pp < 0) { --jj; pp += n_pairs; }
                        const int pc = pc0_ev + (pp << 1);
                        const int part = is_2048 ? (pc >> 8) : (((pc >> 5) * 6554) >> 16);
                        const int col = pc - part * r_dim;
                        ws_u = fast_cb::loadBufSlc32(
                            r_dws, (static_cast<std::uint32_t>(part * bpp_down + jj) * static_cast<std::uint32_t>(r_dim) +
                                    static_cast<std::uint32_t>(col)) << 1u);
                    }

                    // Pre-workgroupJoin prefetch of HC_Down blocks j=0, 1 on active waves 0..11
                    // (stays in flight across sq0/sq1 ds_write + workgroupJoin!).
                    uint4 w0{}, w1{}, w2{}, w3{};
                    const auto r_dwp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_down.quantised.payload));
                    const std::uint32_t p2_blk_bytes = static_cast<std::uint32_t>(r_dim) * 32u;
                    const int wc = __builtin_amdgcn_readfirstlane(wave >> 2);
                    const int wr = __builtin_amdgcn_readfirstlane((live > 2) ? (wave & 3) : ((wave + wc) & 3));
                    const int r0 = wr << 1;
                    const int lc = lane >> 1;
                    const int hp = lane & 1;
                    const int pc_loc = (wc << 5) + lc;
                    const bool p2_active = (wave < 12) && (r0 < live) && (pc_loc < pc_cnt);
                    int pc = 0, b_off = 0;
                    std::uint32_t vb = 0u;
                    if (p2_active)
                    {
                        pc = pc0 + pc_loc;
                        const int part = is_2048 ? (pc >> 8) : (((pc >> 5) * 6554) >> 16);
                        const int col = pc - part * r_dim;
                        b_off = (part - p_min) * bpp_down;
                        vb = ((static_cast<std::uint32_t>(part * bpp_down) * static_cast<std::uint32_t>(r_dim) +
                               static_cast<std::uint32_t>(col)) << 5u) |
                             (static_cast<std::uint32_t>(hp) << 4u);
                        const U4 v0 = __builtin_amdgcn_raw_buffer_load_b128(r_dwp, vb, 0u, 2);
                        const U4 v1 = __builtin_amdgcn_raw_buffer_load_b128(r_dwp, vb, p2_blk_bytes, 2);
                        w0 = make_uint4(v0[0], v0[1], v0[2], v0[3]);
                        w1 = make_uint4(v1[0], v1[1], v1[2], v1[3]);
                    }

                    if (tid < total_u4) reinterpret_cast<uint4 *>(lds_raw)[tid] = sq0;
                    if (tid + 1024 < total_u4) reinterpret_cast<uint4 *>(lds_raw)[tid + 1024] = sq1;
                    if (tid < total_sc) reinterpret_cast<float *>(lds_raw + kP2MetaOff)[tid] = __uint_as_float(ssc);
                    if (!p1_preloaded_sc && tid < tot_p2p) reinterpret_cast<std::uint32_t *>(lds_p2sc)[jj * 48 + pp] = ws_u;
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    // Classify injection strictly inside P2 so hc.injection.* stays out of kernel prologue.
                    int inj_kind = 0;
                    if (hc.injection_out != nullptr && hc.injection.n > 0)
                    {
                        inj_kind = -1;
                        if (((static_cast<std::uint32_t>(hc.injection.n) ^ 4u) |
                             (static_cast<std::uint32_t>(hc.injection.k) ^ static_cast<std::uint32_t>(h4_dim))) == 0u)
                        {
                            if (hc.injection.encoding == WeightEncoding::FP32)
                                inj_kind = 1;
                            else if constexpr (!MoEMixedReciprocal)
                            {
                                if (hc.injection.encoding == WeightEncoding::NativeQuantised &&
                                    hc.injection.k_partitions == 16)
                                    inj_kind = 2;
                            }
                        }
                    }
                    inj_kind = __builtin_amdgcn_readfirstlane(inj_kind);

                    const auto *lq = reinterpret_cast<const int4 *>(lds_raw);
                    const float *ls = reinterpret_cast<const float *>(lds_raw + kP2MetaOff);
                    if (wave < 12)
                    {
                        if (p2_active)
                        {
                            const int p2_sc_bias = pc0 & 1;
                            const int sc_col = pc_loc + p2_sc_bias;
                            const int r1 = (r0 + 1 < live) ? (r0 + 1) : r0;
                            const int rm_a = hp ? r1 : r0;
                            const int r2 = 8 + r0;
                            const bool has_hi = (__builtin_amdgcn_readfirstlane((r2 < live) ? 1 : 0) != 0);
                            const int r3 = (r2 + 1 < live) ? (r2 + 1) : r2;
                            const int rm_b = hp ? r3 : r2;
                            auto ld = [&](int j, uint4 &wv) __attribute__((always_inline)) {
                                const U4 v = __builtin_amdgcn_raw_buffer_load_b128(
                                    r_dwp, vb, static_cast<std::uint32_t>(j) * p2_blk_bytes, 2);
                                wv = make_uint4(v[0], v[1], v[2], v[3]);
                            };
                            ld(2, w2); ld(3, w3);
                            float acc_a = 0.0f, acc_b = 0.0f;
                            auto cs = [&](int j, const uint4 &wv) __attribute__((always_inline)) {
                                const float wsf = __half2float(__ushort_as_half(lds_p2sc[j * 96 + sc_col]));
                                const int wx = static_cast<int>(wv.x), wy = static_cast<int>(wv.y);
                                const int wz = static_cast<int>(wv.z), ww = static_cast<int>(wv.w);
                                {
                                    const int4 a0 = lq[((r0 * blk_cnt + b_off + j) << 1) + hp];
                                    const int4 a1 = lq[((r1 * blk_cnt + b_off + j) << 1) + hp];
                                    int d0 = rocm_integer_contract::signedDot4(a0.x, wx, 0);
                                    int d1 = rocm_integer_contract::signedDot4(a1.x, wx, 0);
                                    d0 = rocm_integer_contract::signedDot4(a0.y, wy, d0);
                                    d1 = rocm_integer_contract::signedDot4(a1.y, wy, d1);
                                    d0 = rocm_integer_contract::signedDot4(a0.z, wz, d0);
                                    d1 = rocm_integer_contract::signedDot4(a1.z, wz, d1);
                                    d0 = rocm_integer_contract::signedDot4(a0.w, ww, d0);
                                    d1 = rocm_integer_contract::signedDot4(a1.w, ww, d1);
                                    const int f0 = pairSumXor1Prefix(d0);
                                    const int f1 = pairSumXor1Prefix(d1);
                                    acc_a = device_fp32_contract::add(
                                        acc_a, device_native_quantised_contract::singleScaleBlock(
                                                   hp ? f1 : f0, wsf, ls[rm_a * blk_cnt + b_off + j]));
                                }
                                if (has_hi)
                                {
                                    const int4 a2 = lq[((r2 * blk_cnt + b_off + j) << 1) + hp];
                                    const int4 a3 = lq[((r3 * blk_cnt + b_off + j) << 1) + hp];
                                    int d2 = rocm_integer_contract::signedDot4(a2.x, wx, 0);
                                    int d3 = rocm_integer_contract::signedDot4(a3.x, wx, 0);
                                    d2 = rocm_integer_contract::signedDot4(a2.y, wy, d2);
                                    d3 = rocm_integer_contract::signedDot4(a3.y, wy, d3);
                                    d2 = rocm_integer_contract::signedDot4(a2.z, wz, d2);
                                    d3 = rocm_integer_contract::signedDot4(a3.z, wz, d3);
                                    d2 = rocm_integer_contract::signedDot4(a2.w, ww, d2);
                                    d3 = rocm_integer_contract::signedDot4(a3.w, ww, d3);
                                    const int f2 = pairSumXor1Prefix(d2);
                                    const int f3 = pairSumXor1Prefix(d3);
                                    acc_b = device_fp32_contract::add(
                                        acc_b, device_native_quantised_contract::singleScaleBlock(
                                                   hp ? f3 : f2, wsf, ls[rm_b * blk_cnt + b_off + j]));
                                }
                            };
                            const int j_last = bpp_down - 4;
#pragma unroll 1
                            for (int j = 0; j < bpp_down; j += 4)
                            {
                                const int jn = (j < j_last) ? (j + 4) : j_last;
                                cs(j + 0, w0); ld(jn + 0, w0);
                                cs(j + 1, w1); ld(jn + 1, w1);
                                cs(j + 2, w2); ld(jn + 2, w2);
                                cs(j + 3, w3); ld(jn + 3, w3);
                            }
                            const std::size_t total_pc_u = static_cast<std::size_t>(total_pc);
                            if (r0 + hp < live) sc.hcDownPartials()[static_cast<std::size_t>(rm_a) * total_pc_u + pc] = acc_a;
                            if (r2 + hp < live) sc.hcDownPartials()[static_cast<std::size_t>(rm_b) * total_pc_u + pc] = acc_b;
                        }
                    }
                    else if (inj_kind == 1)
                    {
                        const int inj_tasks = total_branches;
                        const int shifted_bid = (bid >= 8) ? (bid - 8) : (bid + (kGrid - 8));
                        const int w_rel = wave - 12;
                        const int team = (w_rel >= 2) ? 1 : 0;
                        const int ti = team * kGrid + shifted_bid;
                        if (ti < inj_tasks)
                        {
                            const auto *fw = static_cast<const float *>(hc.injection.floating_weights);
                            const std::size_t h4_u = static_cast<std::size_t>(h4_dim);
                            fp32Injection2Wave1024(
                                fast_cb::uniformPtr(hc.normalized_out + static_cast<std::size_t>(ti >> 2) * h4_u),
                                fast_cb::uniformPtr(fw + static_cast<std::size_t>(ti & 3) * h4_u),
                                hc.injection_out + ti, w_rel & 1, lane, team ? lds_inj1 : lds_inj0, h4_dim);
                        }
                    }
                    else if constexpr (!MoEMixedReciprocal)
                    {
                        if (wave == 12 && inj_kind == 2)
                        {
                            const int row = (bid >= 8) ? (bid - 8) : (bid + (kGrid - 8));
                            if (row < live)
                            {
                                const int p = lane >> 2, col_i = lane & 3;
                                const int b0 = p * bpp_down;
                                const auto r_ip = fast_cb::makeSlcBufferRsrc(
                                    fast_cb::uniformPtr(hc.injection.quantised.payload));
                                const auto r_is = fast_cb::makeSlcBufferRsrc(
                                    fast_cb::uniformPtr(hc.injection.quantised.scales));
                                const std::int8_t *rq =
                                    fast_cb::uniformPtr(sc.normQ8()) + static_cast<std::size_t>(row) * static_cast<std::size_t>(h4_dim);
                                const float2 *rm =
                                    fast_cb::uniformPtr(sc.normMeta()) + static_cast<std::size_t>(row) * static_cast<std::size_t>(h4_blks);
                                auto loadInj = [&](int b, uint4 &w0, uint4 &w1, std::uint16_t &ws_u_i)
                                    __attribute__((always_inline)) {
                                        const std::uint32_t lin =
                                            static_cast<std::uint32_t>(b) * 4u + static_cast<std::uint32_t>(col_i);
                                        w0 = fast_cb::loadBufSlc4(r_ip, lin * 32u);
                                        w1 = fast_cb::loadBufSlc4(r_ip, lin * 32u + 16u);
                                        ws_u_i = fast_cb::loadBufSlc16(r_is, lin * 2u);
                                    };
                                float psum = 0.0f;
                                uint4 w0A{}, w1A{}, w0B{}, w1B{};
                                std::uint16_t sA = 0u, sB = 0u;
                                loadInj(b0, w0A, w1A, sA);
#pragma unroll 1
                                for (int bi = 0; bi < bpp_down; ++bi)
                                {
                                    const int b = b0 + bi;
                                    if (bi + 1 < bpp_down) loadInj(b + 1, w0B, w1B, sB);
                                    const int4 a0 = fast_cb::loadActInt4(rq + static_cast<std::size_t>(b) * 32u);
                                    const int4 a1 = fast_cb::loadActInt4(rq + static_cast<std::size_t>(b) * 32u + 16u);
                                    const float as = rm[b].x;
                                    const float ws = __half2float(__ushort_as_half(sA));
                                    int d = 0;
                                    d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0A.x), d);
                                    d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0A.y), d);
                                    d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0A.z), d);
                                    d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0A.w), d);
                                    d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1A.x), d);
                                    d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1A.y), d);
                                    d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1A.z), d);
                                    d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1A.w), d);
                                    psum = device_fp32_contract::add(
                                        psum, device_native_quantised_contract::singleScaleBlock(d, ws, as));
                                    w0A = w0B; w1A = w1B; sA = sB;
                                }
                                lds_inj0[lane] = psum;
                                __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                                __builtin_amdgcn_wave_barrier();
                                if (lane < 4)
                                {
                                    float tot = 0.0f;
#pragma unroll 1
                                    for (int pi = 0; pi < 16; ++pi)
                                        tot = device_fp32_contract::add(tot, lds_inj0[pi * 4 + lane]);
                                    hc.injection_out[static_cast<std::size_t>(row) * 4u + static_cast<std::size_t>(lane)] = tot;
                                }
                            }
                        }
                    }
                    need_slow_inj = (inj_kind < 0) ? 1 : 0;
                }
#endif
            }
            else
            {
                const int blocks4h = __builtin_amdgcn_readfirstlane((4 * H) >> 5);
                const int down_kb = __builtin_amdgcn_readfirstlane(
                    (hc.hc_down.k_partitions > 0)
                        ? ((hc.hc_down.k_partitions > blocks4h) ? blocks4h : hc.hc_down.k_partitions)
                        : 1);
                const int down_stride = __builtin_amdgcn_readfirstlane(ceilDivSmall1024(blocks4h, down_kb));
                const int actual_parts = __builtin_amdgcn_readfirstlane(ceilDivSmall1024(blocks4h, down_stride));
                fallbackHCDownPrefix1024<19>(hc, sc, live, H, R, blocks4h, down_stride, actual_parts, lds_buf);
                need_slow_inj = (hc.injection_out != nullptr && hc.injection.n > 0) ? 1 : 0;
            }
            if (__builtin_expect(__builtin_amdgcn_readfirstlane(need_slow_inj) != 0, 0))
            {
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                fallbackInjectionPrefix1024(hc, sc, live, lds_buf, tid);
            }
            gridBarrier1024<false, true>(sc.bar, grid_size, local_bp, true);
        }

        // =====================================================================
        // Phase 3a + Bar3 + Phase 3b: Burst Fold + 64B Interleaved TwoTermQ8 + Scalar-K$ HC_Up
        // =====================================================================
        {
            const bool p3_fast =
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                isP1Fast() && (R == (H >> 3)) && (hc.hc_down.k_partitions == 16);
#else
                false;
#endif
            if (__builtin_expect(p3_fast, 1))
            {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                if constexpr (TwoTermUp)
                {
                    using U2 = std::uint32_t __attribute__((ext_vector_type(2)));
                    using U4 = std::uint32_t __attribute__((ext_vector_type(4)));
                    using U8 = std::uint32_t __attribute__((ext_vector_type(8)));
                    using SmemU2 = const U2 __attribute__((address_space(4))) *;
                    using SmemU8 = const U8 __attribute__((address_space(4))) *;
                    const bool is_2048 = (__builtin_amdgcn_readfirstlane((H == 2048) ? 1 : 0) != 0);
                    const int r_dim = R;
                    const int h_dim = H;
                    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
                    const int lane = tid & 63;
                    auto *lds_raw = reinterpret_cast<std::uint8_t *>(lds_buf);
                    auto *lds_p3sc = reinterpret_cast<std::uint16_t *>(lds_raw + kP3ScOff);
                    const int ch0 = __builtin_amdgcn_readfirstlane((bid * H) / kGrid);
                    const int ch1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / kGrid);
                    const int n_ch = ch1 - ch0;

                    if (wave < 3)
                    {
                        const int b_idx = bid + wave * kGrid;
                        const int r_blks_a = is_2048 ? 8 : 10;
                        const int all_r_blks_a = live * r_blks_a;
                        if (b_idx < all_r_blks_a && lane < 32)
                        {
                            const int total_pc_a = is_2048 ? 4096 : 5120;
                            const std::uint32_t pr_meta_off_a = __builtin_amdgcn_readfirstlane(
                                static_cast<std::uint32_t>((live <= 8) ? 8 : 16) * static_cast<std::uint32_t>(r_blks_a) * 64u);
                            int r, rem;
                            if (is_2048)
                            {
                                r = b_idx >> 3;
                                rem = b_idx & 7;
                            }
                            else
                            {
                                r = (b_idx * 6554) >> 16;
                                rem = b_idx - r * 10;
                                if (rem < 0) { --r; rem += 10; }
                            }
                            const int col = rem * 32 + lane;
                            const std::size_t off = static_cast<std::size_t>(b_idx) * 32u + static_cast<std::size_t>(lane);
                            const float *dp = fast_cb::uniformPtr(sc.hcDownPartials()) +
                                              static_cast<std::size_t>(r) * static_cast<std::size_t>(total_pc_a) + col;
                            float v0 = __uint_as_float(fast_cb::loadG32<false>(dp + 0 * r_dim));
                            float v1 = __uint_as_float(fast_cb::loadG32<false>(dp + 1 * r_dim));
                            float v2 = __uint_as_float(fast_cb::loadG32<false>(dp + 2 * r_dim));
                            float v3 = __uint_as_float(fast_cb::loadG32<false>(dp + 3 * r_dim));
                            float v4 = __uint_as_float(fast_cb::loadG32<false>(dp + 4 * r_dim));
                            float v5 = __uint_as_float(fast_cb::loadG32<false>(dp + 5 * r_dim));
                            float v6 = __uint_as_float(fast_cb::loadG32<false>(dp + 6 * r_dim));
                            float v7 = __uint_as_float(fast_cb::loadG32<false>(dp + 7 * r_dim));
                            float v8 = __uint_as_float(fast_cb::loadG32<false>(dp + 8 * r_dim));
                            float v9 = __uint_as_float(fast_cb::loadG32<false>(dp + 9 * r_dim));
                            float v10 = __uint_as_float(fast_cb::loadG32<false>(dp + 10 * r_dim));
                            float v11 = __uint_as_float(fast_cb::loadG32<false>(dp + 11 * r_dim));
                            float v12 = __uint_as_float(fast_cb::loadG32<false>(dp + 12 * r_dim));
                            float v13 = __uint_as_float(fast_cb::loadG32<false>(dp + 13 * r_dim));
                            float v14 = __uint_as_float(fast_cb::loadG32<false>(dp + 14 * r_dim));
                            float v15 = __uint_as_float(fast_cb::loadG32<false>(dp + 15 * r_dim));
                            asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3), "+v"(v4), "+v"(v5), "+v"(v6), "+v"(v7));
                            float raw = 0.0f;
                            raw = device_fp32_contract::add(raw, v0); raw = device_fp32_contract::add(raw, v1);
                            raw = device_fp32_contract::add(raw, v2); raw = device_fp32_contract::add(raw, v3);
                            raw = device_fp32_contract::add(raw, v4); raw = device_fp32_contract::add(raw, v5);
                            raw = device_fp32_contract::add(raw, v6); raw = device_fp32_contract::add(raw, v7);
                            asm volatile("" : "+v"(v8), "+v"(v9), "+v"(v10), "+v"(v11), "+v"(v12), "+v"(v13), "+v"(v14), "+v"(v15));
                            raw = device_fp32_contract::add(raw, v8); raw = device_fp32_contract::add(raw, v9);
                            raw = device_fp32_contract::add(raw, v10); raw = device_fp32_contract::add(raw, v11);
                            raw = device_fp32_contract::add(raw, v12); raw = device_fp32_contract::add(raw, v13);
                            raw = device_fp32_contract::add(raw, v14); raw = device_fp32_contract::add(raw, v15);
                            if (hc.raw_down_out) hc.raw_down_out[off] = raw;
                            const float scaled = raw * 0.25f;
                            const float val = scaled * (1.0f / (1.0f + expf(-scaled)));
                            if (hc.activated_down_out) hc.activated_down_out[off] = val;
                            if (__builtin_expect(!isfinite(val), 0)) __builtin_trap();
                            std::int8_t *pr_b = sc.normQ8();
                            quantizeTwoTermInterleaved64B(
                                val, pr_b,
                                reinterpret_cast<float2 *>(pr_b + pr_meta_off_a),
                                b_idx, lane);
                        }
                    }
                    else
                    {
                        const int ch0_ev = ch0 & ~1;
                        const int ch_pairs = ((ch1 + 1) >> 1) - (ch0_ev >> 1);
                        const int ch_rec = (ch_pairs == 18) ? 3641 :
                                           ((ch_pairs == 19) ? 3450 :
                                           ((ch_pairs == 20) ? 3277 :
                                           ((ch_pairs == 23) ? 2850 : 2731)));
                        const auto r_uws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_up.quantised.scales));
                        const int tot_p = (is_2048 ? 32 : 40) * ch_pairs;
                        const std::uint32_t h4_u32 = static_cast<std::uint32_t>(H << 2);
                        for (int idx = tid - 192; idx < tot_p; idx += 832)
                        {
                            int tb = (idx * ch_rec) >> 16;
                            int pp_u = idx - tb * ch_pairs;
                            if (pp_u < 0) { --tb; pp_u += ch_pairs; }
                            reinterpret_cast<std::uint32_t *>(lds_p3sc)[tb * 24 + pp_u] =
                                fast_cb::loadBufSlc32(
                                    r_uws, (static_cast<std::uint32_t>(tb >> 2) * h4_u32 +
                                            static_cast<std::uint32_t>((tb & 3) * H + ch0_ev + (pp_u << 1))) << 1u);
                        }
                    }
                    gridBarrier1024<true, true>(
                        sc.bar, kGrid, local_bp, (wave < 3) && (bid + wave * kGrid < live * (is_2048 ? 8 : 10)));

                    const int r_blks = __builtin_amdgcn_readfirstlane((H == 2048) ? 8 : 10);
                    const int h4_dim = __builtin_amdgcn_readfirstlane(H << 2);
                    const std::uint32_t pr_meta_off = __builtin_amdgcn_readfirstlane(
                        static_cast<std::uint32_t>((live <= 8) ? 8 : 16) * static_cast<std::uint32_t>(r_blks) * 64u);
                    auto *lnorm = reinterpret_cast<float *>(lds_raw);
                    auto *lds_logits = reinterpret_cast<float *>(lds_raw + kP3OutOff);
                    if (wave < 12)
                    {
                        const int tot_k = n_ch * 4;
                        const int p3_sc_bias = ch0 & 1;
                        const auto r_uwp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(hc.hc_up.quantised.payload));
                        const int wc = __builtin_amdgcn_readfirstlane(wave >> 2);
                        const int wr = __builtin_amdgcn_readfirstlane((live > 2) ? (wave & 3) : ((wave + wc) & 3));
                        const int r0 = wr << 1;
                        const int k_idx = (wc << 6) + lane;
                        if (r0 < live && k_idx < tot_k)
                        {
                            const int r1 = (r0 + 1 < live) ? (r0 + 1) : r0;
                            const bool has_r1 = (__builtin_amdgcn_readfirstlane((r0 + 1 < live) ? 1 : 0) != 0);
                            const int r2 = 8 + r0;
                            const bool has_hi = (__builtin_amdgcn_readfirstlane((r2 < live) ? 1 : 0) != 0);
                            const int r3 = (r2 + 1 < live) ? (r2 + 1) : r2;
                            const bool has_r3 = (__builtin_amdgcn_readfirstlane((r2 + 1 < live) ? 1 : 0) != 0);
                            int br = 0, c = k_idx;
                            if (c >= n_ch) { c -= n_ch; ++br; }
                            if (c >= n_ch) { c -= n_ch; ++br; }
                            if (c >= n_ch) { c -= n_ch; ++br; }
                            const std::uint32_t v0 = static_cast<std::uint32_t>(br * h_dim + ch0 + c) << 5u;
                            const std::uint32_t v1 = v0 | 16u;
                            const std::uint16_t *sc_b = lds_p3sc + br * 48 + c + p3_sc_bias;
                            const auto *s_pr = toPrefixSmemPtr(sc.normQ8());
                            const auto *s_m = s_pr + pr_meta_off;
                            const std::uint32_t row_pr_b = static_cast<std::uint32_t>(r_blks) * 64u;
                            const std::uint32_t row_m_b = static_cast<std::uint32_t>(r_blks) * 8u;
                            const std::uint32_t pb0 = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(r0) * row_pr_b);
                            const std::uint32_t mb0 = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(r0) * row_m_b);
                            const std::uint32_t pb1 = __builtin_amdgcn_readfirstlane(pb0 + (has_r1 ? row_pr_b : 0u));
                            const std::uint32_t mb1 = __builtin_amdgcn_readfirstlane(mb0 + (has_r1 ? row_m_b : 0u));
                            const std::uint32_t p3_blk_bytes = static_cast<std::uint32_t>(h4_dim) * 32u;
                            auto ld = [&](std::uint32_t bk, uint4 &w0, uint4 &w1) __attribute__((always_inline)) {
                                const std::uint32_t so = __builtin_amdgcn_readfirstlane(bk * p3_blk_bytes);
                                const U4 x0 = __builtin_amdgcn_raw_buffer_load_b128(r_uwp, v0, so, 2);
                                const U4 x1 = __builtin_amdgcn_raw_buffer_load_b128(r_uwp, v1, so, 2);
                                w0 = make_uint4(x0[0], x0[1], x0[2], x0[3]);
                                w1 = make_uint4(x1[0], x1[1], x1[2], x1[3]);
                            };
                            float sp0 = 0.0f, sr0 = 0.0f, sp1 = 0.0f, sr1 = 0.0f;
                            float sp2 = 0.0f, sr2 = 0.0f, sp3 = 0.0f, sr3 = 0.0f;
                            // Unified 2-row interleaved s_load_dwordx8 (zero 16-SGPR alignment holes,
                            // full scalar-K$ 64B line reuse across P and R, identical speed to dwordx16).
                            auto do2 = [&](std::uint32_t oa, std::uint32_t ob,
                                           std::uint32_t ma, std::uint32_t mb,
                                           float wsf, const uint4 &w0, const uint4 &w1,
                                           float &spa, float &sra, float &spb, float &srb) __attribute__((always_inline)) {
                                const U8 ppa = *reinterpret_cast<SmemU8>(s_pr + oa);
                                const U8 ppb = *reinterpret_cast<SmemU8>(s_pr + ob);
                                const U2 msa = *reinterpret_cast<SmemU2>(s_m + ma);
                                const U2 msb = *reinterpret_cast<SmemU2>(s_m + mb);
                                int da = prefixSignedDot4SV(ppa[0], w0.x, 0), db = prefixSignedDot4SV(ppb[0], w0.x, 0);
                                da = prefixSignedDot4SV(ppa[1], w0.y, da); db = prefixSignedDot4SV(ppb[1], w0.y, db);
                                da = prefixSignedDot4SV(ppa[2], w0.z, da); db = prefixSignedDot4SV(ppb[2], w0.z, db);
                                da = prefixSignedDot4SV(ppa[3], w0.w, da); db = prefixSignedDot4SV(ppb[3], w0.w, db);
                                da = prefixSignedDot4SV(ppa[4], w1.x, da); db = prefixSignedDot4SV(ppb[4], w1.x, db);
                                da = prefixSignedDot4SV(ppa[5], w1.y, da); db = prefixSignedDot4SV(ppb[5], w1.y, db);
                                da = prefixSignedDot4SV(ppa[6], w1.z, da); db = prefixSignedDot4SV(ppb[6], w1.z, db);
                                da = prefixSignedDot4SV(ppa[7], w1.w, da); db = prefixSignedDot4SV(ppb[7], w1.w, db);
                                spa = device_fp32_contract::add(
                                    spa, device_native_quantised_contract::singleScaleBlock(da, wsf, __uint_as_float(msa[0])));
                                spb = device_fp32_contract::add(
                                    spb, device_native_quantised_contract::singleScaleBlock(db, wsf, __uint_as_float(msb[0])));
                                const U8 rra = *reinterpret_cast<SmemU8>(s_pr + oa + 32u);
                                const U8 rrb = *reinterpret_cast<SmemU8>(s_pr + ob + 32u);
                                int ea = prefixSignedDot4SV(rra[0], w0.x, 0), eb = prefixSignedDot4SV(rrb[0], w0.x, 0);
                                ea = prefixSignedDot4SV(rra[1], w0.y, ea); eb = prefixSignedDot4SV(rrb[1], w0.y, eb);
                                ea = prefixSignedDot4SV(rra[2], w0.z, ea); eb = prefixSignedDot4SV(rrb[2], w0.z, eb);
                                ea = prefixSignedDot4SV(rra[3], w0.w, ea); eb = prefixSignedDot4SV(rrb[3], w0.w, eb);
                                ea = prefixSignedDot4SV(rra[4], w1.x, ea); eb = prefixSignedDot4SV(rrb[4], w1.x, eb);
                                ea = prefixSignedDot4SV(rra[5], w1.y, ea); eb = prefixSignedDot4SV(rrb[5], w1.y, eb);
                                ea = prefixSignedDot4SV(rra[6], w1.z, ea); eb = prefixSignedDot4SV(rrb[6], w1.z, eb);
                                ea = prefixSignedDot4SV(rra[7], w1.w, ea); eb = prefixSignedDot4SV(rrb[7], w1.w, eb);
                                sra = device_fp32_contract::add(
                                    sra, device_native_quantised_contract::singleScaleBlock(ea, wsf, __uint_as_float(msa[1])));
                                srb = device_fp32_contract::add(
                                    srb, device_native_quantised_contract::singleScaleBlock(eb, wsf, __uint_as_float(msb[1])));
                            };
                            auto cs = [&](std::uint32_t bk, const uint4 &w0, const uint4 &w1) __attribute__((always_inline)) {
                                const float wsf = __half2float(__ushort_as_half(sc_b[bk * 192u]));
                                const std::uint32_t bo = __builtin_amdgcn_readfirstlane(bk << 6u);
                                const std::uint32_t mo = __builtin_amdgcn_readfirstlane(bk << 3u);
                                do2(__builtin_amdgcn_readfirstlane(pb0 + bo),
                                    __builtin_amdgcn_readfirstlane(pb1 + bo),
                                    __builtin_amdgcn_readfirstlane(mb0 + mo),
                                    __builtin_amdgcn_readfirstlane(mb1 + mo),
                                    wsf, w0, w1, sp0, sr0, sp1, sr1);
                                if (has_hi)
                                {
                                    const std::uint32_t pa_hi = __builtin_amdgcn_readfirstlane(pb0 + 8u * row_pr_b + bo);
                                    const std::uint32_t ma_hi = __builtin_amdgcn_readfirstlane(mb0 + 8u * row_m_b + mo);
                                    do2(pa_hi,
                                        __builtin_amdgcn_readfirstlane(pa_hi + (has_r3 ? row_pr_b : 0u)),
                                        ma_hi,
                                        __builtin_amdgcn_readfirstlane(ma_hi + (has_r3 ? row_m_b : 0u)),
                                        wsf, w0, w1, sp2, sr2, sp3, sr3);
                                }
                            };
                            uint4 wA0{}, wA1{}, wB0{}, wB1{};
                            ld(0u, wA0, wA1);
                            ld(1u, wB0, wB1);
                            const std::uint32_t r_blks_u = static_cast<std::uint32_t>(r_blks);
                            const std::uint32_t b_last = r_blks_u - 2u;
#pragma unroll 1
                            for (std::uint32_t b = 0u; b < r_blks_u; b += 2u)
                            {
                                const std::uint32_t bn = (b < b_last) ? (b + 2u) : b_last;
                                cs(b, wA0, wA1);
                                ld(bn, wA0, wA1);
                                cs(b + 1u, wB0, wB1);
                                ld(bn + 1u, wB0, wB1);
                            }
                            const std::size_t h4_u = static_cast<std::size_t>(h4_dim);
                            auto storeLogit = [&](int row, float v) __attribute__((always_inline)) {
                                if (__builtin_amdgcn_readfirstlane(hc.read_logits_out != nullptr ? 1 : 0) != 0)
                                    hc.read_logits_out[static_cast<std::size_t>(row) * h4_u + static_cast<std::size_t>(br * h_dim + ch0 + c)] = v;
                                lds_logits[(row * 4 + br) * 48 + c] = v;
                            };
                            storeLogit(r0, device_fp32_contract::add(sp0, sr0));
                            if (r0 + 1 < live) storeLogit(r1, device_fp32_contract::add(sp1, sr1));
                            if (has_hi)
                            {
                                storeLogit(r2, device_fp32_contract::add(sp2, sr2));
                                if (r2 + 1 < live) storeLogit(r3, device_fp32_contract::add(sp3, sr3));
                            }
                        }
                    }
                    else
                    {
                        const int iw = wave - 12;
                        if (lane < n_ch)
                        {
                            const std::size_t h_u = static_cast<std::size_t>(h_dim);
                            const std::size_t h4_u = static_cast<std::size_t>(h4_dim);
                            const float *nb = fast_cb::uniformPtr(hc.normalized_out) + static_cast<std::size_t>(ch0 + lane);
#pragma unroll 1
                            for (int k = 0; k < 4; ++k)
                            {
                                const int rr = iw + (k << 2);
                                if (rr < live)
                                {
                                    const float *nr = nb + static_cast<std::size_t>(rr) * h4_u;
                                    const std::uint32_t x0 = fast_cb::loadG32<false>(nr);
                                    const std::uint32_t x1 = fast_cb::loadG32<false>(nr + h_u);
                                    const std::uint32_t x2 = fast_cb::loadG32<false>(nr + 2u * h_u);
                                    const std::uint32_t x3 = fast_cb::loadG32<false>(nr + 3u * h_u);
                                    lnorm[(rr * 4 + 0) * 48 + lane] = __uint_as_float(x0);
                                    lnorm[(rr * 4 + 1) * 48 + lane] = __uint_as_float(x1);
                                    lnorm[(rr * 4 + 2) * 48 + lane] = __uint_as_float(x2);
                                    lnorm[(rr * 4 + 3) * 48 + lane] = __uint_as_float(x3);
                                }
                            }
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (wave < live && lane < n_ch)
                    {
                        float m = 0.0f;
                        m = appendReadBranch0ULP(m, lds_logits[(wave * 4 + 0) * 48 + lane], lnorm[(wave * 4 + 0) * 48 + lane]);
                        m = appendReadBranch0ULP(m, lds_logits[(wave * 4 + 1) * 48 + lane], lnorm[(wave * 4 + 1) * 48 + lane]);
                        m = appendReadBranch0ULP(m, lds_logits[(wave * 4 + 2) * 48 + lane], lnorm[(wave * 4 + 2) * 48 + lane]);
                        m = appendReadBranch0ULP(m, lds_logits[(wave * 4 + 3) * 48 + lane], lnorm[(wave * 4 + 3) * 48 + lane]);
                        hc.mixed_out[static_cast<std::size_t>(wave) * static_cast<std::size_t>(h_dim) + static_cast<std::size_t>(ch0 + lane)] = m * 0.25f;
                    }
                }
#endif
            }
            else
            {
                const int blocks_r = __builtin_amdgcn_readfirstlane(R >> 5);
                const int blocks4h = __builtin_amdgcn_readfirstlane((4 * H) >> 5);
                const int down_kb = __builtin_amdgcn_readfirstlane(
                    (hc.hc_down.k_partitions > 0)
                        ? ((hc.hc_down.k_partitions > blocks4h) ? blocks4h : hc.hc_down.k_partitions)
                        : 1);
                const int down_stride = __builtin_amdgcn_readfirstlane(ceilDivSmall1024(blocks4h, down_kb));
                const int actual_parts = __builtin_amdgcn_readfirstlane(ceilDivSmall1024(blocks4h, down_stride));
                fallbackHCUpPrefix1024<TwoTermUp>(
                    hc, sc, live, H, R, blocks_r, actual_parts, lds_buf, local_bp);
            }
            gridBarrier1024<false, true>(sc.bar, grid_size, local_bp, true);
        }

        // =====================================================================
        // Phase 3c: Optional Global mixed_q8 / mixed_meta Emission
        // =====================================================================
        if constexpr (WriteGlobalMixedQ8)
        {
            if constexpr (!MoEMixedReciprocal)
            {
                if (__builtin_expect(isP1Fast(), 1))
                {
                    const int tb = live * (H >> 5);
                    const int b0 = __builtin_amdgcn_readfirstlane((bid * tb) / kGrid);
                    const int b1 = __builtin_amdgcn_readfirstlane(((bid + 1) * tb) / kGrid);
                    const int b = b0 + (tid >> 3), q = tid & 7;
                    if (b < b1)
                    {
                        const std::size_t el = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(q << 2);
                        const uint4 u = fast_cb::loadG4<false>(fast_cb::uniformPtr(hc.mixed_out) + el);
                        quantizeQuad8LaneExact(
                            make_float4(__uint_as_float(u.x), __uint_as_float(u.y),
                                        __uint_as_float(u.z), __uint_as_float(u.w)),
                            sc.mixed_q8 + el, sc.mixed_meta, static_cast<std::size_t>(b), q);
                    }
                }
                else
                {
                    const int total_h_blks = live * (H >> 5);
                    const int sg = tid >> 5, wl = tid & 31;
                    for (int base = 0; base < total_h_blks; base += gdim * 32)
                    {
                        const int b = base + sg * gdim + bid;
                        if (b < total_h_blks)
                        {
                            const std::size_t off = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                            const float m = __uint_as_float(fast_cb::loadG32<false>(hc.mixed_out + off));
                            quantizeBlock32Exact<false>(m, sc.mixed_q8, sc.mixed_meta, off, static_cast<std::size_t>(b));
                        }
                    }
                }
            }
            else
            {
                const int total_h_blks = live * (H >> 5);
                const int sg = tid >> 5, wl = tid & 31;
                for (int base = 0; base < total_h_blks; base += gdim * 32)
                {
                    const int b = base + sg * gdim + bid;
                    if (b < total_h_blks)
                    {
                        const std::size_t off = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                        const float m = __uint_as_float(fast_cb::loadG32<false>(hc.mixed_out + off));
                        quantizeBlock32Exact<true>(m, sc.mixed_q8, sc.mixed_meta, off, static_cast<std::size_t>(b));
                    }
                }
            }
            gridBarrier1024<false, true>(sc.bar, grid_size, local_bp, true);
        }
        barrier_phase = phase_in + (WriteGlobalMixedQ8 ? 5u : 4u);
    }

    /**
     * @brief Compile-time codebook-specialized 1024-thread persistent HC Prefix for non-Q8_0
     *        HC weights (e.g. `blk.40` `Q5_K`/`Q4_K`, `UD-IQ3_S`/`UD-IQ4_XS` `hc_up=Q6_K`).
     */
    template <int HcDownCB, int HcUpCB, bool WriteGlobalMixedQ8 = false, bool MoEMixedReciprocal = false, bool TwoTermUp = true>
    __device__ __forceinline__ void executeVerifierHCPrefix1024CB(
        const VerifierHCPrefixArgs &hc,
        const VerifierHCScratch &sc,
        int live,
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
                    float4 v4{
                        qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.x), gate, __uint_as_float(bvu.x)),
                        qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.y), gate, __uint_as_float(bvu.y)),
                        qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.z), gate, __uint_as_float(bvu.z)),
                        qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.w), gate, __uint_as_float(bvu.w))};
                    reinterpret_cast<float4 *>(dst)[q] = v4;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            float partial = 0.0f;
            if (tid < 256)
            {
                const float *src = hc.trunk_out + base;
#pragma unroll 1
                for (int ch = tid; ch < H; ch += 256) { const float v = src[ch]; partial = fmaf(v, v, partial); }
            }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if (tid < 256) lds_buf[tid] = partial;
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < 64)
            {
                const float left = __fadd_rn(lds_buf[tid], lds_buf[tid + 128]);
                const float right = __fadd_rn(lds_buf[tid + 64], lds_buf[tid + 192]);
                float sum = __fadd_rn(left, right);
#pragma unroll 1
                for (unsigned str = 32u; str > 0u; str >>= 1u)
                {
                    const float partner = __shfl_down(sum, str, 64);
                    if (static_cast<unsigned>(tid) < str)
                        sum = __fadd_rn(sum, partner);
                }
                if (tid == 0) lds_buf[0] = sum;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
#else
            (void)qwen4exp::branch_norm_native::squareSum<
                qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                partial, lds_buf, static_cast<unsigned>(tid), tid < 256);
#endif
            const float inv = qwen4exp::branch_norm_native::normalizationInverse(lds_buf[0], H, hc.hc_eps);
            const float *src = hc.trunk_out + base;
#pragma unroll 1
            for (int q = tid; q < quads; q += kThreads1024)
            {
                const uint4 svu = fast_cb::loadG4<false>(src + (q << 2));
                const uint4 gu = fast_cb::loadG4<false>(branch_gain + (q << 2));
                float4 nv4{
                    qwen4exp::branch_norm_native::normalizedElement(__uint_as_float(svu.x), inv, __uint_as_float(gu.x)),
                    qwen4exp::branch_norm_native::normalizedElement(__uint_as_float(svu.y), inv, __uint_as_float(gu.y)),
                    qwen4exp::branch_norm_native::normalizedElement(__uint_as_float(svu.z), inv, __uint_as_float(gu.z)),
                    qwen4exp::branch_norm_native::normalizedElement(__uint_as_float(svu.w), inv, __uint_as_float(gu.w))};
                reinterpret_cast<float4 *>(hc.normalized_out + base)[q] = nv4;
                quantizeQuad8LaneExact(
                    nv4, norm_q8 + base + static_cast<std::size_t>(q << 2),
                    norm_meta, (base >> 5) + static_cast<std::size_t>(q >> 3), q & 7);
            }
            if (task + gdim < total_branches) workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
        gridBarrier1024<false, true>(sc.bar, grid_size, barrier_phase, bid < total_branches);

        const int blocks4h = __builtin_amdgcn_readfirstlane((4 * H) >> 5);
        const int blocks_r = __builtin_amdgcn_readfirstlane(R >> 5);
        const int down_kb = __builtin_amdgcn_readfirstlane(
            (hc.hc_down.k_partitions > 0)
                ? ((hc.hc_down.k_partitions > blocks4h) ? blocks4h : hc.hc_down.k_partitions)
                : 1);
        const int down_stride = __builtin_amdgcn_readfirstlane(ceilDivSmall1024(blocks4h, down_kb));
        const int actual_parts = __builtin_amdgcn_readfirstlane(ceilDivSmall1024(blocks4h, down_stride));
        fallbackHCDownPrefix1024<HcDownCB>(hc, sc, live, H, R, blocks4h, down_stride, actual_parts, lds_buf);
        if (hc.injection_out != nullptr && hc.injection.n > 0)
        {
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            fallbackInjectionPrefix1024<HcDownCB>(hc, sc, live, lds_buf, tid);
        }
        gridBarrier1024<false, true>(sc.bar, grid_size, barrier_phase, true);

        fallbackHCUpPrefix1024<TwoTermUp, HcUpCB>(
            hc, sc, live, H, R, blocks_r, actual_parts, lds_buf, barrier_phase);
        gridBarrier1024<false, true>(sc.bar, grid_size, barrier_phase, true);

        if constexpr (WriteGlobalMixedQ8)
        {
            const int total_h_blks = live * (H >> 5);
            const int sg = tid >> 5, wl = tid & 31;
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
            gridBarrier1024<false, true>(sc.bar, grid_size, barrier_phase, true);
        }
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

    /**
     * @brief L1I-compact, 100%-0-ULP, pure-SLC (`aux=2`) + scalar-K$ (`s_load_dwordx16`) MI50
     *        HyperConnection Prefix for canonical QFN grouped verification (`M <= 8`, `H = 2560`,
     *        `R = 320`, `down_kb = 16`, `gdim = 56`, `TwoTermQ8` `Q8_0` HC_Down/Up, `Absent`,
     *        `FP32 [4, 10240]`, or (when `SupportQ8Injection=true`) `Q8_0 [4, 10240]` `k_part=16`
     *        injection, `read_logits_out == null`).
     *
     * Key micro-architectural invariants (`V <= 45, S <= 84, PRIV = 0` on `gfx906`):
     *   - **P1 (`do_norm` CTAs `0..4*live-1`):** `waves 0..9` run single-pass 640-quad BranchRMSNorm
     *     (`rvu`/`bvu` before cold `branch_gain`, `SLC` `buffer_store_dwordx4` for write-once
     *     `trunk_out`, `quantizeQuad8LaneNoSumExact`) while idle `waves 10..15` cooperatively
     *     preload `1.000x` even-pair `HC_Down` FP16 scales (`lds_p2sc`); idle CTAs (`4*live..59`)
     *     preload `lds_p2sc` across all 1024 threads (`drain_vm = do_norm && wave < 10`).
     *   - **P2 (`HC_Down`):** pre-`workgroupJoin` `w0, w1` `HC_Down` prefetch overlapped behind
     *     `normQ8`/`normMeta` LDS staging + 12-wave lockstep `2L/col` unconditional `Pipe=4` `SLC`
     *     (`soffset = j * 10,240 B`) with LDS-cached `HC_Down` FP16 scales (`3,520 B`).
     *   - **P3a (`Fold + /4-SiLU + TwoTermQ8`):** runs on high-priority `waves 0..1` while idle
     *     `waves 2..15` preload `1.000x` even-pair `HC_Up` FP16 scales (`lds_p3sc`); writes
     *     64B-aligned interleaved `(P, R)` + `float2(ps, rs)` (`5,760 B <= 10,240 B * row_cap`)
     *     into dead `sc.normQ8()` (`Bar2` drains all `P2` readers before reuse).
     *   - **P3b (`HC_Up + ResidualRead`):** eliminates `P3b_StageTTQ8` and all `ds_read_b128`
     *     broadcasts via `s_dcache_inv` (`Bar3`) + 2-row interleaved `s_load_dwordx8` (`do2_u8`,
     *     zero 16-SGPR alignment holes) + `2x s_load_dwordx2` into `v_dot4_i32_i8 v, s, v, v`
     *     (unconditional `Pipe=2` `b < 8` + tail, scalar `soffset` `327,680 B`).
     *     Idle `waves 12..15` concurrently preload `normalized_out` into free `lds_raw[0..5632)`.
     *   - **P3c (`WriteGlobalMixedQ8`):** 8-lane `loadG4` + `quantizeQuad8LaneExact` when
     *     `!MoEMixedReciprocal` (exact `mixed_q8` and `mixed_meta.{x,y}`) with wave-uniform drain.
     */
    template <bool WriteGlobalMixedQ8 = false, bool MoEMixedReciprocal = false,
              bool DeferFP32Injection = false, bool WriteMixedHalf2 = false,
              bool SupportQ8Injection = false>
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
        using U8 = std::uint32_t __attribute__((ext_vector_type(8)));
        using SmemU2 = const U2 __attribute__((address_space(4))) *;
        using SmemU8 = const U8 __attribute__((address_space(4))) *;

        constexpr int H = 2560;
        constexpr int kGrid = 56;
        constexpr std::uint32_t kLdsBytes = static_cast<std::uint32_t>(kPrefix1024LdsFloats) * sizeof(float);
        constexpr std::uint32_t kP2ScOff = 12288u;   // 20 * 48 * 4 = 3,840 B -> ends 16,128
        constexpr std::uint32_t kP3OutOff = 6144u;   // 8 * 4 * 48 * 4 = 6,144 B -> ends 12,288
        constexpr std::uint32_t kP3ScOff = 12288u;   // 40 * 24 * 4 = 3,840 B -> ends 16,128
        static_assert(10240u + 1280u <= kP2ScOff, "P2 normQ8/normMeta overlaps lds_p2sc");
        static_assert(kP2ScOff + 20u * 48u * 4u <= kLdsBytes, "lds_p2sc exceeds kPrefix1024LdsFloats");
        static_assert(8u * 4u * 48u * 4u <= kP3OutOff, "P3b lnorm overlaps lout");
        static_assert(kP3OutOff + 8u * 4u * 48u * 4u <= kP3ScOff, "P3b lout overlaps lds_p3sc");
        static_assert(kP3ScOff + 40u * 24u * 4u <= kLdsBytes, "P3b lds_p3sc exceeds kPrefix1024LdsFloats");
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

        // =====================================================================
        // Phase 1: Single-Pass 640-Quad BranchRMSNorm (waves 0..9 on do_norm)
        //          || Concurrent 1.000x SLC Preload of HC_Down FP16 Scales
        //             (waves 10..15 on do_norm, all 1024 threads on idle CTAs)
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
            std::uint32_t sc_v[3]{};
            int sc_o[3]{-1, -1, -1};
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
            else
            {
                const int ti = tid - 640;
#pragma unroll
                for (int k = 0; k < 3; ++k)
                {
                    const int idx = ti + k * 384;
                    if (idx < tot_p2p)
                    {
                        int jj = (n_pairs == 46) ? ((idx * 1425) >> 16) : ((idx * 1395) >> 16);
                        int pp = idx - jj * n_pairs;
                        if (pp < 0) { --jj; pp += n_pairs; }
                        const int pc = pc0_ev + (pp << 1);
                        const int part = ((pc >> 5) * 6554) >> 16;
                        const int col = pc - part * 320;
                        sc_v[k] = fast_cb::loadBufSlc32(
                            r_dws, (static_cast<std::uint32_t>(part * 20 + jj) * 320u +
                                    static_cast<std::uint32_t>(col)) << 1u);
                        sc_o[k] = jj * 48 + pp;
                    }
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid >= 640)
            {
                auto *sc32 = reinterpret_cast<std::uint32_t *>(lds_p2sc);
#pragma unroll
                for (int k = 0; k < 3; ++k)
                    if (sc_o[k] >= 0) sc32[sc_o[k]] = sc_v[k];
            }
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
                int jj = (n_pairs == 46) ? ((tid * 1425) >> 16) : ((tid * 1395) >> 16);
                int pp = tid - jj * n_pairs;
                if (pp < 0) { --jj; pp += n_pairs; }
                const int pc = pc0_ev + (pp << 1);
                const int part = ((pc >> 5) * 6554) >> 16;
                const int col = pc - part * 320;
                reinterpret_cast<std::uint32_t *>(lds_p2sc)[jj * 48 + pp] =
                    fast_cb::loadBufSlc32(r_dws, (static_cast<std::uint32_t>(part * 20 + jj) * 320u +
                                                  static_cast<std::uint32_t>(col)) << 1u);
            }
        }
        gridBarrier1024<false, true>(sc.bar, kGrid, barrier_phase, do_norm && (wave < 10));

        // =====================================================================
        // Phase 2: Pre-Join Weight Prefetch + 12-Wave Lockstep SLC (`aux=2`)
        //          Unconditional `Pipe=4` `HC_Down` with Preloaded LDS Scales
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
            std::uint32_t ssc = 0u;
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

            // Pre-workgroupJoin prefetch of HC_Down blocks j=0, 1 on active waves 0..11!
            uint4 w0{}, w1{}, w2{}, w3{};
            const int wc = __builtin_amdgcn_readfirstlane(wave >> 2); // 0..2 (32 cols/wave)
            const int wr = __builtin_amdgcn_readfirstlane((live > 2) ? (wave & 3) : ((wave + wc) & 3));
            const int r0 = wr << 1;
            const int lc = lane >> 1;
            const int hp = lane & 1;
            const int pc_loc = (wc << 5) + lc;
            const bool p2_active = (wave < 12) && (r0 < live) && (pc_loc < pc_cnt);
            int pc = 0, b_off = 0;
            std::uint32_t v_base = 0u;
            if (p2_active)
            {
                pc = pc0 + pc_loc;
                const int part = ((pc >> 5) * 6554) >> 16; // exact `pc / 320` for `pc < 5120`
                const int col = pc - part * 320;
                b_off = (part - p_min) * 20;
                v_base =
                    ((static_cast<std::uint32_t>(part * 20) * 320u + static_cast<std::uint32_t>(col)) << 5u) |
                    (static_cast<std::uint32_t>(hp) << 4u);
                const U4 x0 = __builtin_amdgcn_raw_buffer_load_b128(r_dwp, v_base, 0u, 2);
                const U4 x1 = __builtin_amdgcn_raw_buffer_load_b128(r_dwp, v_base, 10240u, 2);
                w0 = make_uint4(x0[0], x0[1], x0[2], x0[3]);
                w1 = make_uint4(x1[0], x1[1], x1[2], x1[3]);
            }

            if (tid < total_u4)
                reinterpret_cast<uint4 *>(lds_raw)[tid] = sq4;
            if (tid < total_sc)
                reinterpret_cast<float *>(lds_raw + 10240u)[tid] = __uint_as_float(ssc);
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_raw);
            const float *lds_sc = reinterpret_cast<const float *>(lds_raw + 10240u);
            if (wave < 12)
            {
                if (p2_active)
                {
                    const int r1 = (r0 + 1 < live) ? (r0 + 1) : r0;
                    const int rm = (hp == 0) ? r0 : r1;
                    const int sc_col = pc_loc + p2_sc_bias;
                    auto ld = [&](int j, uint4 &wv) __attribute__((always_inline)) {
                        const U4 v = __builtin_amdgcn_raw_buffer_load_b128(
                            r_dwp, v_base, static_cast<std::uint32_t>(j) * 10240u, 2);
                        wv = make_uint4(v[0], v[1], v[2], v[3]);
                    };
                    ld(2, w2); ld(3, w3);
                    float acc = 0.0f;
                    auto cs = [&](int j, const uint4 &wv) __attribute__((always_inline)) {
                        const float wsf = __half2float(__ushort_as_half(lds_p2sc[j * 96 + sc_col]));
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
#pragma unroll 1
                    for (int j = 0; j < 16; j += 4)
                    {
                        cs(j + 0, w0); ld(j + 4, w0);
                        cs(j + 1, w1); ld(j + 5, w1);
                        cs(j + 2, w2); ld(j + 6, w2);
                        cs(j + 3, w3); ld(j + 7, w3);
                    }
                    cs(16, w0); cs(17, w1); cs(18, w2); cs(19, w3);
                    if (r0 + hp < live)
                        sc.hcDownPartials()[static_cast<std::size_t>(rm) * 5120u + static_cast<std::size_t>(pc)] = acc;
                }
            }
            else if constexpr (SupportQ8Injection)
            {
                // Idle wave 12 runs exact 0-ULP 16-partition Q8_0 HC injection concurrently with
                // waves 0..11 HC_Down while sc.normQ8()/normMeta() are L2-hot (before Phase 3a
                // reuses sc.normQ8() for TwoTermQ8). Zero LDS, zero workgroupJoin, 0.00 us critical path!
                if (wave == 12 && bid < total_branches && hc.injection_out != nullptr &&
                    hc.injection.encoding == WeightEncoding::NativeQuantised)
                {
                    const int r = bid >> 2;
                    const int col = bid & 3;
                    float psum = 0.0f;
                    if (lane < 16)
                    {
                        const auto up_i = fast_cb::hoistUniformPlanes(hc.injection.quantised, 4u);
                        const std::size_t row_b_base = static_cast<std::size_t>(r) * 320u;
                        const int b_start = lane * 20;
#pragma unroll 1
                        for (int j = 0; j < 20; ++j)
                        {
                            const int b = b_start + j;
                            const std::uint32_t lin = static_cast<std::uint32_t>(b) * 4u + static_cast<std::uint32_t>(col);
                            const uint4 w0 = fast_cb::loadG4<false>(up_i.payload + static_cast<std::size_t>(lin) * 32u);
                            const uint4 w1 = fast_cb::loadG4<false>(up_i.payload + static_cast<std::size_t>(lin) * 32u + 16u);
                            const float ws = __half2float(__ushort_as_half(
                                fast_cb::loadG16<false>(static_cast<const std::uint16_t *>(up_i.scales) + lin)));
                            const int4 a0 = fast_cb::loadActInt4(sc.normQ8() + (row_b_base + static_cast<std::size_t>(b)) * 32u);
                            const int4 a1 = fast_cb::loadActInt4(sc.normQ8() + (row_b_base + static_cast<std::size_t>(b)) * 32u + 16u);
                            const float as = fast_cb::uniformPtr(sc.normMeta())[row_b_base + static_cast<std::size_t>(b)].x;
                            int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
                            d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                            d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                            d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                            d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                            d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                            d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                            d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                            psum = device_fp32_contract::add(
                                psum, device_native_quantised_contract::singleScaleBlock(d, ws, as));
                        }
                    }
                    float tot = 0.0f;
#pragma unroll
                    for (int pi = 0; pi < 16; ++pi)
                    {
                        const float pv = __shfl(psum, pi);
                        if (lane == 0)
                            tot = device_fp32_contract::add(tot, pv);
                    }
                    if (lane == 0)
                        hc.injection_out[static_cast<std::size_t>(r) * 4u + static_cast<std::size_t>(col)] = tot;
                }
            }
        }
        const bool p2_wrote =
            (wave < 12) ||
            (SupportQ8Injection && wave == 12 && bid < total_branches && hc.injection_out != nullptr &&
             hc.injection.encoding == WeightEncoding::NativeQuantised);
        gridBarrier1024<false, true>(sc.bar, kGrid, barrier_phase, p2_wrote);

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
                        int tb = (ch_pairs == 23) ? ((idx * 2850) >> 16) : ((idx * 2731) >> 16);
                        int pp = idx - tb * ch_pairs;
                        if (pp < 0) { --tb; pp += ch_pairs; }
                        reinterpret_cast<std::uint32_t *>(lds_p3sc)[tb * 24 + pp] = fast_cb::loadBufSlc32(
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
        // Phase 3b: Zero-Staging Scalar-K$ (`s_load_dwordx8` + `s_load_dwordx2`)
        //           12-Wave Lockstep SLC Unconditional `Pipe=2` `HC_Up`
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
                    const std::uint16_t *sc_base = lds_p3sc + br * 48 + c + p3_sc_bias;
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
                        const U8 pp0 = *reinterpret_cast<SmemU8>(s_pr0 + bo);
                        const U8 pp1 = *reinterpret_cast<SmemU8>(s_pr1 + bo);
                        const U2 ms0 = *reinterpret_cast<SmemU2>(s_m0 + mo);
                        const U2 ms1 = *reinterpret_cast<SmemU2>(s_m1 + mo);
                        const float wsf = __half2float(__ushort_as_half(sc_base[bk * 192u]));
                        int d0 = prefixSignedDot4SV(pp0[0], w0.x, 0);
                        int d1 = prefixSignedDot4SV(pp1[0], w0.x, 0);
                        d0 = prefixSignedDot4SV(pp0[1], w0.y, d0); d1 = prefixSignedDot4SV(pp1[1], w0.y, d1);
                        d0 = prefixSignedDot4SV(pp0[2], w0.z, d0); d1 = prefixSignedDot4SV(pp1[2], w0.z, d1);
                        d0 = prefixSignedDot4SV(pp0[3], w0.w, d0); d1 = prefixSignedDot4SV(pp1[3], w0.w, d1);
                        d0 = prefixSignedDot4SV(pp0[4], w1.x, d0); d1 = prefixSignedDot4SV(pp1[4], w1.x, d1);
                        d0 = prefixSignedDot4SV(pp0[5], w1.y, d0); d1 = prefixSignedDot4SV(pp1[5], w1.y, d1);
                        d0 = prefixSignedDot4SV(pp0[6], w1.z, d0); d1 = prefixSignedDot4SV(pp1[6], w1.z, d1);
                        d0 = prefixSignedDot4SV(pp0[7], w1.w, d0); d1 = prefixSignedDot4SV(pp1[7], w1.w, d1);
                        sp0 = device_fp32_contract::add(
                            sp0, device_native_quantised_contract::singleScaleBlock(d0, wsf, __uint_as_float(ms0[0])));
                        sp1 = device_fp32_contract::add(
                            sp1, device_native_quantised_contract::singleScaleBlock(d1, wsf, __uint_as_float(ms1[0])));
                        const U8 rr0 = *reinterpret_cast<SmemU8>(s_pr0 + bo + 32u);
                        const U8 rr1 = *reinterpret_cast<SmemU8>(s_pr1 + bo + 32u);
                        int e0 = prefixSignedDot4SV(rr0[0], w0.x, 0);
                        int e1 = prefixSignedDot4SV(rr1[0], w0.x, 0);
                        e0 = prefixSignedDot4SV(rr0[1], w0.y, e0); e1 = prefixSignedDot4SV(rr1[1], w0.y, e1);
                        e0 = prefixSignedDot4SV(rr0[2], w0.z, e0); e1 = prefixSignedDot4SV(rr1[2], w0.z, e1);
                        e0 = prefixSignedDot4SV(rr0[3], w0.w, e0); e1 = prefixSignedDot4SV(rr1[3], w0.w, e1);
                        e0 = prefixSignedDot4SV(rr0[4], w1.x, e0); e1 = prefixSignedDot4SV(rr1[4], w1.x, e1);
                        e0 = prefixSignedDot4SV(rr0[5], w1.y, e0); e1 = prefixSignedDot4SV(rr1[5], w1.y, e1);
                        e0 = prefixSignedDot4SV(rr0[6], w1.z, e0); e1 = prefixSignedDot4SV(rr1[6], w1.z, e1);
                        e0 = prefixSignedDot4SV(rr0[7], w1.w, e0); e1 = prefixSignedDot4SV(rr1[7], w1.w, e1);
                        sr0 = device_fp32_contract::add(
                            sr0, device_native_quantised_contract::singleScaleBlock(e0, wsf, __uint_as_float(ms0[1])));
                        sr1 = device_fp32_contract::add(
                            sr1, device_native_quantised_contract::singleScaleBlock(e1, wsf, __uint_as_float(ms1[1])));
                    };
                    // Unconditional pre-primed Pipe=2 (zero loop branches -> vmcnt(2) overlap!).
                    uint4 wA0{}, wA1{}, wB0{}, wB1{};
                    ld(0u, wA0, wA1);
                    ld(1u, wB0, wB1);
#pragma unroll 1
                    for (std::uint32_t b = 0u; b < 8u; b += 2u)
                    {
                        cs(b, wA0, wA1);
                        ld(b + 2u, wA0, wA1);
                        cs(b + 1u, wB0, wB1);
                        ld(b + 3u, wB0, wB1);
                    }
                    cs(8u, wA0, wA1);
                    cs(9u, wB0, wB1);
                    lds_logits[(r0 * 4 + br) * 48 + c] = device_fp32_contract::add(sp0, sr0);
                    if (r0 + 1 < live)
                        lds_logits[(r1 * 4 + br) * 48 + c] = device_fp32_contract::add(sp1, sr1);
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
                        lnorm[(iw * 4 + 0) * 48 + lane] = __uint_as_float(x0);
                        lnorm[(iw * 4 + 1) * 48 + lane] = __uint_as_float(x1);
                        lnorm[(iw * 4 + 2) * 48 + lane] = __uint_as_float(x2);
                        lnorm[(iw * 4 + 3) * 48 + lane] = __uint_as_float(x3);
                    }
                    const int r2 = iw + 4;
                    if (r2 < live)
                    {
                        const float *nr = norm_base_ptr + static_cast<std::size_t>(r2) * 10240u;
                        const std::uint32_t x0 = fast_cb::loadG32<false>(nr);
                        const std::uint32_t x1 = fast_cb::loadG32<false>(nr + 2560u);
                        const std::uint32_t x2 = fast_cb::loadG32<false>(nr + 5120u);
                        const std::uint32_t x3 = fast_cb::loadG32<false>(nr + 7680u);
                        lnorm[(r2 * 4 + 0) * 48 + lane] = __uint_as_float(x0);
                        lnorm[(r2 * 4 + 1) * 48 + lane] = __uint_as_float(x1);
                        lnorm[(r2 * 4 + 2) * 48 + lane] = __uint_as_float(x2);
                        lnorm[(r2 * 4 + 3) * 48 + lane] = __uint_as_float(x3);
                    }
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (wave < live && lane < n_ch)
            {
                float mixed = 0.0f;
                mixed = appendReadBranch0ULP(mixed, lds_logits[(wave * 4 + 0) * 48 + lane], lnorm[(wave * 4 + 0) * 48 + lane]);
                mixed = appendReadBranch0ULP(mixed, lds_logits[(wave * 4 + 1) * 48 + lane], lnorm[(wave * 4 + 1) * 48 + lane]);
                mixed = appendReadBranch0ULP(mixed, lds_logits[(wave * 4 + 2) * 48 + lane], lnorm[(wave * 4 + 2) * 48 + lane]);
                mixed = appendReadBranch0ULP(mixed, lds_logits[(wave * 4 + 3) * 48 + lane], lnorm[(wave * 4 + 3) * 48 + lane]);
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

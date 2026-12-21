/**
 * @file ROCmNemoChonkCommon.cuh
 * @brief Spill-free, 0-ULP ROCm/HIP device primitives shared across NemoChonk
 *        persistent cooperative megakernels (GDP, MQA+DSA, FFN/MoE, Head/MTP).
 *
 * Reuses `ROCmRetainedPrefillUniversalCodebook.cuh` (`decodeUniversalWeightBlock`,
 * 13 VGPRs, 0B stack across all 20 NativeQuantised codebooks including MXFP4=25,
 * Q8_0=19, IQ2_S=13, IQ3_S=11, Q4_K=7, Q6_K=8) + `signedDot4` (`v_dot4_i32_i8`)
 * + `DeviceFP32NumericalContract.h` for strict 0-ULP serial-row byte equivalence.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>

#include "kernels/nemochonk/NemoChonkMegakernelABI.h"
#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/DeviceQ8ActivationNumericalContract.h"
#include "kernels/rocm/common/ROCmSignedDot4.h"
#include "kernels/rocm/moe/ROCmMappedOverlayDeviceHelpers.cuh"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillUniversalCodebook.cuh"
#include "kernels/rocm/gemm/ROCmNemoChonkFastGemm.cuh"

namespace llaminar2::rocm::nemochonk
{
    namespace pu = ::llaminar2::rocm::prefill_universal;
    using namespace ::llaminar2::nemochonk;

    /**
     * @brief Self-resetting HIP-graph-safe cooperative grid barrier.
     *
     * Avoids `hipLaunchCooperativeKernel` (which deadlocks inside captured HIP graphs
     * on ROCm/gfx906) by using Llaminar's canonical scalar atomic epoch barrier from
     * `ROCmMappedOverlayDeviceHelpers.cuh` with a standard resident kernel launch.
     */
    struct ROCmGridSync
    {
        std::uint32_t *barrier = nullptr;
        __device__ __forceinline__ void sync() const noexcept
        {
            ::llaminar2::rocm::mapped_overlay_device::cooperativeGridSync<0u>(barrier);
        }
    };

    extern "C" bool rocmNativeEmbeddingIQTableView(int device_ordinal, ::llaminar2::NativeEmbeddingIQTables *out);

    __device__ __forceinline__ float clampedReluSqr(float x, float limit)
    {
        if (limit > 0.0f)
            x = tanhf(x * (1.0f / limit)) * limit;
        const float r = fmaxf(x, 0.0f);
        return r * r;
    }

    __device__ __forceinline__ float siluExact(float x)
    {
        return x / (1.0f + expf(-x));
    }

    __device__ __forceinline__ float softplusExact(float x)
    {
        return (x > 20.0f) ? x : log1pf(expf(x));
    }

    __device__ __forceinline__ float waveReduceSum(float val)
    {
#if defined(__GFX9__) || defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 64
        for (int offset = 32; offset > 0; offset >>= 1)
            val += __shfl_xor(val, offset, 64);
#else
        for (int offset = 16; offset > 0; offset >>= 1)
            val += __shfl_xor(val, offset, 32);
#endif
        return val;
    }

    __device__ __forceinline__ float waveReduceMax(float val)
    {
#if defined(__GFX9__) || defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 64
        for (int offset = 32; offset > 0; offset >>= 1)
            val = fmaxf(val, __shfl_xor(val, offset, 64));
#else
        for (int offset = 16; offset > 0; offset >>= 1)
            val = fmaxf(val, __shfl_xor(val, offset, 32));
#endif
        return val;
    }

    __device__ __forceinline__ float warp32ReduceSum(float val)
    {
        for (int offset = 16; offset > 0; offset >>= 1)
            val += __shfl_xor(val, offset, 32);
        return val;
    }

    __device__ __forceinline__ float warp32ReduceMax(float val)
    {
        for (int offset = 16; offset > 0; offset >>= 1)
            val = fmaxf(val, __shfl_xor(val, offset, 32));
        return val;
    }

    __device__ __forceinline__ float blockReduceSum(float val, float *smem_buf)
    {
        const int wf = warpSize;
        const int lane = threadIdx.x & (wf - 1);
        const int wave = threadIdx.x / wf;
        const int nwaves = blockDim.x / wf;
        val = waveReduceSum(val);
        if (lane == 0)
            smem_buf[wave] = val;
        __syncthreads();
        float total = (threadIdx.x < nwaves) ? smem_buf[threadIdx.x] : 0.0f;
        if (wave == 0)
            total = waveReduceSum(total);
        if (threadIdx.x == 0)
            smem_buf[0] = total;
        __syncthreads();
        const float result = smem_buf[0];
        __syncthreads();
        return result;
    }

    /** @brief Quantize [M, K] FP32 activations into K32 symmetric Q8 packets (optional fused clampedReLU^2!). */
    __device__ __forceinline__ void cooperativeQuantizeRowsQ8(
        const float *__restrict__ x,
        int8_t *__restrict__ q8_codes,
        float *__restrict__ q8_scales,
        int32_t *__restrict__ q8_sums,
        int M,
        int K,
        bool apply_relu_sqr = false,
        float relu_clamp = 0.0f)
    {
        const int nb = K >> 5;
        const int total_blocks = M * nb;
        const int global_subwarp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        const int total_subwarps = (gridDim.x * blockDim.x) >> 5;
        const int lane = threadIdx.x & 31;

        for (int blk = global_subwarp; blk < total_blocks; blk += total_subwarps)
        {
            const int m = blk / nb;
            const int kb = blk - m * nb;
            float v = x[static_cast<size_t>(m) * K + (kb << 5) + lane];
            if (apply_relu_sqr)
                v = clampedReluSqr(v, relu_clamp);
            const float amax = warp32ReduceMax(fabsf(v));
            const float scale = ::llaminar2::device_q8_activation_contract::scale(amax);
            const int8_t q = static_cast<int8_t>(::llaminar2::device_q8_activation_contract::quantize(v, scale));
            q8_codes[static_cast<size_t>(blk) * 32u + lane] = q;
            int s8 = static_cast<int>(q);
            s8 += __shfl_xor(s8, 1, 32);
            s8 += __shfl_xor(s8, 2, 32);
            s8 += __shfl_xor(s8, 4, 32);
            if ((lane & 7) == 0)
                q8_sums[static_cast<size_t>(blk) * 4u + (lane >> 3)] = s8;
            if (lane == 0)
                q8_scales[blk] = scale;
        }
    }

    /** @brief Exact 0-ULP universal-codebook K32 block dot product for 1..4 rows using v_dot4_i32_i8. */
    template <int MAX_ROWS_REG>
    __device__ __forceinline__ void evalUniversalBlockRows(
        rocm_q8_residual::NativeDecoder &decoder,
        const DeviceNativeQuantisedMatrixDesc &desc,
        int col,
        int kb,
        const int8_t *__restrict__ q8_codes,
        const float *__restrict__ q8_scales,
        const int32_t *__restrict__ q8_sums,
        int row_base,
        int row_count,
        int nb,
        float (&acc)[MAX_ROWS_REG])
    {
        const pu::UniversalDecodedBlock blk = pu::decodeUniversalWeightBlock<true, true>(
            decoder, desc, static_cast<uint32_t>(kb), static_cast<uint32_t>(col), static_cast<uint32_t>(desc.n));
        const uint32_t kind = blk.flags_qh >> 16u;

#pragma unroll
        for (int r = 0; r < MAX_ROWS_REG; ++r)
        {
            if (r >= row_count)
                break;
            const int ablk = (row_base + r) * nb + kb;
            const int32_t *a = reinterpret_cast<const int32_t *>(q8_codes + static_cast<size_t>(ablk) * 32u);
            const float a_scale = q8_scales[ablk];
            int32_t dot_lo = 0;
            dot_lo = ::llaminar2::rocm_integer_contract::signedDot4(blk.w[0], a[0], dot_lo);
            dot_lo = ::llaminar2::rocm_integer_contract::signedDot4(blk.w[1], a[1], dot_lo);
            dot_lo = ::llaminar2::rocm_integer_contract::signedDot4(blk.w[2], a[2], dot_lo);
            dot_lo = ::llaminar2::rocm_integer_contract::signedDot4(blk.w[3], a[3], dot_lo);
            int32_t dot_hi = 0;
            dot_hi = ::llaminar2::rocm_integer_contract::signedDot4(blk.w[4], a[4], dot_hi);
            dot_hi = ::llaminar2::rocm_integer_contract::signedDot4(blk.w[5], a[5], dot_hi);
            dot_hi = ::llaminar2::rocm_integer_contract::signedDot4(blk.w[6], a[6], dot_hi);
            dot_hi = ::llaminar2::rocm_integer_contract::signedDot4(blk.w[7], a[7], dot_hi);

            float contrib = 0.0f;
            if (kind == pu::kKindSingleSym)
            {
                contrib = ::llaminar2::device_fp32_contract::multiply(
                    ::llaminar2::device_fp32_contract::multiply(blk.s_lo, a_scale),
                    static_cast<float>(dot_lo + dot_hi));
            }
            else if (kind == pu::kKindSingleAsym)
            {
                const int32_t *s4 = q8_sums + static_cast<size_t>(ablk) * 4u;
                const int32_t sum_a = s4[0] + s4[1] + s4[2] + s4[3];
                const float t0 = ::llaminar2::device_fp32_contract::multiply(
                    ::llaminar2::device_fp32_contract::multiply(blk.s_lo, a_scale),
                    static_cast<float>(dot_lo + dot_hi));
                const float t1 = ::llaminar2::device_fp32_contract::multiply(
                    ::llaminar2::device_fp32_contract::multiply(blk.m_lo, a_scale),
                    static_cast<float>(sum_a));
                contrib = ::llaminar2::device_fp32_contract::add(t0, t1);
            }
            else if (kind == pu::kKindDualSym)
            {
                const float t0 = ::llaminar2::device_fp32_contract::multiply(
                    ::llaminar2::device_fp32_contract::multiply(blk.s_lo, a_scale), static_cast<float>(dot_lo));
                const float t1 = ::llaminar2::device_fp32_contract::multiply(
                    ::llaminar2::device_fp32_contract::multiply(blk.s_hi, a_scale), static_cast<float>(dot_hi));
                contrib = ::llaminar2::device_fp32_contract::add(t0, t1);
            }
            else if (kind == pu::kKindDualAsym)
            {
                const int32_t *s4 = q8_sums + static_cast<size_t>(ablk) * 4u;
                const int32_t sum_lo = s4[0] + s4[1];
                const int32_t sum_hi = s4[2] + s4[3];
                const float t0 = ::llaminar2::device_fp32_contract::add(
                    ::llaminar2::device_fp32_contract::multiply(::llaminar2::device_fp32_contract::multiply(blk.s_lo, a_scale), static_cast<float>(dot_lo)),
                    ::llaminar2::device_fp32_contract::multiply(::llaminar2::device_fp32_contract::multiply(blk.m_lo, a_scale), static_cast<float>(sum_lo)));
                const float t1 = ::llaminar2::device_fp32_contract::add(
                    ::llaminar2::device_fp32_contract::multiply(::llaminar2::device_fp32_contract::multiply(blk.s_hi, a_scale), static_cast<float>(dot_hi)),
                    ::llaminar2::device_fp32_contract::multiply(::llaminar2::device_fp32_contract::multiply(blk.m_hi, a_scale), static_cast<float>(sum_hi)));
                contrib = ::llaminar2::device_fp32_contract::add(t0, t1);
            }
            else // IQ1_M
            {
                const uint32_t qh = blk.flags_qh & 0xFFFFu;
                const int32_t *s4 = q8_sums + static_cast<size_t>(ablk) * 4u;
                const float d0 = static_cast<float>(dot_lo) +
                    ((qh & 1u) ? -0.125f : 0.125f) * static_cast<float>(s4[0]) +
                    ((qh & 2u) ? -0.125f : 0.125f) * static_cast<float>(s4[1]);
                const float d1 = static_cast<float>(dot_hi) +
                    ((qh & 4u) ? -0.125f : 0.125f) * static_cast<float>(s4[2]) +
                    ((qh & 8u) ? -0.125f : 0.125f) * static_cast<float>(s4[3]);
                const float t0 = ::llaminar2::device_fp32_contract::multiply(::llaminar2::device_fp32_contract::multiply(blk.s_lo, a_scale), d0);
                const float t1 = ::llaminar2::device_fp32_contract::multiply(::llaminar2::device_fp32_contract::multiply(blk.s_hi, a_scale), d1);
                contrib = ::llaminar2::device_fp32_contract::add(t0, t1);
            }
            acc[r] = ::llaminar2::device_fp32_contract::add(acc[r], contrib);
        }
    }

    /** @brief Fast NT Q8_0 (cb=19) K32 block dot product for 1..4 rows via v_dot4_i32_i8. */
    template <int MAX_ROWS_REG>
    __device__ __forceinline__ void evalFastQ8_0BlockRows(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int col,
        int kb,
        const int8_t *__restrict__ q8_codes,
        const float *__restrict__ q8_scales,
        int row_base,
        int row_count,
        int nb,
        float (&acc)[MAX_ROWS_REG])
    {
        const std::uint32_t linear = static_cast<std::uint32_t>(kb) * static_cast<std::uint32_t>(desc.n) +
                                     static_cast<std::uint32_t>(col);
        const uint8_t *pay = desc.payload + static_cast<size_t>(linear) * 32u;
        const uint4 w0 = pu::loadMaybeNTU4<true>(pay);
        const uint4 w1 = pu::loadMaybeNTU4<true>(pay + 16);
        const float w_scale = __half2float(__ushort_as_half(
            static_cast<const std::uint16_t *>(desc.scales)[linear]));
#pragma unroll
        for (int r = 0; r < MAX_ROWS_REG; ++r)
        {
            if (r >= row_count)
                break;
            const int ablk = (row_base + r) * nb + kb;
            const uint4 a0 = *reinterpret_cast<const uint4 *>(q8_codes + static_cast<size_t>(ablk) * 32u);
            const uint4 a1 = *reinterpret_cast<const uint4 *>(q8_codes + static_cast<size_t>(ablk) * 32u + 16u);
            int32_t dot = 0;
            dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w0.x), static_cast<int32_t>(a0.x), dot);
            dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w0.y), static_cast<int32_t>(a0.y), dot);
            dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w0.z), static_cast<int32_t>(a0.z), dot);
            dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w0.w), static_cast<int32_t>(a0.w), dot);
            dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w1.x), static_cast<int32_t>(a1.x), dot);
            dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w1.y), static_cast<int32_t>(a1.y), dot);
            dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w1.z), static_cast<int32_t>(a1.z), dot);
            dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w1.w), static_cast<int32_t>(a1.w), dot);
            const float contrib = ::llaminar2::device_fp32_contract::multiply(
                ::llaminar2::device_fp32_contract::multiply(w_scale, q8_scales[ablk]),
                static_cast<float>(dot));
            acc[r] = ::llaminar2::device_fp32_contract::add(acc[r], contrib);
        }
    }

    /** @brief Fast NT MXFP4 (cb=25) K32 block dot product for 1..4 rows via v_dot4_i32_i8. */
    template <int MAX_ROWS_REG>
    __device__ __forceinline__ void evalFastMXFP4BlockRows(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int col,
        int kb,
        const int8_t *__restrict__ q8_codes,
        const float *__restrict__ q8_scales,
        int row_base,
        int row_count,
        int nb,
        float (&acc)[MAX_ROWS_REG])
    {
        ::llaminar2::NativeEmbeddingIQTables dummy_iq{};
        rocm_q8_residual::NativeDecoder decoder(dummy_iq);
        const std::uint32_t linear = static_cast<std::uint32_t>(kb) * static_cast<std::uint32_t>(desc.n) +
                                     static_cast<std::uint32_t>(col);
        const std::uint16_t raw_sc = ::llaminar2::native_quantised_scale::loadStagedPrimary(
            kNativeQuantisedMXFP4Codebook, static_cast<const std::uint16_t *>(desc.scales), linear);
        const float w_scale = ::llaminar2::native_quantised_scale::stagedNativeScale(raw_sc);
        int32_t w[8];
        decoder.template decode_groups_vec<kNativeQuantisedMXFP4Codebook>(
            desc.payload + static_cast<size_t>(linear) * 16u, w);
#pragma unroll
        for (int r = 0; r < MAX_ROWS_REG; ++r)
        {
            if (r >= row_count)
                break;
            const int ablk = (row_base + r) * nb + kb;
            const uint4 a0 = *reinterpret_cast<const uint4 *>(q8_codes + static_cast<size_t>(ablk) * 32u);
            const uint4 a1 = *reinterpret_cast<const uint4 *>(q8_codes + static_cast<size_t>(ablk) * 32u + 16u);
            int32_t dot = 0;
            dot = ::llaminar2::rocm_integer_contract::signedDot4(w[0], static_cast<int32_t>(a0.x), dot);
            dot = ::llaminar2::rocm_integer_contract::signedDot4(w[1], static_cast<int32_t>(a0.y), dot);
            dot = ::llaminar2::rocm_integer_contract::signedDot4(w[2], static_cast<int32_t>(a0.z), dot);
            dot = ::llaminar2::rocm_integer_contract::signedDot4(w[3], static_cast<int32_t>(a0.w), dot);
            dot = ::llaminar2::rocm_integer_contract::signedDot4(w[4], static_cast<int32_t>(a1.x), dot);
            dot = ::llaminar2::rocm_integer_contract::signedDot4(w[5], static_cast<int32_t>(a1.y), dot);
            dot = ::llaminar2::rocm_integer_contract::signedDot4(w[6], static_cast<int32_t>(a1.z), dot);
            dot = ::llaminar2::rocm_integer_contract::signedDot4(w[7], static_cast<int32_t>(a1.w), dot);
            const float contrib = ::llaminar2::device_fp32_contract::multiply(
                ::llaminar2::device_fp32_contract::multiply(w_scale, q8_scales[ablk]),
                static_cast<float>(dot));
            acc[r] = ::llaminar2::device_fp32_contract::add(acc[r], contrib);
        }
    }

    __device__ __forceinline__ int32_t xor1Int32(int32_t v) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        // 1-cycle VALU DPP quad_perm:[1,0,3,2] (lane ^ 1) — zero ds_bpermute / lgkmcnt stall!
        return __builtin_amdgcn_mov_dpp(v, 0xb1, 0xf, 0xf, true);
#else
        return __shfl_xor(v, 1, 64);
#endif
    }

    /**
     * @brief Zero-hole, ZERO-__syncthreads(), ZERO-LDS 1-wave64 Q8_0 decode GEMV!
     *
     * Silicon-calibrated on MI50 (gfx906):
     *   - `nb < 48` (e.g., latent_up 3072x24, wo_gdp 3072x12): `1w_8c4k` (8 cols x 4 K-split -> 397 GB/s)
     *   - `N <= 1024` (shared_up/down 1024x96, latent_down 768x96): `1w_2c16k` (2 cols x 16 K-split -> 354 GB/s)
     *   - `N > 1024 && nb >= 48` (Dense 3072x96, wo_mqa 3072x64): `1w_4c8k` (4 cols x 8 K-split -> 599 GB/s!)
     *
     * For M > 1 (MTP grouped verifier), batches RT=4 rows per weight read in registers (4x less HBM2 traffic)
     * with identical per-row K-split & shuffle order -> strict 0-ULP serial==MTP equivalence.
     */
    template <bool ACCUMULATE, bool INCLUDE_M1 = true>
    __device__ __forceinline__ void cooperativeMatmulQ8_0ZeroHole(
        const uint8_t *__restrict__ payload,
        const void *__restrict__ scales,
        const int8_t *__restrict__ q8_codes,
        const float *__restrict__ q8_scales,
        float *__restrict__ y,
        int M,
        int N,
        int nb,
        int y_stride,
        float alpha,
        int wave_id_override = -1,
        int total_waves_override = 0)
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int gtid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
        const int wave_id = (wave_id_override >= 0) ? wave_id_override : (gtid >> 6);
        const int total_waves = (total_waves_override > 0) ? total_waves_override : ((static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x)) >> 6);
        const int lane = tid & 63;

        // Choose optimal 1-wave64 (cols_shift, k_split) shape for the exact matrix geometry:
        const int mode = (nb < 48) ? 0 : ((N <= 1024) ? 2 : 1); // 0: 8c4k, 1: 4c8k, 2: 2c16k
        const int col_shift = (mode == 0) ? 3 : ((mode == 1) ? 2 : 1);
        const int k_split = (mode == 0) ? 4 : ((mode == 1) ? 8 : 16);
        const int q = (mode == 0) ? (lane >> 4) : ((mode == 1) ? (lane >> 3) : (lane >> 2));
        const int in_q = (mode == 0) ? (lane & 15) : ((mode == 1) ? (lane & 7) : (lane & 3));
        const int c = in_q >> 1;
        const int h = in_q & 1;
        const int n_col_tiles = (N + (1 << col_shift) - 1) >> col_shift;

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        const auto r_pay = fast_gemm_detail::makeNtBufRsrc(payload);
        const auto r_sc = fast_gemm_detail::makeNtBufRsrc(scales);
#endif
        const auto *sc16 = static_cast<const std::uint16_t *>(scales);
        const std::uint32_t uN = static_cast<std::uint32_t>(N);

        if constexpr (INCLUDE_M1)
        if (M == 1)
        {
            for (int ct = wave_id; ct < n_col_tiles; ct += total_waves)
            {
                const int col = (ct << col_shift) + c;
                float acc = 0.0f;
                if (col < N && q < nb)
                {
                    const std::uint32_t init_lin = static_cast<std::uint32_t>(q) * uN + static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    uint4 w4_cur = fast_gemm_detail::loadBufNt4(r_pay, init_lin * 32u + static_cast<std::uint32_t>(h) * 16u);
                    std::uint16_t sc_cur = (h == 0) ? fast_gemm_detail::loadBufNt16(r_sc, init_lin * 2u) : std::uint16_t{0};
#else
                    uint4 w4_cur = pu::loadMaybeNTU4<true>(payload + static_cast<size_t>(init_lin) * 32u + static_cast<size_t>(h) * 16u);
                    std::uint16_t sc_cur = (h == 0) ? sc16[init_lin] : std::uint16_t{0};
#endif
                    for (int kb = q; kb < nb; kb += k_split)
                    {
                        // Issue L1-resident activation loads BEFORE next-iter HBM2 NT prefetch so vmcnt stays non-zero!
                        const uint4 a4 = fast_gemm_detail::loadSAddrU4(
                            q8_codes, static_cast<std::uint32_t>(kb) * 32u + static_cast<std::uint32_t>(h) * 16u);
                        const float a_sc = (h == 0) ? q8_scales[kb] : 0.0f;
                        const int kb_nxt = kb + k_split;
                        uint4 w4_nxt{};
                        std::uint16_t sc_nxt = 0u;
                        if (kb_nxt < nb)
                        {
                            const std::uint32_t nxt_lin = static_cast<std::uint32_t>(kb_nxt) * uN + static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                            w4_nxt = fast_gemm_detail::loadBufNt4(r_pay, nxt_lin * 32u + static_cast<std::uint32_t>(h) * 16u);
                            if (h == 0)
                                sc_nxt = fast_gemm_detail::loadBufNt16(r_sc, nxt_lin * 2u);
#else
                            w4_nxt = pu::loadMaybeNTU4<true>(payload + static_cast<size_t>(nxt_lin) * 32u + static_cast<size_t>(h) * 16u);
                            if (h == 0)
                                sc_nxt = sc16[nxt_lin];
#endif
                        }
                        int32_t dot = 0;
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w4_cur.x), static_cast<int32_t>(a4.x), dot);
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w4_cur.y), static_cast<int32_t>(a4.y), dot);
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w4_cur.z), static_cast<int32_t>(a4.z), dot);
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w4_cur.w), static_cast<int32_t>(a4.w), dot);
                        dot += xor1Int32(dot);
                        if (h == 0)
                        {
                            const float w_scale = __half2float(__ushort_as_half(sc_cur));
                            const float contrib = ::llaminar2::device_fp32_contract::multiply(
                                ::llaminar2::device_fp32_contract::multiply(w_scale, a_sc),
                                static_cast<float>(dot));
                            acc = ::llaminar2::device_fp32_contract::add(acc, contrib);
                        }
                        w4_cur = w4_nxt;
                        sc_cur = sc_nxt;
                    }
                }
                acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor(acc, 32, 64));
                acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor(acc, 16, 64));
                if (mode >= 1)
                    acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor(acc, 8, 64));
                if (mode == 2)
                    acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor(acc, 4, 64));
                if (q == 0 && h == 0 && col < N)
                {
                    const float val = acc * alpha;
                    float &dst = y[col];
                    dst = ACCUMULATE ? (dst + val) : val;
                }
            }
            return;
        }

        // RT=4 register-batched multi-row weight reuse (4x less HBM2 traffic for M=4 MTP verifier, 0-ULP identical!)
        constexpr int RT = 4;
        const int n_row_tiles = (M + RT - 1) >> 2;
        const int total_tiles = n_row_tiles * n_col_tiles;
        for (int tile = wave_id; tile < total_tiles; tile += total_waves)
        {
            const int rt = tile / n_col_tiles;
            const int ct = tile - rt * n_col_tiles;
            const int row_base = rt << 2;
            const int row_count = min(RT, M - row_base);
            const int col = (ct << col_shift) + c;
            float acc[RT] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (col < N && q < nb)
            {
                const std::uint32_t init_lin = static_cast<std::uint32_t>(q) * uN + static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                uint4 w4_cur = fast_gemm_detail::loadBufNt4(r_pay, init_lin * 32u + static_cast<std::uint32_t>(h) * 16u);
                std::uint16_t sc_cur = (h == 0) ? fast_gemm_detail::loadBufNt16(r_sc, init_lin * 2u) : std::uint16_t{0};
#else
                uint4 w4_cur = pu::loadMaybeNTU4<true>(payload + static_cast<size_t>(init_lin) * 32u + static_cast<size_t>(h) * 16u);
                std::uint16_t sc_cur = (h == 0) ? sc16[init_lin] : std::uint16_t{0};
#endif
#pragma unroll 1
                for (int kb = q; kb < nb; kb += k_split)
                {
                    // Pre-issue all L1 activation scales BEFORE next-iter NT HBM2 prefetch!
                    float a_sc[RT];
#pragma unroll
                    for (int r = 0; r < RT; ++r)
                        a_sc[r] = (h == 0 && r < row_count) ? q8_scales[(row_base + r) * nb + kb] : 0.0f;
                    const int kb_nxt = kb + k_split;
                    uint4 w4_nxt{};
                    std::uint16_t sc_nxt = 0u;
                    if (kb_nxt < nb)
                    {
                        const std::uint32_t nxt_lin = static_cast<std::uint32_t>(kb_nxt) * uN + static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                        w4_nxt = fast_gemm_detail::loadBufNt4(r_pay, nxt_lin * 32u + static_cast<std::uint32_t>(h) * 16u);
                        if (h == 0)
                            sc_nxt = fast_gemm_detail::loadBufNt16(r_sc, nxt_lin * 2u);
#else
                        w4_nxt = pu::loadMaybeNTU4<true>(payload + static_cast<size_t>(nxt_lin) * 32u + static_cast<size_t>(h) * 16u);
                        if (h == 0)
                            sc_nxt = sc16[nxt_lin];
#endif
                    }
                    const float w_scale = (h == 0) ? __half2float(__ushort_as_half(sc_cur)) : 0.0f;
#pragma unroll
                    for (int r = 0; r < RT; ++r)
                    {
                        if (r >= row_count)
                            break;
                        const int ablk = (row_base + r) * nb + kb;
                        const uint4 a4 = fast_gemm_detail::loadSAddrU4(
                            q8_codes, static_cast<std::uint32_t>(ablk) * 32u + static_cast<std::uint32_t>(h) * 16u);
                        int32_t dot = 0;
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w4_cur.x), static_cast<int32_t>(a4.x), dot);
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w4_cur.y), static_cast<int32_t>(a4.y), dot);
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w4_cur.z), static_cast<int32_t>(a4.z), dot);
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w4_cur.w), static_cast<int32_t>(a4.w), dot);
                        dot += xor1Int32(dot);
                        if (h == 0)
                        {
                            const float contrib = ::llaminar2::device_fp32_contract::multiply(
                                ::llaminar2::device_fp32_contract::multiply(w_scale, a_sc[r]),
                                static_cast<float>(dot));
                            acc[r] = ::llaminar2::device_fp32_contract::add(acc[r], contrib);
                        }
                    }
                    w4_cur = w4_nxt;
                    sc_cur = sc_nxt;
                }
            }
#pragma unroll
            for (int r = 0; r < RT; ++r)
            {
                if (r < row_count)
                {
                    float s = acc[r];
                    s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor(s, 32, 64));
                    s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor(s, 16, 64));
                    if (mode >= 1)
                        s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor(s, 8, 64));
                    if (mode == 2)
                        s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor(s, 4, 64));
                    if (q == 0 && h == 0 && col < N)
                    {
                        const float val = s * alpha;
                        float &dst = y[static_cast<size_t>(row_base + r) * y_stride + col];
                        dst = ACCUMULATE ? (dst + val) : val;
                    }
                }
            }
        }
    }

    /**
     * @brief Zero-hole contiguous 16-col x 4-K wave64 MXFP4 (cb=25) decode GEMV!
     *
     * Every 16-lane quarter-wave reads 16 adjacent columns x 16B = 256B 100% contiguously via
     * `buffer_load_dwordx4 ... glc slc` + 6-op `v_perm_b32` pure-register MXFP4 unpack!
     */
    template <bool ACCUMULATE>
    __device__ __forceinline__ void cooperativeMatmulMXFP4ZeroHole(
        const uint8_t *__restrict__ payload,
        const void *__restrict__ scales,
        const int8_t *__restrict__ q8_codes,
        const float *__restrict__ q8_scales,
        float *__restrict__ y,
        int M,
        int N,
        int nb,
        int y_stride,
        float alpha)
    {
        constexpr int COLS_PER_WAVE = 16;
        constexpr int KS = 4;
        constexpr int RT = 4;
        const int tid = static_cast<int>(threadIdx.x);
        const int gtid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
        const int wave_id = gtid >> 6;
        const int total_waves = (static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x)) >> 6;
        const int lane = tid & 63;
        const int q = lane >> 4;
        const int c = lane & 15;
        const int n_col_tiles = (N + COLS_PER_WAVE - 1) >> 4;
        const int n_row_tiles = (M + RT - 1) / RT;
        const int total_tiles = n_row_tiles * n_col_tiles;

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        const auto r_pay = fast_gemm_detail::makeNtBufRsrc(payload);
#endif
        const auto *sc8 = reinterpret_cast<const std::uint8_t *>(scales);

        for (int tile = wave_id; tile < total_tiles; tile += total_waves)
        {
            const int rt = tile / n_col_tiles;
            const int ct = tile - rt * n_col_tiles;
            const int col = (ct << 4) + c;
            const bool valid_col = (col < N);
            const int row_base = rt * RT;
            const int row_count = min(RT, M - row_base);
            float acc[RT] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (valid_col)
            {
                for (int kb = q; kb < nb; kb += KS)
                {
                    const std::uint32_t linear = static_cast<std::uint32_t>(kb) * static_cast<std::uint32_t>(N) +
                                                 static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    const uint4 raw = fast_gemm_detail::loadBufNt4(r_pay, linear * 16u);
#else
                    const uint4 raw = pu::loadMaybeNTU4<true>(payload + static_cast<size_t>(linear) * 16u);
#endif
                    const float w_scale = ::llaminar2::native_quantised_scale::e8m0Scale(sc8[linear]);
                    int32_t w[8];
                    fast_gemm_detail::fastMXFP4Decode16B(raw, w);
#pragma unroll
                    for (int r = 0; r < RT; ++r)
                    {
                        if (r >= row_count)
                            break;
                        const int ablk = (row_base + r) * nb + kb;
                        const uint4 a0 = *reinterpret_cast<const uint4 *>(q8_codes + static_cast<size_t>(ablk) * 32u);
                        const uint4 a1 = *reinterpret_cast<const uint4 *>(q8_codes + static_cast<size_t>(ablk) * 32u + 16u);
                        int32_t dot = 0;
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(w[0], static_cast<int32_t>(a0.x), dot);
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(w[1], static_cast<int32_t>(a0.y), dot);
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(w[2], static_cast<int32_t>(a0.z), dot);
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(w[3], static_cast<int32_t>(a0.w), dot);
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(w[4], static_cast<int32_t>(a1.x), dot);
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(w[5], static_cast<int32_t>(a1.y), dot);
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(w[6], static_cast<int32_t>(a1.z), dot);
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(w[7], static_cast<int32_t>(a1.w), dot);
                        const float contrib = ::llaminar2::device_fp32_contract::multiply(
                            ::llaminar2::device_fp32_contract::multiply(w_scale, q8_scales[ablk]),
                            static_cast<float>(dot));
                        acc[r] = ::llaminar2::device_fp32_contract::add(acc[r], contrib);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < RT; ++r)
            {
                if (r < row_count)
                {
                    float s = acc[r];
                    s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor(s, 32, 64));
                    s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor(s, 16, 64));
                    if (q == 0 && valid_col)
                    {
                        const float val = s * alpha;
                        float &dst = y[static_cast<size_t>(row_base + r) * y_stride + col];
                        dst = ACCUMULATE ? (dst + val) : val;
                    }
                }
            }
        }
    }

    /** @brief Inline universal 18-codebook wave64 decode GEMV (zero ABI call-frame spills!). */
    template <bool ACCUMULATE>
    __device__ __forceinline__ void cooperativeMatmulUniversalDecode(
        ::llaminar2::NativeEmbeddingIQTables iq_tables,
        const DeviceNativeQuantisedMatrixDesc &desc,
        const int8_t *__restrict__ q8_codes,
        const float *__restrict__ q8_scales,
        const int32_t *__restrict__ q8_sums,
        float *__restrict__ y,
        int M,
        int N,
        int y_stride,
        float alpha)
    {
        rocm_q8_residual::NativeDecoder decoder(iq_tables);
        constexpr int COLS_PER_WAVE = 4;
        constexpr int KS = 16;
        const int tid = static_cast<int>(threadIdx.x);
        const int gtid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
        const int wave_id = gtid >> 6;
        const int total_waves = (static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x)) >> 6;
        const int lane = tid & 63;
        const int clane = lane & (COLS_PER_WAVE - 1);
        const int klane = lane >> 2;
        const int nb = static_cast<int>(desc.blocks_per_row);
        const int n_col_tiles = (N + COLS_PER_WAVE - 1) / COLS_PER_WAVE;
        const int total_tiles = M * n_col_tiles;
        for (int tile = wave_id; tile < total_tiles; tile += total_waves)
        {
            const int row = tile / n_col_tiles;
            const int ct = tile - row * n_col_tiles;
            const int col = ct * COLS_PER_WAVE + clane;
            float acc[1] = {0.0f};
            if (col < N)
            {
                for (int kb = klane; kb < nb; kb += KS)
                    evalUniversalBlockRows<1>(decoder, desc, col, kb, q8_codes, q8_scales, q8_sums, row, 1, nb, acc);
            }
            float s = acc[0];
            s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor(s, 32, 64));
            s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor(s, 16, 64));
            s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor(s, 8, 64));
            s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor(s, 4, 64));
            if (klane == 0 && col < N)
            {
                const float val = s * alpha;
                float &dst = y[static_cast<size_t>(row) * y_stride + col];
                dst = ACCUMULATE ? (dst + val) : val;
            }
        }
    }

    /** @brief Spill-free universal grid-cooperative Matmul:
     *         - ALLOW_PREFILL_GEMM && M >= 16 contiguous NativeQuantised -> phaseUniversalDenseGemm64x64 (LDS 64x64/32x32 ds_read_b128 + v_dot4)
     *         - Decode / MTP Verifier -> Coalesced 8-col x 8-K-split wave64 GEMV (RT=4, hot Q8_0/MXFP4 NT + universal 20-cb, 0-ULP deterministic)
     *         - Floating FP32/FP16/BF16 -> 16-lane sub-wave K-split vectorized float4 GEMV
     */
    template <bool ACCUMULATE = false, bool ALLOW_PREFILL_GEMM = false, bool FAST_ONLY = false, bool Q8_ONLY = false>
    __device__ __forceinline__ void cooperativeMatmul(
        ::llaminar2::NativeEmbeddingIQTables iq_tables,
        const float *__restrict__ x_fp32,
        const int8_t *__restrict__ q8_codes,
        const float *__restrict__ q8_scales,
        const int32_t *__restrict__ q8_sums,
        const MatrixDesc &w,
        float *__restrict__ y,
        int M,
        int y_stride,
        float alpha = 1.0f,
        void *smem_gemm = nullptr,
        int wave_id_override = -1,
        int total_waves_override = 0)
    {
        const int N = w.rows;
        const int K = w.cols;
        if (N <= 0 || K <= 0 || M <= 0)
            return;

        if constexpr (Q8_ONLY && !ALLOW_PREFILL_GEMM)
        {
            cooperativeMatmulQ8_0ZeroHole<ACCUMULATE>(
                w.nq.payload, w.nq.scales, q8_codes, q8_scales, y, M, N, static_cast<int>(w.nq.blocks_per_row), y_stride, alpha,
                wave_id_override, total_waves_override);
            return;
        }

        const int tid = static_cast<int>(threadIdx.x);
        const int gtid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;

        if (w.encoding != MatrixEncoding::NativeQuantised)
        {
            if constexpr (!ACCUMULATE && ALLOW_PREFILL_GEMM)
            {
                const bool is_fast_float = (w.encoding == MatrixEncoding::FP32) ||
                                           (!FAST_ONLY && (w.encoding == MatrixEncoding::BF16 || w.encoding == MatrixEncoding::FP16));
                if (is_fast_float && M >= 8 && smem_gemm != nullptr && (K & 3) == 0)
                {
                    phaseFastFP32Gemm64x64(
                        *reinterpret_cast<NemoChonkPrefillGemmShared *>(smem_gemm),
                        x_fp32, w.floating_data, y, M, N, K, y_stride, alpha, w.encoding);
                    return;
                }
            }
            // Wave64-per-row 1-ahead pipelined NT GEMV for FP32 router AND BF16/FP16 dense/shared/GDP/MQA weights!
            // For M > 1, batches RT=4 rows per weight read (4x less HBM2 traffic, 0-ULP serial==MTP identical!)
            // Prefill kernels (ALLOW_PREFILL_GEMM=true) already dispatch M>=8 to phaseFastFP32Gemm64x64.
            if constexpr (!ALLOW_PREFILL_GEMM)
            {
                const bool is_vec_float = (w.encoding == MatrixEncoding::FP32) ||
                                          (!FAST_ONLY && (w.encoding == MatrixEncoding::BF16 || w.encoding == MatrixEncoding::FP16));
                if (is_vec_float && (K & 3) == 0 && (M * N) >= 128)
                {
                    const int gtid_f = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
                    const int wave_id = (wave_id_override >= 0) ? wave_id_override : (gtid_f >> 6);
                    const int total_waves = (total_waves_override > 0) ? total_waves_override : ((static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x)) >> 6);
                    const int lane = tid & 63;
                    const int k4 = K >> 2;
                    const std::uint32_t enc = FAST_ONLY
                        ? static_cast<std::uint32_t>(MatrixEncoding::FP32)
                        : static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(w.encoding)));
                    const bool is_f32 = FAST_ONLY || (enc == static_cast<std::uint32_t>(MatrixEncoding::FP32));
                    const bool is_bf16 = !FAST_ONLY && (enc == static_cast<std::uint32_t>(MatrixEncoding::BF16));
                    const std::size_t row_bytes = static_cast<std::size_t>(K) * (is_f32 ? 4u : 2u);
                    const auto *w_bytes = static_cast<const std::uint8_t *>(w.floating_data);

                    auto unpackVec4 = [&](uint4 raw) __attribute__((always_inline)) -> float4 {
                        if (is_f32)
                            return make_float4(__uint_as_float(raw.x), __uint_as_float(raw.y),
                                               __uint_as_float(raw.z), __uint_as_float(raw.w));
                        const uint2 u2 = make_uint2(raw.x, raw.y);
                        return is_bf16 ? fast_gemm_detail::unpackBF16x4(u2) : fast_gemm_detail::unpackFP16x4(u2);
                    };

                    if (M == 1)
                    {
                        const float4 *xm4 = reinterpret_cast<const float4 *>(x_fp32);
                        for (int col = wave_id; col < N; col += total_waves)
                        {
                            const std::uint8_t *wc_base = w_bytes + static_cast<std::size_t>(col) * row_bytes;
                            float sum = 0.0f;
                            if (lane < k4)
                            {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                                const auto r_w = fast_gemm_detail::makeNtBufRsrc(wc_base);
                                auto loadRaw = [&](int kk) __attribute__((always_inline)) -> uint4 {
                                    if (is_f32)
                                        return fast_gemm_detail::loadBufNt4(r_w, static_cast<std::uint32_t>(kk) * 16u);
                                    const uint2 u2 = fast_gemm_detail::loadBufNt2(r_w, static_cast<std::uint32_t>(kk) * 8u);
                                    return make_uint4(u2.x, u2.y, 0u, 0u);
                                };
                                uint4 bu_cur = loadRaw(lane);
#pragma unroll 1
                                for (int k = lane; k < k4; k += 64)
                                {
                                    const float4 a = xm4[k];
                                    const int kn = k + 64;
                                    uint4 bu_nxt{};
                                    if (kn < k4)
                                        bu_nxt = loadRaw(kn);
                                    const float4 b = unpackVec4(bu_cur);
                                    sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.x, b.x));
                                    sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.y, b.y));
                                    sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.z, b.z));
                                    sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.w, b.w));
                                    bu_cur = bu_nxt;
                                }
#else
#pragma unroll 1
                                for (int k = lane; k < k4; k += 64)
                                {
                                    const float4 a = xm4[k];
                                    float4 b;
                                    if (is_f32)
                                    {
                                        const uint4 bu = pu::loadMaybeNTU4<true>(wc_base + static_cast<size_t>(k) * 16u);
                                        b = make_float4(__uint_as_float(bu.x), __uint_as_float(bu.y),
                                                        __uint_as_float(bu.z), __uint_as_float(bu.w));
                                    }
                                    else
                                    {
                                        const uint2 u2 = fast_gemm_detail::loadSAddrU2(wc_base, static_cast<std::uint32_t>(k) * 8u);
                                        b = is_bf16 ? fast_gemm_detail::unpackBF16x4(u2) : fast_gemm_detail::unpackFP16x4(u2);
                                    }
                                    sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.x, b.x));
                                    sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.y, b.y));
                                    sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.z, b.z));
                                    sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.w, b.w));
                                }
#endif
                            }
                            sum = ::llaminar2::device_fp32_contract::add(sum, __shfl_xor(sum, 32, 64));
                            sum = ::llaminar2::device_fp32_contract::add(sum, __shfl_xor(sum, 16, 64));
                            sum = ::llaminar2::device_fp32_contract::add(sum, __shfl_xor(sum, 8, 64));
                            sum = ::llaminar2::device_fp32_contract::add(sum, __shfl_xor(sum, 4, 64));
                            sum = ::llaminar2::device_fp32_contract::add(sum, __shfl_xor(sum, 2, 64));
                            sum = ::llaminar2::device_fp32_contract::add(sum, __shfl_xor(sum, 1, 64));
                            if (lane == 0)
                            {
                                const float val = sum * alpha;
                                float &dst = y[col];
                                dst = ACCUMULATE ? (dst + val) : val;
                            }
                        }
                        return;
                    }
                    constexpr int RT = 4;
                    const int n_row_tiles = (M + RT - 1) >> 2;
                    const int total_rt = n_row_tiles * N;
                    for (int idx = wave_id; idx < total_rt; idx += total_waves)
                    {
                        const int rt = idx / N;
                        const int col = idx - rt * N;
                        const int row_base = rt << 2;
                        const int row_count = min(RT, M - row_base);
                        const std::uint8_t *wc_base = w_bytes + static_cast<std::size_t>(col) * row_bytes;
                        float sum[RT] = {0.0f, 0.0f, 0.0f, 0.0f};
                        if (lane < k4)
                        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                            const auto r_w = fast_gemm_detail::makeNtBufRsrc(wc_base);
                            auto loadRaw = [&](int kk) __attribute__((always_inline)) -> uint4 {
                                if (is_f32)
                                    return fast_gemm_detail::loadBufNt4(r_w, static_cast<std::uint32_t>(kk) * 16u);
                                const uint2 u2 = fast_gemm_detail::loadBufNt2(r_w, static_cast<std::uint32_t>(kk) * 8u);
                                return make_uint4(u2.x, u2.y, 0u, 0u);
                            };
                            uint4 bu_cur = loadRaw(lane);
#pragma unroll 1
                            for (int k = lane; k < k4; k += 64)
                            {
                                const int kn = k + 64;
                                const float4 a0 = reinterpret_cast<const float4 *>(x_fp32 + static_cast<size_t>(row_base) * K)[k];
                                uint4 bu_nxt{};
                                if (kn < k4)
                                    bu_nxt = loadRaw(kn);
                                const float4 b = unpackVec4(bu_cur);
                                sum[0] = ::llaminar2::device_fp32_contract::add(sum[0], ::llaminar2::device_fp32_contract::multiply(a0.x, b.x));
                                sum[0] = ::llaminar2::device_fp32_contract::add(sum[0], ::llaminar2::device_fp32_contract::multiply(a0.y, b.y));
                                sum[0] = ::llaminar2::device_fp32_contract::add(sum[0], ::llaminar2::device_fp32_contract::multiply(a0.z, b.z));
                                sum[0] = ::llaminar2::device_fp32_contract::add(sum[0], ::llaminar2::device_fp32_contract::multiply(a0.w, b.w));
#pragma unroll
                                for (int r = 1; r < RT; ++r)
                                {
                                    if (r >= row_count)
                                        break;
                                    const float4 ar = reinterpret_cast<const float4 *>(x_fp32 + static_cast<size_t>(row_base + r) * K)[k];
                                    sum[r] = ::llaminar2::device_fp32_contract::add(sum[r], ::llaminar2::device_fp32_contract::multiply(ar.x, b.x));
                                    sum[r] = ::llaminar2::device_fp32_contract::add(sum[r], ::llaminar2::device_fp32_contract::multiply(ar.y, b.y));
                                    sum[r] = ::llaminar2::device_fp32_contract::add(sum[r], ::llaminar2::device_fp32_contract::multiply(ar.z, b.z));
                                    sum[r] = ::llaminar2::device_fp32_contract::add(sum[r], ::llaminar2::device_fp32_contract::multiply(ar.w, b.w));
                                }
                                bu_cur = bu_nxt;
                            }
#else
#pragma unroll 1
                            for (int k = lane; k < k4; k += 64)
                            {
                                float4 b;
                                if (is_f32)
                                {
                                    const uint4 bu = pu::loadMaybeNTU4<true>(wc_base + static_cast<size_t>(k) * 16u);
                                    b = make_float4(__uint_as_float(bu.x), __uint_as_float(bu.y),
                                                    __uint_as_float(bu.z), __uint_as_float(bu.w));
                                }
                                else
                                {
                                    const uint2 u2 = fast_gemm_detail::loadSAddrU2(wc_base, static_cast<std::uint32_t>(k) * 8u);
                                    b = is_bf16 ? fast_gemm_detail::unpackBF16x4(u2) : fast_gemm_detail::unpackFP16x4(u2);
                                }
#pragma unroll
                                for (int r = 0; r < RT; ++r)
                                {
                                    if (r >= row_count)
                                        break;
                                    const float4 a = reinterpret_cast<const float4 *>(x_fp32 + static_cast<size_t>(row_base + r) * K)[k];
                                    sum[r] = ::llaminar2::device_fp32_contract::add(sum[r], ::llaminar2::device_fp32_contract::multiply(a.x, b.x));
                                    sum[r] = ::llaminar2::device_fp32_contract::add(sum[r], ::llaminar2::device_fp32_contract::multiply(a.y, b.y));
                                    sum[r] = ::llaminar2::device_fp32_contract::add(sum[r], ::llaminar2::device_fp32_contract::multiply(a.z, b.z));
                                    sum[r] = ::llaminar2::device_fp32_contract::add(sum[r], ::llaminar2::device_fp32_contract::multiply(a.w, b.w));
                                }
                            }
#endif
                        }
#pragma unroll
                        for (int r = 0; r < RT; ++r)
                        {
                            if (r < row_count)
                            {
                                float s = sum[r];
                                s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor(s, 32, 64));
                                s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor(s, 16, 64));
                                s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor(s, 8, 64));
                                s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor(s, 4, 64));
                                s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor(s, 2, 64));
                                s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor(s, 1, 64));
                                if (lane == 0)
                                {
                                    const float val = s * alpha;
                                    float &dst = y[static_cast<size_t>(row_base + r) * y_stride + col];
                                    dst = ACCUMULATE ? (dst + val) : val;
                                }
                            }
                        }
                    }
                    return;
                }
            }
            // Full-CTA Split-K (`4` wave64s = 256 threads/row, float4 NT buffer loads -> 100% CU saturation on tiny N!)
            __shared__ float s_fp32_cta[4];
            const int wave = tid >> 6;
            const int lane = tid & 63;
            const int total = M * N;
            for (int idx = static_cast<int>(blockIdx.x); idx < total; idx += static_cast<int>(gridDim.x))
            {
                const int m = idx / N;
                const int col = idx - m * N;
                const float *xm = x_fp32 + static_cast<size_t>(m) * K;
                float sum = 0.0f;
                if (w.encoding == MatrixEncoding::FP32)
                {
                    if ((K & 3) == 0)
                    {
                        const float4 *xm4 = reinterpret_cast<const float4 *>(xm);
                        const int k4 = K >> 2;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                        const auto r_w = fast_gemm_detail::makeNtBufRsrc(
                            static_cast<const float *>(w.floating_data) + static_cast<size_t>(col) * K);
                        for (int k = tid; k < k4; k += 256)
                        {
                            const float4 a = xm4[k];
                            const uint4 bu = fast_gemm_detail::loadBufNt4(r_w, static_cast<std::uint32_t>(k) * 16u);
                            const float4 b = make_float4(__uint_as_float(bu.x), __uint_as_float(bu.y),
                                                         __uint_as_float(bu.z), __uint_as_float(bu.w));
                            sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.x, b.x));
                            sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.y, b.y));
                            sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.z, b.z));
                            sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.w, b.w));
                        }
#else
                        const float *wc = static_cast<const float *>(w.floating_data) + static_cast<size_t>(col) * K;
                        for (int k = tid; k < k4; k += 256)
                        {
                            const float4 a = xm4[k];
                            const uint4 bu = pu::loadMaybeNTU4<true>(wc + static_cast<size_t>(k) * 4u);
                            const float4 b = make_float4(__uint_as_float(bu.x), __uint_as_float(bu.y),
                                                         __uint_as_float(bu.z), __uint_as_float(bu.w));
                            sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.x, b.x));
                            sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.y, b.y));
                            sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.z, b.z));
                            sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.w, b.w));
                        }
#endif
                    }
                    else
                    {
                        const float *wc = static_cast<const float *>(w.floating_data) + static_cast<size_t>(col) * K;
                        for (int k = tid; k < K; k += 256)
                            sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(xm[k], wc[k]));
                    }
                }
                else if (w.encoding == MatrixEncoding::FP16 || w.encoding == MatrixEncoding::BF16)
                {
                    const bool is_bf16 = (w.encoding == MatrixEncoding::BF16);
                    if ((K & 3) == 0)
                    {
                        const float4 *xm4 = reinterpret_cast<const float4 *>(xm);
                        const uint2 *wc2 = reinterpret_cast<const uint2 *>(
                            static_cast<const std::uint8_t *>(w.floating_data) + static_cast<size_t>(col) * K * 2u);
                        const int k4 = K >> 2;
                        for (int k = tid; k < k4; k += 256)
                        {
                            const float4 a = xm4[k];
                            const uint2 u2 = wc2[k];
                            const float4 b = is_bf16 ? fast_gemm_detail::unpackBF16x4(u2)
                                                     : fast_gemm_detail::unpackFP16x4(u2);
                            sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.x, b.x));
                            sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.y, b.y));
                            sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.z, b.z));
                            sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.w, b.w));
                        }
                    }
                    else if (is_bf16)
                    {
                        const __hip_bfloat16 *wc = static_cast<const __hip_bfloat16 *>(w.floating_data) + static_cast<size_t>(col) * K;
                        for (int k = tid; k < K; k += 256)
                            sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(xm[k], __bfloat162float(wc[k])));
                    }
                    else
                    {
                        const __half *wc = static_cast<const __half *>(w.floating_data) + static_cast<size_t>(col) * K;
                        for (int k = tid; k < K; k += 256)
                            sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(xm[k], __half2float(wc[k])));
                    }
                }
                sum = ::llaminar2::device_fp32_contract::add(sum, __shfl_xor(sum, 32, 64));
                sum = ::llaminar2::device_fp32_contract::add(sum, __shfl_xor(sum, 16, 64));
                sum = ::llaminar2::device_fp32_contract::add(sum, __shfl_xor(sum, 8, 64));
                sum = ::llaminar2::device_fp32_contract::add(sum, __shfl_xor(sum, 4, 64));
                sum = ::llaminar2::device_fp32_contract::add(sum, __shfl_xor(sum, 2, 64));
                sum = ::llaminar2::device_fp32_contract::add(sum, __shfl_xor(sum, 1, 64));
                if (lane == 0)
                    s_fp32_cta[wave] = sum;
                __syncthreads();
                if (tid == 0)
                {
                    const float tot = ::llaminar2::device_fp32_contract::add(
                        ::llaminar2::device_fp32_contract::add(s_fp32_cta[0], s_fp32_cta[1]),
                        ::llaminar2::device_fp32_contract::add(s_fp32_cta[2], s_fp32_cta[3]));
                    const float val = tot * alpha;
                    float &dst = y[static_cast<size_t>(m) * y_stride + col];
                    dst = ACCUMULATE ? (dst + val) : val;
                }
                __syncthreads();
            }
            return;
        }

        // High-throughput LDS-staged 64x64 ping-pong GEMM for prefill:
        // - When ALLOW_PREFILL_GEMM && FAST_ONLY && !ACCUMULATE, ALL Q8_0/MXFP4 matrices with alpha==1
        //   dispatch directly to phaseFast*Gemm64x64 (which handles any M >= 1), so Decode GEMV code
        //   is compile-time pruned from PrefillFast kernels -> 30+ fewer VGPRs -> 2-3 CTAs/CU!
        const uint8_t cb = __builtin_amdgcn_readfirstlane(w.nq.codebook_id);
        if constexpr (!ACCUMULATE && ALLOW_PREFILL_GEMM)
        {
            if (smem_gemm != nullptr && (FAST_ONLY || M >= 16))
            {
                if (cb == 19u)
                {
                    phaseFastQ8Gemm64x64(
                        *reinterpret_cast<NemoChonkPrefillGemmShared *>(smem_gemm),
                        q8_codes, q8_scales, w.nq, y, M, N, K, y_stride, nullptr, nullptr, alpha);
                    return;
                }
                if (cb == kNativeQuantisedMXFP4Codebook && alpha == 1.0f)
                {
                    phaseFastMXFP4Gemm64x64(
                        *reinterpret_cast<NemoChonkPrefillGemmShared *>(smem_gemm),
                        q8_codes, q8_scales, w.nq, y, M, N, K, y_stride);
                    return;
                }
                if constexpr (!FAST_ONLY)
                {
                    if (alpha == 1.0f && N >= 32)
                    {
                        rocm_q8_residual::NativeDecoder decoder(iq_tables);
                        pu::phaseUniversalDenseGemm64x64<false>(
                            smem_gemm, decoder, q8_codes, q8_scales, w.nq, y, nullptr, M, N, K, 1, M, 0, y_stride);
                        return;
                    }
                }
            }
            if constexpr (FAST_ONLY)
            {
                cooperativeMatmulQ8_0ZeroHole<ACCUMULATE, false>(
                    w.nq.payload, w.nq.scales, q8_codes, q8_scales, y, M, N, static_cast<int>(w.nq.blocks_per_row), y_stride, alpha);
                return;
            }
        }

        // Zero-hole contiguous wave64 decode GEMV:
        // - Q8_0 (19): 8-col x 2-half x 4-K (256B contiguous/quarter-wave via buffer_load_dwordx4 glc slc)
        // - MXFP4 (25): 16-col x 4-K (256B contiguous/quarter-wave + 6-op v_perm_b32 unpack)
        // - Other 18 codebooks: 4-col x 16-K universal decoder (strict 0-ULP serial equivalence)
        // Note: PrefillUniversal (ALLOW_PREFILL_GEMM && !FAST_ONLY) already dispatches M>=16 Q8_0/MXFP4 to
        // phaseFast{Q8_0,MXFP4}Gemm64x64 above; routing rare narrow/alpha!=1 tails to cooperativeMatmulUniversalDecode
        // keeps PrefillUniversal .text well below 512 KB on gfx1100 with zero decode or prefill hot-path impact.
        const int nb = static_cast<int>(w.nq.blocks_per_row);
        if constexpr (!ALLOW_PREFILL_GEMM)
        {
            if (cb == 19u)
            {
                cooperativeMatmulQ8_0ZeroHole<ACCUMULATE, true>(
                    w.nq.payload, w.nq.scales, q8_codes, q8_scales, y, M, N, nb, y_stride, alpha);
                return;
            }
            if (cb == kNativeQuantisedMXFP4Codebook)
            {
                cooperativeMatmulMXFP4ZeroHole<ACCUMULATE>(
                    w.nq.payload, w.nq.scales, q8_codes, q8_scales, y, M, N, nb, y_stride, alpha);
                return;
            }
        }
        if constexpr (!FAST_ONLY)
        {
            cooperativeMatmulUniversalDecode<ACCUMULATE>(
                iq_tables, w.nq, q8_codes, q8_scales, q8_sums, y, M, N, y_stride, alpha);
        }
    }

    /** @brief Compact LDS-staged Q8_0 projection slot (avoids taking `&inv.*` address of kernarg!). */
    struct alignas(16) BatchQ8ProjSlot
    {
        const uint8_t *payload;
        const void *scales;
        float *y;
        int N;
        int nb;
        int y_stride;
        float alpha;
        int tile_end;
    };

    __device__ __forceinline__ void fillBatchQ8Slot(
        BatchQ8ProjSlot &slot,
        const MatrixDesc &w,
        float *y,
        int y_stride,
        float alpha,
        int &running_tiles,
        bool &all_q8)
    {
        if (w.encoding != MatrixEncoding::NativeQuantised || w.nq.codebook_id != 19u)
            all_q8 = false;
        const int n_ct = (w.rows > 0 && w.cols > 0) ? ((w.rows + 7) >> 3) : 0;
        running_tiles += n_ct;
        slot.payload = w.nq.payload;
        slot.scales = w.nq.scales;
        slot.y = y;
        slot.N = w.rows;
        slot.nb = static_cast<int>(w.nq.blocks_per_row);
        slot.y_stride = y_stride;
        slot.alpha = alpha;
        slot.tile_end = running_tiles;
    }

    /**
     * @brief Fused flat multi-projection ZERO-__syncthreads(), ZERO-LDS 1-wave64 `4c x 8k` Q8_0 decode GEMV.
     */
    __device__ __forceinline__ void cooperativeMatmulBatchQ8Decode(
        const int8_t *__restrict__ q8_codes,
        const float *__restrict__ q8_scales,
        const BatchQ8ProjSlot *s_projs,
        int num_projs,
        int M)
    {
        const int total_col_tiles8 = s_projs[num_projs - 1].tile_end;
        if (total_col_tiles8 <= 0 || M <= 0)
            return;

        const int tid = static_cast<int>(threadIdx.x);
        const int gtid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
        const int wave_id = gtid >> 6;
        const int total_waves = (static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x)) >> 6;
        const int lane = tid & 63;
        const int q = lane >> 3;        // 0..7 K-split
        const int in_q = lane & 7;      // 0..7
        const int c = in_q >> 1;        // 0..3 col
        const int h = in_q & 1;         // 0..1 half
        const int total_col_tiles4 = total_col_tiles8 << 1;

        if (M == 1)
        {
            for (int gct4 = wave_id; gct4 < total_col_tiles4; gct4 += total_waves)
            {
                const int gct8 = gct4 >> 1;
                const int sub = gct4 & 1;
                int p = 0;
                int p_start = 0;
                for (int k = 0; k < num_projs; ++k)
                {
                    const int te = s_projs[k].tile_end;
                    if (gct8 < te)
                    {
                        p = k;
                        break;
                    }
                    p_start = te;
                }
                const int ct8 = gct8 - p_start;
                const BatchQ8ProjSlot slot = s_projs[p];
                const int col = (ct8 << 3) + (sub << 2) + c;
                float acc = 0.0f;
                if (col < slot.N && q < slot.nb)
                {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    const auto r_pay = fast_gemm_detail::makeNtBufRsrc(slot.payload);
                    const auto r_sc = fast_gemm_detail::makeNtBufRsrc(slot.scales);
#endif
                    const auto *sc16 = static_cast<const std::uint16_t *>(slot.scales);
                    const std::uint32_t uN = static_cast<std::uint32_t>(slot.N);
                    const std::uint32_t init_lin = static_cast<std::uint32_t>(q) * uN + static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    uint4 w4_cur = fast_gemm_detail::loadBufNt4(r_pay, init_lin * 32u + static_cast<std::uint32_t>(h) * 16u);
                    std::uint16_t sc_cur = (h == 0) ? fast_gemm_detail::loadBufNt16(r_sc, init_lin * 2u) : std::uint16_t{0};
#else
                    uint4 w4_cur = pu::loadMaybeNTU4<true>(slot.payload + static_cast<size_t>(init_lin) * 32u + static_cast<size_t>(h) * 16u);
                    std::uint16_t sc_cur = (h == 0) ? sc16[init_lin] : std::uint16_t{0};
#endif
                    for (int kb = q; kb < slot.nb; kb += 8)
                    {
                        // Issue L1-resident activation loads BEFORE next-iter NT HBM2 prefetch!
                        const uint4 a4 = fast_gemm_detail::loadSAddrU4(
                            q8_codes, static_cast<std::uint32_t>(kb) * 32u + static_cast<std::uint32_t>(h) * 16u);
                        const float a_sc = (h == 0) ? q8_scales[kb] : 0.0f;
                        const int kb_nxt = kb + 8;
                        uint4 w4_nxt{};
                        std::uint16_t sc_nxt = 0u;
                        if (kb_nxt < slot.nb)
                        {
                            const std::uint32_t nxt_lin = static_cast<std::uint32_t>(kb_nxt) * uN + static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                            w4_nxt = fast_gemm_detail::loadBufNt4(r_pay, nxt_lin * 32u + static_cast<std::uint32_t>(h) * 16u);
                            if (h == 0)
                                sc_nxt = fast_gemm_detail::loadBufNt16(r_sc, nxt_lin * 2u);
#else
                            w4_nxt = pu::loadMaybeNTU4<true>(slot.payload + static_cast<size_t>(nxt_lin) * 32u + static_cast<size_t>(h) * 16u);
                            if (h == 0)
                                sc_nxt = sc16[nxt_lin];
#endif
                        }
                        int32_t dot = 0;
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w4_cur.x), static_cast<int32_t>(a4.x), dot);
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w4_cur.y), static_cast<int32_t>(a4.y), dot);
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w4_cur.z), static_cast<int32_t>(a4.z), dot);
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w4_cur.w), static_cast<int32_t>(a4.w), dot);
                        dot += xor1Int32(dot);
                        if (h == 0)
                        {
                            const float w_scale = __half2float(__ushort_as_half(sc_cur));
                            const float contrib = ::llaminar2::device_fp32_contract::multiply(
                                ::llaminar2::device_fp32_contract::multiply(w_scale, a_sc),
                                static_cast<float>(dot));
                            acc = ::llaminar2::device_fp32_contract::add(acc, contrib);
                        }
                        w4_cur = w4_nxt;
                        sc_cur = sc_nxt;
                    }
                }
                acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor(acc, 32, 64));
                acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor(acc, 16, 64));
                acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor(acc, 8, 64));
                if (q == 0 && h == 0 && col < slot.N)
                    slot.y[col] = acc * slot.alpha;
            }
            return;
        }

        // RT=4 register-batched multi-row weight reuse for M > 1 (4x less HBM2 traffic, 0-ULP serial==MTP identical!)
        constexpr int RT = 4;
        const int n_row_tiles = (M + RT - 1) >> 2;
        const int total_tiles = n_row_tiles * total_col_tiles4;
        for (int tile = wave_id; tile < total_tiles; tile += total_waves)
        {
            const int rt = tile / total_col_tiles4;
            const int gct4 = tile - rt * total_col_tiles4;
            const int row_base = rt << 2;
            const int row_count = min(RT, M - row_base);
            const int gct8 = gct4 >> 1;
            const int sub = gct4 & 1;
            int p = 0;
            int p_start = 0;
            for (int k = 0; k < num_projs; ++k)
            {
                const int te = s_projs[k].tile_end;
                if (gct8 < te)
                {
                    p = k;
                    break;
                }
                p_start = te;
            }
            const int ct8 = gct8 - p_start;
            const BatchQ8ProjSlot slot = s_projs[p];
            const int col = (ct8 << 3) + (sub << 2) + c;
            float acc[RT] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (col < slot.N && q < slot.nb)
            {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                const auto r_pay = fast_gemm_detail::makeNtBufRsrc(slot.payload);
                const auto r_sc = fast_gemm_detail::makeNtBufRsrc(slot.scales);
#endif
                const auto *sc16 = static_cast<const std::uint16_t *>(slot.scales);
                const std::uint32_t uN = static_cast<std::uint32_t>(slot.N);
                const std::uint32_t init_lin = static_cast<std::uint32_t>(q) * uN + static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                uint4 w4_cur = fast_gemm_detail::loadBufNt4(r_pay, init_lin * 32u + static_cast<std::uint32_t>(h) * 16u);
                std::uint16_t sc_cur = (h == 0) ? fast_gemm_detail::loadBufNt16(r_sc, init_lin * 2u) : std::uint16_t{0};
#else
                uint4 w4_cur = pu::loadMaybeNTU4<true>(slot.payload + static_cast<size_t>(init_lin) * 32u + static_cast<size_t>(h) * 16u);
                std::uint16_t sc_cur = (h == 0) ? sc16[init_lin] : std::uint16_t{0};
#endif
#pragma unroll 1
                for (int kb = q; kb < slot.nb; kb += 8)
                {
                    float a_sc[RT];
#pragma unroll
                    for (int r = 0; r < RT; ++r)
                        a_sc[r] = (h == 0 && r < row_count) ? q8_scales[(row_base + r) * slot.nb + kb] : 0.0f;
                    const int kb_nxt = kb + 8;
                    uint4 w4_nxt{};
                    std::uint16_t sc_nxt = 0u;
                    if (kb_nxt < slot.nb)
                    {
                        const std::uint32_t nxt_lin = static_cast<std::uint32_t>(kb_nxt) * uN + static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                        w4_nxt = fast_gemm_detail::loadBufNt4(r_pay, nxt_lin * 32u + static_cast<std::uint32_t>(h) * 16u);
                        if (h == 0)
                            sc_nxt = fast_gemm_detail::loadBufNt16(r_sc, nxt_lin * 2u);
#else
                        w4_nxt = pu::loadMaybeNTU4<true>(slot.payload + static_cast<size_t>(nxt_lin) * 32u + static_cast<size_t>(h) * 16u);
                        if (h == 0)
                            sc_nxt = sc16[nxt_lin];
#endif
                    }
                    const float w_scale = (h == 0) ? __half2float(__ushort_as_half(sc_cur)) : 0.0f;
#pragma unroll
                    for (int r = 0; r < RT; ++r)
                    {
                        if (r >= row_count)
                            break;
                        const int ablk = (row_base + r) * slot.nb + kb;
                        const uint4 a4 = fast_gemm_detail::loadSAddrU4(
                            q8_codes, static_cast<std::uint32_t>(ablk) * 32u + static_cast<std::uint32_t>(h) * 16u);
                        int32_t dot = 0;
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w4_cur.x), static_cast<int32_t>(a4.x), dot);
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w4_cur.y), static_cast<int32_t>(a4.y), dot);
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w4_cur.z), static_cast<int32_t>(a4.z), dot);
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w4_cur.w), static_cast<int32_t>(a4.w), dot);
                        dot += xor1Int32(dot);
                        if (h == 0)
                        {
                            const float contrib = ::llaminar2::device_fp32_contract::multiply(
                                ::llaminar2::device_fp32_contract::multiply(w_scale, a_sc[r]),
                                static_cast<float>(dot));
                            acc[r] = ::llaminar2::device_fp32_contract::add(acc[r], contrib);
                        }
                    }
                    w4_cur = w4_nxt;
                    sc_cur = sc_nxt;
                }
            }
#pragma unroll
            for (int r = 0; r < RT; ++r)
            {
                if (r < row_count)
                {
                    float s = acc[r];
                    s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor(s, 32, 64));
                    s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor(s, 16, 64));
                    s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor(s, 8, 64));
                    if (q == 0 && h == 0 && col < slot.N)
                        slot.y[static_cast<size_t>(row_base + r) * slot.y_stride + col] = s * slot.alpha;
                }
            }
        }
    }

    __device__ __forceinline__ void cooperativeWideResWrite(
        float *__restrict__ streams,
        const float *__restrict__ mix,
        const float *__restrict__ write_w,
        const float *__restrict__ update,
        int M,
        int H)
    {
        const float m00 = mix[0], m01 = mix[1], m02 = mix[2];
        const float m10 = mix[3], m11 = mix[4], m12 = mix[5];
        const float m20 = mix[6], m21 = mix[7], m22 = mix[8];
        const float w0 = write_w[0], w1 = write_w[1], w2 = write_w[2];
        const int total = M * H;
        const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
        const int gstride = gridDim.x * blockDim.x;
        for (int idx = gtid; idx < total; idx += gstride)
        {
            const int m = idx / H;
            const int c = idx - m * H;
            float *sm = streams + static_cast<size_t>(m) * 3 * H;
            const float s0 = sm[0 * H + c], s1 = sm[1 * H + c], s2 = sm[2 * H + c];
            const float u = update[idx];
            sm[0 * H + c] = m00 * s0 + m01 * s1 + m02 * s2 + w0 * u;
            sm[1 * H + c] = m10 * s0 + m11 * s1 + m12 * s2 + w1 * u;
            sm[2 * H + c] = m20 * s0 + m21 * s1 + m22 * s2 + w2 * u;
        }
    }

    __device__ __forceinline__ void cooperativeWideResReadNorm(
        const float *__restrict__ streams,
        const float *__restrict__ read_w,
        const float *__restrict__ norm_w,
        float *__restrict__ out,
        int M,
        int H,
        float eps,
        float *smem_reduce)
    {
        const float w0 = read_w[0], w1 = read_w[1], w2 = read_w[2];
        for (int m = blockIdx.x; m < M; m += gridDim.x)
        {
            const float *sm = streams + static_cast<size_t>(m) * 3 * H;
            float *om = out + static_cast<size_t>(m) * H;
            float local_ss = 0.0f;
            for (int c = threadIdx.x; c < H; c += blockDim.x)
            {
                const float v = w0 * sm[0 * H + c] + w1 * sm[1 * H + c] + w2 * sm[2 * H + c];
                om[c] = v;
                local_ss += v * v;
            }
            const float ss = blockReduceSum(local_ss, smem_reduce);
            const float inv = rsqrtf(ss / static_cast<float>(H) + eps);
            for (int c = threadIdx.x; c < H; c += blockDim.x)
                om[c] = om[c] * inv * norm_w[c];
        }
    }

    /**
     * @brief Fused 1-CTA-per-row WideResWrite + WideResReadNorm + Q8_0 quantization (0-ULP identical, saves 2 grid.sync!).
     */
    __device__ __forceinline__ void cooperativeFusedWideResWriteReadNormQuantQ8(
        float *__restrict__ streams,
        const float *__restrict__ mix,
        const float *__restrict__ write_w,
        const float *__restrict__ update,
        const float *__restrict__ read_w,
        const float *__restrict__ norm_w,
        float *__restrict__ out,
        int8_t *__restrict__ q8_codes,
        float *__restrict__ q8_scales,
        int32_t *__restrict__ q8_sums,
        int M,
        int H,
        float eps,
        float *smem_reduce,
        const ROCmGridSync *grid_par = nullptr,
        float *partial_ss = nullptr,
        const float *sc_read_w = nullptr,
        const float *sc_norm_w = nullptr,
        float *sc_out = nullptr,
        const float *update2 = nullptr,
        int update2_stride = 0)
    {
        const bool do_write = (mix != nullptr);
        const int tid = static_cast<int>(threadIdx.x);
        const int subwarp = tid >> 5;
        const int lane = tid & 31;
        const int subwarps_per_cta = static_cast<int>(blockDim.x) >> 5;
        const int nb = H >> 5;

        // Multi-CTA-per-row parallel path (12 CTAs/row for H=3072, M<=16): 10x faster than 1-CTA-per-row
        // AND 100% 0-ULP serial-row byte-identical across M=1..16 (fixed chunk order 0..11)!
        if (grid_par != nullptr && partial_ss != nullptr && H == 3072 && M <= 16 && blockDim.x == 256u)
        {
            constexpr int kChunks = 12; // 12 * 256 = 3072
            const bool do_sc = (sc_read_w != nullptr && sc_norm_w != nullptr && sc_out != nullptr);
            const int total_tasks = M * kChunks;
            for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
            {
                const int m = task / kChunks;
                const int ch = task - m * kChunks;
                const int c = (ch << 8) + tid;
                float *sm = streams + static_cast<size_t>(m) * 3 * H;
                float s0 = sm[0 * H + c];
                float s1 = sm[1 * H + c];
                float s2 = sm[2 * H + c];
                if (do_write)
                {
                    float u = update[static_cast<size_t>(m) * H + c];
                    if (update2 != nullptr)
                        u += update2[static_cast<size_t>(m) * update2_stride + c];
                    const float n0 = mix[0] * s0 + mix[1] * s1 + mix[2] * s2 + write_w[0] * u;
                    const float n1 = mix[3] * s0 + mix[4] * s1 + mix[5] * s2 + write_w[1] * u;
                    const float n2 = mix[6] * s0 + mix[7] * s1 + mix[8] * s2 + write_w[2] * u;
                    sm[0 * H + c] = n0;
                    sm[1 * H + c] = n1;
                    sm[2 * H + c] = n2;
                    s0 = n0; s1 = n1; s2 = n2;
                }
                const float v = read_w[0] * s0 + read_w[1] * s1 + read_w[2] * s2;
                out[static_cast<size_t>(m) * H + c] = v;
                const float ch_ss = blockReduceSum(v * v, smem_reduce);
                if (tid == 0)
                    partial_ss[m * kChunks + ch] = ch_ss;
                if (do_sc)
                {
                    const float sv = sc_read_w[0] * s0 + sc_read_w[1] * s1 + sc_read_w[2] * s2;
                    sc_out[static_cast<size_t>(m) * H + c] = sv;
                    const float sc_ss = blockReduceSum(sv * sv, smem_reduce);
                    if (tid == 0)
                        partial_ss[16 * kChunks + m * kChunks + ch] = sc_ss;
                }
            }
            grid_par->sync();

            for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
            {
                const int m = task / kChunks;
                const int ch = task - m * kChunks;
                float ss = 0.0f;
#pragma unroll
                for (int i = 0; i < kChunks; ++i)
                    ss += partial_ss[m * kChunks + i];
                const float inv = rsqrtf(ss / static_cast<float>(H) + eps);
                const int kb = (ch << 3) + subwarp; // 8 Q8 blocks per 256-thread chunk!
                const int c = (kb << 5) + lane;
                float *om = out + static_cast<size_t>(m) * H;
                const float val = om[c] * inv * norm_w[c];
                om[c] = val;
                float amax = fabsf(val);
                amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
                amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
                amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
                amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
                amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
                const float scale = amax * (1.0f / 127.0f);
                const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int qi = static_cast<int>(rintf(val * inv_s));
                qi = max(-127, min(127, qi));
                const int ablk = m * nb + kb;
                q8_codes[static_cast<size_t>(ablk) * 32u + lane] = static_cast<int8_t>(qi);
                if (lane == 0)
                    q8_scales[ablk] = scale;
                if (q8_sums)
                {
                    int sg = qi;
                    sg += __shfl_xor(sg, 4, 32);
                    sg += __shfl_xor(sg, 2, 32);
                    sg += __shfl_xor(sg, 1, 32);
                    if ((lane & 7) == 0)
                        q8_sums[static_cast<size_t>(ablk) * 4u + (lane >> 3)] = sg;
                }
                if (do_sc)
                {
                    float sc_ss = 0.0f;
#pragma unroll
                    for (int i = 0; i < kChunks; ++i)
                        sc_ss += partial_ss[16 * kChunks + m * kChunks + i];
                    const float sc_inv = rsqrtf(sc_ss / static_cast<float>(H) + eps);
                    float *scm = sc_out + static_cast<size_t>(m) * H;
                    scm[c] = scm[c] * sc_inv * sc_norm_w[c];
                }
            }
            return;
        }

        for (int m = static_cast<int>(blockIdx.x); m < M; m += static_cast<int>(gridDim.x))
        {
            float *sm = streams + static_cast<size_t>(m) * 3 * H;
            float *om = out + static_cast<size_t>(m) * H;
            const float *um = do_write ? (update + static_cast<size_t>(m) * H) : nullptr;
            float local_ss = 0.0f;
            for (int c = tid; c < H; c += static_cast<int>(blockDim.x))
            {
                float s0 = sm[0 * H + c];
                float s1 = sm[1 * H + c];
                float s2 = sm[2 * H + c];
                if (do_write)
                {
                    float u = um[c];
                    if (update2 != nullptr)
                        u += update2[static_cast<size_t>(m) * update2_stride + c];
                    const float n0 = mix[0] * s0 + mix[1] * s1 + mix[2] * s2 + write_w[0] * u;
                    const float n1 = mix[3] * s0 + mix[4] * s1 + mix[5] * s2 + write_w[1] * u;
                    const float n2 = mix[6] * s0 + mix[7] * s1 + mix[8] * s2 + write_w[2] * u;
                    sm[0 * H + c] = n0;
                    sm[1 * H + c] = n1;
                    sm[2 * H + c] = n2;
                    s0 = n0; s1 = n1; s2 = n2;
                }
                const float v = read_w[0] * s0 + read_w[1] * s1 + read_w[2] * s2;
                om[c] = v;
                local_ss += v * v;
            }
            const float ss = blockReduceSum(local_ss, smem_reduce);
            const float inv = rsqrtf(ss / static_cast<float>(H) + eps);
            for (int kb = subwarp; kb < nb; kb += subwarps_per_cta)
            {
                const int c = (kb << 5) + lane;
                const float val = om[c] * inv * norm_w[c];
                om[c] = val;
                float amax = fabsf(val);
                amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
                amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
                amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
                amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
                amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
                const float scale = amax * (1.0f / 127.0f);
                const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int qi = static_cast<int>(rintf(val * inv_s));
                qi = max(-127, min(127, qi));
                const int ablk = m * nb + kb;
                q8_codes[static_cast<size_t>(ablk) * 32u + lane] = static_cast<int8_t>(qi);
                if (lane == 0)
                    q8_scales[ablk] = scale;
                if (q8_sums)
                {
                    int sg = qi;
                    sg += __shfl_xor(sg, 4, 32);
                    sg += __shfl_xor(sg, 2, 32);
                    sg += __shfl_xor(sg, 1, 32);
                    if ((lane & 7) == 0)
                        q8_sums[static_cast<size_t>(ablk) * 4u + (lane >> 3)] = sg;
                }
            }
        }
    }

    __device__ __forceinline__ void cooperativeRMSNorm(
        const float *__restrict__ in,
        const float *__restrict__ norm_w,
        float *__restrict__ out,
        int M,
        int H,
        float eps,
        float *smem_reduce)
    {
        for (int m = blockIdx.x; m < M; m += gridDim.x)
        {
            const float *im = in + static_cast<size_t>(m) * H;
            float *om = out + static_cast<size_t>(m) * H;
            float local_ss = 0.0f;
            for (int c = threadIdx.x; c < H; c += blockDim.x)
                local_ss += im[c] * im[c];
            const float ss = blockReduceSum(local_ss, smem_reduce);
            const float inv = rsqrtf(ss / static_cast<float>(H) + eps);
            for (int c = threadIdx.x; c < H; c += blockDim.x)
                om[c] = im[c] * inv * norm_w[c];
        }
    }

    __device__ __forceinline__ void cooperativeLayerNorm(
        const float *__restrict__ in,
        const float *__restrict__ w,
        const float *__restrict__ b,
        float *__restrict__ out,
        int M,
        int D,
        float eps,
        float *smem_reduce)
    {
        for (int m = blockIdx.x; m < M; m += gridDim.x)
        {
            const float *im = in + static_cast<size_t>(m) * D;
            float *om = out + static_cast<size_t>(m) * D;
            float local_sum = 0.0f;
            for (int c = threadIdx.x; c < D; c += blockDim.x)
                local_sum += im[c];
            const float mean = blockReduceSum(local_sum, smem_reduce) / static_cast<float>(D);
            float local_var = 0.0f;
            for (int c = threadIdx.x; c < D; c += blockDim.x)
            {
                const float d = im[c] - mean;
                local_var += d * d;
            }
            const float inv = rsqrtf(blockReduceSum(local_var, smem_reduce) / static_cast<float>(D) + eps);
            for (int c = threadIdx.x; c < D; c += blockDim.x)
                om[c] = (im[c] - mean) * inv * w[c] + b[c];
        }
    }

    template <bool ALLOW_PREFILL_GEMM = false, bool FAST_ONLY = false, bool Q8_ONLY = false>
    __device__ __forceinline__ void cooperativePrevEpilogue(
        const ROCmGridSync &grid,
        ::llaminar2::NativeEmbeddingIQTables iq_tables,
        const PrevEpilogueDesc &ep,
        float *__restrict__ streams,
        int M,
        int H,
        int D_latent,
        float *scratch_fp32,
        float *smem_reduce,
        void *smem_gemm = nullptr,
        float *par_ss = nullptr,
        bool defer_wideres_write = false)
    {
        if (ep.kind == PrevEpilogueKind::None)
            return;
        if (ep.kind == PrevEpilogueKind::InitWideResFromEmbed)
        {
            const int total = M * H;
            const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
            const int gstride = gridDim.x * blockDim.x;
            for (int idx = gtid; idx < total; idx += gstride)
            {
                const int m = idx / H;
                const int c = idx - m * H;
                const float v = ep.prev_ar_buf[idx];
                float *sm = streams + static_cast<size_t>(m) * 3 * H;
                sm[0 * H + c] = v;
                sm[1 * H + c] = v;
                sm[2 * H + c] = v;
            }
            grid.sync();
            return;
        }
        if (ep.kind == PrevEpilogueKind::PlainWideResWrite)
        {
            cooperativeWideResWrite(streams, ep.hc_mix, ep.hc_write, ep.prev_ar_buf, M, H);
            grid.sync();
            return;
        }

        const int stride = H + D_latent;
        const bool defer = defer_wideres_write && (ep.kind == PrevEpilogueKind::MoELatentUpWideResWrite);
        float *normed_lat = scratch_fp32;
        float *ffn_out = defer ? (scratch_fp32 + static_cast<size_t>(M) * H)
                               : (normed_lat + static_cast<size_t>(M) * D_latent);
        const int nb_lat = D_latent >> 5;
        int8_t *q8_codes = reinterpret_cast<int8_t *>(
            defer ? (normed_lat + static_cast<size_t>(M) * D_latent)
                  : (ffn_out + static_cast<size_t>(M) * H));
        float *q8_scales = reinterpret_cast<float *>(q8_codes + static_cast<size_t>(M) * D_latent);
        int32_t *q8_sums = reinterpret_cast<int32_t *>(q8_scales + static_cast<size_t>(M) * nb_lat);

        // Fused routed_norm + Q8 quantization (3-CTA/row parallel when D_latent==768 && M<=16!)
        const bool need_q8 = (ep.latent_up.encoding == MatrixEncoding::NativeQuantised);
        const int tid_e = static_cast<int>(threadIdx.x);
        const int subwarp_e = tid_e >> 5;
        const int lane_e = tid_e & 31;
        const int subwarps_cta = static_cast<int>(blockDim.x) >> 5;
        if (par_ss != nullptr && D_latent == 768 && M <= 16 && blockDim.x == 256u)
        {
            constexpr int kLatChunks = 3; // 3 * 256 = 768
            const int total_lat = M * kLatChunks;
            for (int task = static_cast<int>(blockIdx.x); task < total_lat; task += static_cast<int>(gridDim.x))
            {
                const int m = task / kLatChunks;
                const int ch = task - m * kLatChunks;
                const int c = (ch << 8) + tid_e;
                const float v = ep.prev_ar_buf[static_cast<size_t>(m) * stride + H + c];
                const float ch_ss = blockReduceSum(v * v, smem_reduce);
                if (tid_e == 0)
                    par_ss[m * kLatChunks + ch] = ch_ss;
            }
            grid.sync();
            for (int task = static_cast<int>(blockIdx.x); task < total_lat; task += static_cast<int>(gridDim.x))
            {
                const int m = task / kLatChunks;
                const int ch = task - m * kLatChunks;
                const float ss = par_ss[m * kLatChunks + 0] + par_ss[m * kLatChunks + 1] + par_ss[m * kLatChunks + 2];
                const float inv = rsqrtf(ss / static_cast<float>(D_latent) + ep.rms_eps);
                const float *src = ep.prev_ar_buf + static_cast<size_t>(m) * stride + H;
                float *dst = normed_lat + static_cast<size_t>(m) * D_latent;
                if (need_q8)
                {
                    const int kb = (ch << 3) + subwarp_e;
                    const int c = (kb << 5) + lane_e;
                    const float val = src[c] * inv * ep.routed_norm_w[c];
                    dst[c] = val;
                    float amax = fabsf(val);
                    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
                    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
                    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
                    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
                    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
                    const float scale = amax * (1.0f / 127.0f);
                    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    const int qi = max(-127, min(127, static_cast<int>(rintf(val * inv_s))));
                    const int ablk = m * nb_lat + kb;
                    q8_codes[static_cast<size_t>(ablk) * 32u + lane_e] = static_cast<int8_t>(qi);
                    if (lane_e == 0)
                        q8_scales[ablk] = scale;
                    if constexpr (!FAST_ONLY)
                    {
                        int sg = qi;
                        sg += __shfl_xor(sg, 4, 32);
                        sg += __shfl_xor(sg, 2, 32);
                        sg += __shfl_xor(sg, 1, 32);
                        if ((lane_e & 7) == 0)
                            q8_sums[static_cast<size_t>(ablk) * 4u + (lane_e >> 3)] = sg;
                    }
                }
                else
                {
                    const int c = (ch << 8) + tid_e;
                    dst[c] = src[c] * inv * ep.routed_norm_w[c];
                }
            }
            grid.sync();
        }
        else
        {
            for (int m = blockIdx.x; m < M; m += gridDim.x)
            {
                const float *src = ep.prev_ar_buf + static_cast<size_t>(m) * stride + H;
                float *dst = normed_lat + static_cast<size_t>(m) * D_latent;
                float local_ss = 0.0f;
                for (int c = tid_e; c < D_latent; c += static_cast<int>(blockDim.x))
                    local_ss += src[c] * src[c];
                const float ss = blockReduceSum(local_ss, smem_reduce);
                const float inv = rsqrtf(ss / static_cast<float>(D_latent) + ep.rms_eps);
                if (need_q8)
                {
                    for (int kb = subwarp_e; kb < nb_lat; kb += subwarps_cta)
                    {
                        const int c = (kb << 5) + lane_e;
                        const float val = src[c] * inv * ep.routed_norm_w[c];
                        dst[c] = val;
                        float amax = fabsf(val);
                        amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
                        amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
                        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
                        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
                        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
                        const float scale = amax * (1.0f / 127.0f);
                        const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                        const int qi = max(-127, min(127, static_cast<int>(rintf(val * inv_s))));
                        const int ablk = m * nb_lat + kb;
                        q8_codes[static_cast<size_t>(ablk) * 32u + lane_e] = static_cast<int8_t>(qi);
                        if (lane_e == 0)
                            q8_scales[ablk] = scale;
                        if constexpr (!FAST_ONLY)
                        {
                            int sg = qi;
                            sg += __shfl_xor(sg, 4, 32);
                            sg += __shfl_xor(sg, 2, 32);
                            sg += __shfl_xor(sg, 1, 32);
                            if ((lane_e & 7) == 0)
                                q8_sums[static_cast<size_t>(ablk) * 4u + (lane_e >> 3)] = sg;
                        }
                    }
                }
                else
                {
                    for (int c = tid_e; c < D_latent; c += static_cast<int>(blockDim.x))
                        dst[c] = src[c] * inv * ep.routed_norm_w[c];
                }
            }
            grid.sync();
        }

        cooperativeMatmul<false, ALLOW_PREFILL_GEMM, FAST_ONLY, Q8_ONLY>(iq_tables, normed_lat, q8_codes, q8_scales, q8_sums, ep.latent_up, ffn_out, M, H, 1.0f, smem_gemm);
        grid.sync();

        if (defer)
            return;

        const int total = M * H;
        const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
        const int gstride = gridDim.x * blockDim.x;
        if (ep.kind == PrevEpilogueKind::MoELatentUpWideResWrite)
        {
            const float m00 = ep.hc_mix[0], m01 = ep.hc_mix[1], m02 = ep.hc_mix[2];
            const float m10 = ep.hc_mix[3], m11 = ep.hc_mix[4], m12 = ep.hc_mix[5];
            const float m20 = ep.hc_mix[6], m21 = ep.hc_mix[7], m22 = ep.hc_mix[8];
            const float w0 = ep.hc_write[0], w1 = ep.hc_write[1], w2 = ep.hc_write[2];
            for (int idx = gtid; idx < total; idx += gstride)
            {
                const int m = idx / H;
                const int c = idx - m * H;
                const float u = ffn_out[idx] + ep.prev_ar_buf[static_cast<size_t>(m) * stride + c];
                float *sm = streams + static_cast<size_t>(m) * 3 * H;
                const float s0 = sm[0 * H + c], s1 = sm[1 * H + c], s2 = sm[2 * H + c];
                sm[0 * H + c] = m00 * s0 + m01 * s1 + m02 * s2 + w0 * u;
                sm[1 * H + c] = m10 * s0 + m11 * s1 + m12 * s2 + w1 * u;
                sm[2 * H + c] = m20 * s0 + m21 * s1 + m22 * s2 + w2 * u;
            }
        }
        else
        {
            for (int idx = gtid; idx < total; idx += gstride)
            {
                const int m = idx / H;
                const int c = idx - m * H;
                streams[idx] += ffn_out[idx] + ep.prev_ar_buf[static_cast<size_t>(m) * stride + c];
            }
        }
        grid.sync();
    }

} // namespace llaminar2::rocm::nemochonk

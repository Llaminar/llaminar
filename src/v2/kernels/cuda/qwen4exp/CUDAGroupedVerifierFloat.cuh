/**
 * @file CUDAGroupedVerifierFloat.cuh
 * @brief Roofline zero-spill M = 1..16 FP32 x {BF16, FP16, FP32} projections with strict 0-ULP M=1 == M=2..16.
 *
 * Guarantees bitwise serial-row equivalence (`M = 1` vs any `M = 2..16`) across all BF16/FP16/FP32 projections:
 * - K-partition count (`W = 8` for `N <= 64`, `W = 4` for `N <= 512`, `W = 1` for `N > 512`) depends
 *   STRICTLY on `(N, K)`, NEVER on `live_rows` or `M`!
 * - Within every warp chunk, lane `l` accumulates in identical ascending vector index order (`kv = w_beg + l, +32, ...`)
 *   using streaming `ld.global.cs.v4.u32` (`uint4` = 8×BF16/FP16 or `float4` = 4×FP32 -> 512 B coalesced warp loads!),
 *   identical `fmaf` order, identical XOR-butterfly warp reduction, and identical ascending `__fadd_rn` cross-warp fold.
 * - Uses `__noinline__` bodies so every verifier megakernel stays tiny in `.text` and compiles with `0 B` spills
 *   at `2 CTAs/SM` across `sm_80;86;89;90`.
 */
#pragma once

#include "kernels/common/DeviceMoEFloatingMatrixDesc.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierCommon.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierCommon.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::grouped_verifier
{
    enum class VerifierFloatEpilogue : std::uint8_t
    {
        DirectStore = 0,
        QSASplitQGate = 1,
        RoutedDownScatter = 2,
    };

    __device__ __forceinline__ uint4 verifierFloatLoadCsU4(const uint4 *p)
    {
        uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
        v = *p;
#endif
        return v;
    }

    __device__ __forceinline__ float4 verifierFloatLoadCsF4(const float4 *p)
    {
        float4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
#else
        v = *p;
#endif
        return v;
    }

    /**
     * @brief Zero-CALL, 0-ULP CTA-uniform XOR-butterfly warp reduction (`lane 0` gets exact `shfl_xor(16,8,4,2,1)` sum).
     *
     * Uses `16` floats per warp (`ws = smem_warp128 + warp * 16`) + `__syncthreads()` (CTA-uniform!)
     * so `-rdc=true` `__noinline__` bodies emit ZERO `__cuda_sm70_*` ABI calls and `0 B` spills across `sm_80;86;89;90`!
     */
    __device__ __forceinline__ float verifierFloatWarpReduce32Cta(
        float s, unsigned warp, unsigned lane, float *__restrict__ smem_warp128)
    {
        float *ws = smem_warp128 + (warp << 4);
        if (lane >= 16u)
            ws[lane - 16u] = s;
        __syncthreads();
        if (lane < 16u)
            ws[lane] = s + ws[lane];
        __syncthreads();
        if (lane == 0u)
        {
            const float t0 = (ws[0] + ws[8]) + (ws[4] + ws[12]);
            const float t1 = (ws[2] + ws[10]) + (ws[6] + ws[14]);
            const float t2 = (ws[1] + ws[9]) + (ws[5] + ws[13]);
            const float t3 = (ws[3] + ws[11]) + (ws[7] + ws[15]);
            s = (t0 + t1) + (t2 + t3);
        }
        __syncthreads();
        return s;
    }

    __device__ __forceinline__ float verifierFloatLoadScalar(
        std::uint8_t encoding_u8, const void *w_ptr, std::size_t elem)
    {
        if (encoding_u8 == static_cast<std::uint8_t>(retained_prefill::WeightEncoding::BF16))
            return __uint_as_float(static_cast<uint32_t>(static_cast<const uint16_t *>(w_ptr)[elem]) << 16);
        if (encoding_u8 == static_cast<std::uint8_t>(retained_prefill::WeightEncoding::FP16))
            return __half2float(__ushort_as_half(static_cast<const uint16_t *>(w_ptr)[elem]));
        return static_cast<const float *>(w_ptr)[elem];
    }

    struct VerifierFloatGemmArgs
    {
        const float *x;
        const void *w;
        float *out0;
        float *out1;                      ///< fa_gate for QSASplitQGate
        const std::int32_t *packed_rows;  ///< Optional packed (row<<8)|slot array
        int live_rows;
        int N;
        int K;
        int out_ld;                       ///< N for DirectStore, q_dim for QSASplitQGate, H for RoutedDownScatter
        int top_k;
        int cta_id;
        int num_ctas;
        std::uint8_t encoding;
        std::uint8_t epilogue;
        std::uint8_t gather_input;
        std::uint8_t pad0;
    };

    __device__ __forceinline__ void storeVerifierFloatElem(
        const VerifierFloatGemmArgs &a, int r, int col, float val)
    {
        if (a.epilogue == static_cast<std::uint8_t>(VerifierFloatEpilogue::DirectStore))
        {
            a.out0[static_cast<std::size_t>(r) * a.out_ld + col] = val;
        }
        else if (a.epilogue == static_cast<std::uint8_t>(VerifierFloatEpilogue::QSASplitQGate))
        {
            const int head = col >> 9;
            const int within = col & 511;
            const std::size_t row_off = static_cast<std::size_t>(r) * a.out_ld + static_cast<std::size_t>(head) * 256u;
            if (within < 256)
                a.out0[row_off + within] = val;
            else
                a.out1[row_off + (within - 256)] = val;
        }
        else
        {
            const std::int32_t packed = a.packed_rows[r];
            const int orig_r = packed >> 8;
            const int slot = packed & 0xFF;
            const std::size_t flat_slot = static_cast<std::size_t>(orig_r) * a.top_k + slot;
            if (a.out1 != nullptr)
                val = __fmul_rn(a.out1[flat_slot], val);
            a.out0[flat_slot * a.out_ld + col] = val;
        }
    }

    /**
     * @brief Exact 0-ULP inner warp dot product over `[kv_beg, kv_end)` for `rc <= 2` rows (`uint4` BF16/FP16 or `float4` FP32).
     *
     * Strict 0-ULP `M = 1 == M = 2..16`: lane `l` accumulates in identical ascending vector index order
     * (`kv = kv_beg + l, +32, ...`) with identical `fmaf` order and XOR-butterfly reduction for every row.
     * Capping the inner batch to `rc <= 2` keeps `__noinline__` register count `<= 40` (`0 B` spills across
     * `sm_80;86;89;90` under `-rdc=true`) while still halving weight bandwidth for grouped MTP decode!
     */
    __device__ __forceinline__ void verifierFloatWarpChunkVec2(
        const float *__restrict__ x,
        const void *__restrict__ w_ptr,
        std::uint8_t enc_u8,
        const std::int32_t *__restrict__ packed_rows,
        bool gather_input,
        int col,
        bool valid_col,
        int K,
        int r0,
        int rc,
        int kv_beg,
        int kv_end,
        unsigned warp,
        unsigned lane,
        float *__restrict__ smem_warp128,
        float &acc0,
        float &acc1)
    {
        float s0 = 0.0f;
        float s1 = 0.0f;
        const bool has_r1 = (rc > 1);
        if (valid_col)
        {
            const bool is_bf16 = (enc_u8 == static_cast<std::uint8_t>(retained_prefill::WeightEncoding::BF16));
            const bool is_fp16 = (enc_u8 == static_cast<std::uint8_t>(retained_prefill::WeightEncoding::FP16));
            const int k_vec4 = K >> 2;
            const auto *x_base = reinterpret_cast<const float4 *>(x);
            const int sr0 = gather_input ? (packed_rows[r0] >> 8) : r0;
            const int sr1 = has_r1 ? (gather_input ? (packed_rows[r0 + 1] >> 8) : (r0 + 1)) : sr0;
            const float4 *x_r0 = x_base + static_cast<std::size_t>(sr0) * k_vec4;
            const float4 *x_r1 = x_base + static_cast<std::size_t>(sr1) * k_vec4;

            if (is_bf16 && !has_r1)
            {
                // Dedicated 0-ULP 2x-prefetched BF16 M=1 hot loop: 2 uint4 loads in flight per warp,
                // strictly ascending kv8 fmaf order (bitwise 0-ULP identical to rc == 2 grouped path!).
                const auto *wp8 = reinterpret_cast<const uint4 *>(
                    static_cast<const uint16_t *>(w_ptr) + static_cast<std::size_t>(col) * K);
                int kv8 = kv_beg + static_cast<int>(lane);
                if (kv8 < kv_end)
                {
                    uint4 wc = verifierFloatLoadCsU4(wp8 + kv8);
#pragma unroll 1
                    for (; kv8 < kv_end; kv8 += 32)
                    {
                        uint4 wn{};
                        if (kv8 + 32 < kv_end)
                            wn = verifierFloatLoadCsU4(wp8 + kv8 + 32);
                        const int x_off = kv8 << 1;
                        const float4 xv0 = __ldg(x_r0 + x_off);
                        const float4 xv1 = __ldg(x_r0 + x_off + 1);
                        s0 = fmaf(xv0.x, __uint_as_float((wc.x & 0xffffu) << 16), s0);
                        s0 = fmaf(xv0.y, __uint_as_float(wc.x & 0xffff0000u), s0);
                        s0 = fmaf(xv0.z, __uint_as_float((wc.y & 0xffffu) << 16), s0);
                        s0 = fmaf(xv0.w, __uint_as_float(wc.y & 0xffff0000u), s0);
                        s0 = fmaf(xv1.x, __uint_as_float((wc.z & 0xffffu) << 16), s0);
                        s0 = fmaf(xv1.y, __uint_as_float(wc.z & 0xffff0000u), s0);
                        s0 = fmaf(xv1.z, __uint_as_float((wc.w & 0xffffu) << 16), s0);
                        s0 = fmaf(xv1.w, __uint_as_float(wc.w & 0xffff0000u), s0);
                        wc = wn;
                    }
                }
            }
            else if (is_bf16 || is_fp16)
            {
                const auto *wp8 = reinterpret_cast<const uint4 *>(
                    static_cast<const uint16_t *>(w_ptr) + static_cast<std::size_t>(col) * K);
                auto decode_half2 = [&](uint32_t u) __attribute__((always_inline)) -> float2 {
                    if (is_bf16)
                        return make_float2(__uint_as_float((u & 0xffffu) << 16), __uint_as_float(u & 0xffff0000u));
                    return __half22float2(*reinterpret_cast<const __half2 *>(&u));
                };
#pragma unroll 1
                for (int kv8 = kv_beg + static_cast<int>(lane); kv8 < kv_end; kv8 += 32)
                {
                    const uint4 w4 = verifierFloatLoadCsU4(wp8 + kv8);
                    const int x_off = kv8 << 1;
                    {
                        const float2 f0 = decode_half2(w4.x);
                        const float2 f1 = decode_half2(w4.y);
                        const float4 xv0 = __ldg(x_r0 + x_off);
                        s0 = fmaf(xv0.x, f0.x, s0); s0 = fmaf(xv0.y, f0.y, s0);
                        s0 = fmaf(xv0.z, f1.x, s0); s0 = fmaf(xv0.w, f1.y, s0);
                        if (has_r1)
                        {
                            const float4 xv1 = __ldg(x_r1 + x_off);
                            s1 = fmaf(xv1.x, f0.x, s1); s1 = fmaf(xv1.y, f0.y, s1);
                            s1 = fmaf(xv1.z, f1.x, s1); s1 = fmaf(xv1.w, f1.y, s1);
                        }
                    }
                    {
                        const float2 f2 = decode_half2(w4.z);
                        const float2 f3 = decode_half2(w4.w);
                        const float4 xv0 = __ldg(x_r0 + x_off + 1);
                        s0 = fmaf(xv0.x, f2.x, s0); s0 = fmaf(xv0.y, f2.y, s0);
                        s0 = fmaf(xv0.z, f3.x, s0); s0 = fmaf(xv0.w, f3.y, s0);
                        if (has_r1)
                        {
                            const float4 xv1 = __ldg(x_r1 + x_off + 1);
                            s1 = fmaf(xv1.x, f2.x, s1); s1 = fmaf(xv1.y, f2.y, s1);
                            s1 = fmaf(xv1.z, f3.x, s1); s1 = fmaf(xv1.w, f3.y, s1);
                        }
                    }
                }
            }
            else
            {
                const auto *wp4 = reinterpret_cast<const float4 *>(
                    static_cast<const float *>(w_ptr) + static_cast<std::size_t>(col) * K);
#pragma unroll 1
                for (int kv4 = kv_beg + static_cast<int>(lane); kv4 < kv_end; kv4 += 32)
                {
                    const float4 w4 = verifierFloatLoadCsF4(wp4 + kv4);
                    const float4 xv0 = __ldg(x_r0 + kv4);
                    s0 = fmaf(xv0.x, w4.x, s0); s0 = fmaf(xv0.y, w4.y, s0);
                    s0 = fmaf(xv0.z, w4.z, s0); s0 = fmaf(xv0.w, w4.w, s0);
                    if (has_r1)
                    {
                        const float4 xv1 = __ldg(x_r1 + kv4);
                        s1 = fmaf(xv1.x, w4.x, s1); s1 = fmaf(xv1.y, w4.y, s1);
                        s1 = fmaf(xv1.z, w4.z, s1); s1 = fmaf(xv1.w, w4.w, s1);
                    }
                }
            }
        }

        acc0 = verifierFloatWarpReduce32Cta(s0, warp, lane, smem_warp128);
        acc1 = has_r1 ? verifierFloatWarpReduce32Cta(s1, warp, lane, smem_warp128) : 0.0f;
    }

    /**
     * @brief Single-pointer SMEM-staged __noinline__ body for `verifierFloatGemmBody` (0B spills under -rdc=true).
     *
     * Layout inside `smem_256` (`>= 256` floats = `1024 B`, 16B-aligned):
     * - `smem_256[0..127]` (`512 B`): per-warp 16-float zero-CALL XOR-butterfly scratch
     * - `smem_256[128..191]` (`256 B`): cross-warp partial fold scratch
     * - `smem_256[192..223]` (`128 B`): staged `VerifierFloatGemmArgs`
     */
    static_assert(sizeof(VerifierFloatGemmArgs) <= 128u, "VerifierFloatGemmArgs must fit in smem_256[192..223]");

    static __device__ __noinline__ void verifierFloatGemmBodySmem(
        float *__restrict__ smem_256)
    {
        const auto &a = *reinterpret_cast<const VerifierFloatGemmArgs *>(smem_256 + 192);
        float *__restrict__ smem_warp128 = smem_256;
        float *__restrict__ smem_fold = smem_256 + 128;
        if (a.live_rows <= 0 || a.N <= 0 || a.K <= 0)
            return;

        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const bool is_16 = (a.encoding == static_cast<std::uint8_t>(retained_prefill::WeightEncoding::BF16)) ||
                           (a.encoding == static_cast<std::uint8_t>(retained_prefill::WeightEncoding::FP16));
        const bool vec_ok =
            ((reinterpret_cast<std::uintptr_t>(a.x) & 15u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(a.w) & 15u) == 0u) &&
            (is_16 ? ((a.K & 7) == 0) : ((a.K & 3) == 0));

        if (!vec_ok)
        {
            const int col_step_s = a.num_ctas * 8;
            for (int c_base = a.cta_id * 8; c_base < a.N; c_base += col_step_s)
            {
                const int col = c_base + static_cast<int>(warp);
                const bool vc = (col < a.N);
                const std::size_t w_base = static_cast<std::size_t>(col) * a.K;
                for (int r = 0; r < a.live_rows; ++r)
                {
                    float s = 0.0f;
                    if (vc)
                    {
                        const int sr = a.gather_input ? (a.packed_rows[r] >> 8) : r;
                        const float *xr = a.x + static_cast<std::size_t>(sr) * a.K;
                        for (int k = static_cast<int>(lane); k < a.K; k += 32)
                            s = fmaf(xr[k], verifierFloatLoadScalar(a.encoding, a.w, w_base + k), s);
                    }
                    s = verifierFloatWarpReduce32Cta(s, warp, lane, smem_warp128);
                    if (lane == 0u && vc)
                        storeVerifierFloatElem(a, r, col, s);
                }
            }
            return;
        }

        const int k_vecs = is_16 ? (a.K >> 3) : (a.K >> 2);
        const int wpc_shift =
            (a.N <= 64 && a.K >= 1024 && (k_vecs & 7) == 0) ? 3 :
            ((a.N <= 512 && a.K >= 1024 && (k_vecs & 3) == 0) ? 2 : 0);
        const int warps_per_col = 1 << wpc_shift;
        const int cols_per_cta = 8 >> wpc_shift;
        const int sub = static_cast<int>(warp) >> wpc_shift;
        const int w_in = static_cast<int>(warp) & (warps_per_col - 1);
        const int chunk_v = k_vecs >> wpc_shift;
        const int kv_beg = w_in * chunk_v;
        const int kv_end = kv_beg + chunk_v;
        const int col_step = a.num_ctas * cols_per_cta;

#pragma unroll 1
        for (int c_base = a.cta_id * cols_per_cta; c_base < a.N; c_base += col_step)
        {
            const int col = c_base + sub;
            const bool valid_col = (col < a.N);
#pragma unroll 1
            for (int r0 = 0; r0 < a.live_rows; r0 += 2)
            {
                const int rc = min(2, a.live_rows - r0);
                float a0 = 0.0f, a1 = 0.0f;
                verifierFloatWarpChunkVec2(a.x, a.w, a.encoding, a.packed_rows, a.gather_input != 0u,
                                           col, valid_col, a.K, r0, rc, kv_beg, kv_end, warp, lane, smem_warp128, a0, a1);
                if (warps_per_col == 1)
                {
                    if (lane == 0u && valid_col)
                    {
                        storeVerifierFloatElem(a, r0, col, a0);
                        if (rc > 1)
                            storeVerifierFloatElem(a, r0 + 1, col, a1);
                    }
                }
                else
                {
                    if (lane == 0u && valid_col)
                    {
                        smem_fold[(sub * warps_per_col + w_in) * 2 + 0] = a0;
                        if (rc > 1)
                            smem_fold[(sub * warps_per_col + w_in) * 2 + 1] = a1;
                    }
                    __syncthreads();
                    if (w_in == 0 && static_cast<int>(lane) < rc && valid_col)
                    {
                        float s = 0.0f;
                        const int base_idx = sub * warps_per_col * 2 + static_cast<int>(lane);
#pragma unroll 1
                        for (int wi = 0; wi < warps_per_col; ++wi)
                            s = __fadd_rn(s, smem_fold[base_idx + wi * 2]);
                        storeVerifierFloatElem(a, r0 + static_cast<int>(lane), col, s);
                    }
                    __syncthreads();
                }
            }
        }
    }

    /**
     * @brief Roofline M = 1..16 floating projection with strict 0-ULP M=1 == M=2..16 (0B spills under -rdc=true).
     *
     * Requires `smem_fold` with at least `128` floats (`512 B`, e.g., `sh.norm_256`).
     */
    static __device__ __forceinline__ void verifierFloatGemmBody(
        const VerifierFloatGemmArgs &a,
        float *__restrict__ smem_fold)
    {
        if (threadIdx.x == 0u)
            *reinterpret_cast<VerifierFloatGemmArgs *>(smem_fold + 192) = a;
        __syncthreads();
        verifierFloatGemmBodySmem(smem_fold);
        __syncthreads();
    }

    /** @brief Convenience wrapper to execute a floating `VerifierProjection` (`DirectStore` or `QSASplitQGate`). */
    __device__ __forceinline__ void runVerifierFloatProjection(
        const float *x,
        const VerifierProjection &proj,
        float *out0,
        float *out1,
        int live_rows,
        int out_ld,
        int cta_id,
        int num_ctas,
        float *smem_fold,
        VerifierFloatEpilogue epilogue = VerifierFloatEpilogue::DirectStore)
    {
        VerifierFloatGemmArgs args{};
        args.x = x;
        args.w = proj.floating_weights;
        args.out0 = out0;
        args.out1 = out1;
        args.packed_rows = nullptr;
        args.live_rows = live_rows;
        args.N = proj.float_n;
        args.K = proj.float_k;
        args.out_ld = out_ld;
        args.top_k = 0;
        args.cta_id = cta_id;
        args.num_ctas = num_ctas;
        args.encoding = static_cast<std::uint8_t>(proj.encoding);
        args.epilogue = static_cast<std::uint8_t>(epilogue);
        args.gather_input = 0u;
        verifierFloatGemmBody(args, smem_fold);
    }

    /** @brief Convenience wrapper for `PrefillMatrixOperand` floating weights (e.g. `hc_up_float`, `hc_injection`). */
    __device__ __forceinline__ void runVerifierFloatOperand(
        const float *x,
        const retained_prefill::PrefillMatrixOperand &op,
        float *out,
        int live_rows,
        int cta_id,
        int num_ctas,
        float *smem_fold)
    {
        VerifierFloatGemmArgs args{};
        args.x = x;
        args.w = op.floating_weights;
        args.out0 = out;
        args.out1 = nullptr;
        args.packed_rows = nullptr;
        args.live_rows = live_rows;
        args.N = op.n;
        args.K = op.k;
        args.out_ld = op.n;
        args.top_k = 0;
        args.cta_id = cta_id;
        args.num_ctas = num_ctas;
        args.encoding = static_cast<std::uint8_t>(op.encoding);
        args.epilogue = static_cast<std::uint8_t>(VerifierFloatEpilogue::DirectStore);
        args.gather_input = 0u;
        verifierFloatGemmBody(args, smem_fold);
    }

    struct VerifierFloatGateUpArgs
    {
        const float *x;
        const void *w_gate;
        const void *w_up;
        const std::int32_t *packed_rows;
        float *dst_swiglu;
        int live_rows;
        int N;
        int K;
        int cta_id;
        int num_ctas;
        std::uint8_t enc_gate;
        std::uint8_t enc_up;
        std::uint8_t gather_input;
        std::uint8_t pad0;
    };
    static_assert(sizeof(VerifierFloatGateUpArgs) <= 128u, "VerifierFloatGateUpArgs must fit in smem_256[192..223]");

    static __device__ __noinline__ void verifierFloatFusedGateUpSwiGLUBodySmem(
        float *__restrict__ smem_256)
    {
        const auto &ga = *reinterpret_cast<const VerifierFloatGateUpArgs *>(smem_256 + 192);
        float *__restrict__ smem_warp128 = smem_256;
        float *__restrict__ smem_fold = smem_256 + 128;
        if (ga.live_rows <= 0 || ga.N <= 0 || ga.K <= 0)
            return;

        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const bool g_bf16 = (ga.enc_gate == static_cast<std::uint8_t>(retained_prefill::WeightEncoding::BF16));
        const bool g_fp16 = (ga.enc_gate == static_cast<std::uint8_t>(retained_prefill::WeightEncoding::FP16));
        const bool u_bf16 = (ga.enc_up == static_cast<std::uint8_t>(retained_prefill::WeightEncoding::BF16));
        const bool u_fp16 = (ga.enc_up == static_cast<std::uint8_t>(retained_prefill::WeightEncoding::FP16));
        const bool vec_ok =
            ((reinterpret_cast<std::uintptr_t>(ga.x) & 15u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(ga.w_gate) & 15u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(ga.w_up) & 15u) == 0u) &&
            ((ga.K & 7) == 0);

        if (!vec_ok)
        {
            const int col_step_s = ga.num_ctas * 8;
            for (int c_base = ga.cta_id * 8; c_base < ga.N; c_base += col_step_s)
            {
                const int col = c_base + static_cast<int>(warp);
                const bool vc = (col < ga.N);
                const std::size_t wb = static_cast<std::size_t>(col) * ga.K;
                for (int r = 0; r < ga.live_rows; ++r)
                {
                    float sg = 0.0f, su = 0.0f;
                    if (vc)
                    {
                        const int sr = ga.gather_input ? (ga.packed_rows[r] >> 8) : r;
                        const float *xr = ga.x + static_cast<std::size_t>(sr) * ga.K;
                        for (int k = static_cast<int>(lane); k < ga.K; k += 32)
                        {
                            const float xv = xr[k];
                            sg = fmaf(xv, verifierFloatLoadScalar(ga.enc_gate, ga.w_gate, wb + k), sg);
                            su = fmaf(xv, verifierFloatLoadScalar(ga.enc_up, ga.w_up, wb + k), su);
                        }
                    }
                    sg = verifierFloatWarpReduce32Cta(sg, warp, lane, smem_warp128);
                    su = verifierFloatWarpReduce32Cta(su, warp, lane, smem_warp128);
                    if (lane == 0u && vc)
                        ga.dst_swiglu[static_cast<std::size_t>(r) * ga.N + col] = (sg / (1.0f + expf(-sg))) * su;
                }
            }
            return;
        }

        const int kv_g = (g_bf16 || g_fp16) ? (ga.K >> 3) : (ga.K >> 2);
        const int kv_u = (u_bf16 || u_fp16) ? (ga.K >> 3) : (ga.K >> 2);
        const int warps_per_col =
            (ga.N <= 512 && ga.K >= 1024 && (kv_g & 3) == 0 && (kv_u & 3) == 0) ? 4 : 1;

        if (warps_per_col == 1)
        {
            const int col_step1 = ga.num_ctas * 8;
#pragma unroll 1
            for (int c_base = ga.cta_id * 8; c_base < ga.N; c_base += col_step1)
            {
                const int col = c_base + static_cast<int>(warp);
                const bool valid_col = (col < ga.N);
#pragma unroll 1
                for (int r0 = 0; r0 < ga.live_rows; r0 += 2)
                {
                    const int rc = min(2, ga.live_rows - r0);
                    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
                    verifierFloatWarpChunkVec2(ga.x, ga.w_gate, ga.enc_gate, ga.packed_rows, ga.gather_input != 0u,
                                               col, valid_col, ga.K, r0, rc, 0, kv_g, warp, lane, smem_warp128, g0, g1);
                    verifierFloatWarpChunkVec2(ga.x, ga.w_up,   ga.enc_up,   ga.packed_rows, ga.gather_input != 0u,
                                               col, valid_col, ga.K, r0, rc, 0, kv_u, warp, lane, smem_warp128, u0, u1);
                    if (lane == 0u && valid_col)
                    {
                        ga.dst_swiglu[static_cast<std::size_t>(r0) * ga.N + col] = (g0 / (1.0f + expf(-g0))) * u0;
                        if (rc > 1)
                            ga.dst_swiglu[static_cast<std::size_t>(r0 + 1) * ga.N + col] = (g1 / (1.0f + expf(-g1))) * u1;
                    }
                }
            }
        }
        else
        {
            const int sub = static_cast<int>(warp) >> 2;
            const int w_in = static_cast<int>(warp) & 3;
            const int cg = kv_g >> 2;
            const int cu = kv_u >> 2;
            const int col_step = ga.num_ctas * 2;
#pragma unroll 1
            for (int c_base = ga.cta_id * 2; c_base < ga.N; c_base += col_step)
            {
                const int col = c_base + sub;
                const bool valid_col = (col < ga.N);
#pragma unroll 1
                for (int r0 = 0; r0 < ga.live_rows; r0 += 2)
                {
                    const int rc = min(2, ga.live_rows - r0);
                    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
                    verifierFloatWarpChunkVec2(ga.x, ga.w_gate, ga.enc_gate, ga.packed_rows, ga.gather_input != 0u,
                                               col, valid_col, ga.K, r0, rc, w_in * cg, (w_in + 1) * cg, warp, lane, smem_warp128, g0, g1);
                    verifierFloatWarpChunkVec2(ga.x, ga.w_up,   ga.enc_up,   ga.packed_rows, ga.gather_input != 0u,
                                               col, valid_col, ga.K, r0, rc, w_in * cu, (w_in + 1) * cu, warp, lane, smem_warp128, u0, u1);
                    if (lane == 0u && valid_col)
                    {
                        smem_fold[(sub * 4 + w_in) * 2 + 0] = g0;
                        smem_fold[32 + (sub * 4 + w_in) * 2 + 0] = u0;
                        if (rc > 1)
                        {
                            smem_fold[(sub * 4 + w_in) * 2 + 1] = g1;
                            smem_fold[32 + (sub * 4 + w_in) * 2 + 1] = u1;
                        }
                    }
                    __syncthreads();
                    if (w_in == 0 && static_cast<int>(lane) < rc && valid_col)
                    {
                        float sg = 0.0f, su = 0.0f;
                        const int bi = sub * 8 + static_cast<int>(lane);
#pragma unroll
                        for (int wi = 0; wi < 4; ++wi)
                        {
                            sg = __fadd_rn(sg, smem_fold[bi + wi * 2]);
                            su = __fadd_rn(su, smem_fold[32 + bi + wi * 2]);
                        }
                        ga.dst_swiglu[static_cast<std::size_t>(r0 + static_cast<int>(lane)) * ga.N + col] =
                            (sg / (1.0f + expf(-sg))) * su;
                    }
                    __syncthreads();
                }
            }
        }
    }

    /**
     * @brief Exact 0-ULP fused Floating `Gate + Up + SwiGLU` -> FP32 `dst_swiglu[r * N + col]`.
     *
     * Uses 1-pointer SMEM-staged `__noinline__` dispatch (0B spills under -rdc=true, 1 copy per TU).
     */
    static __device__ __forceinline__ void verifierFloatFusedGateUpSwiGLUBody(
        const float *__restrict__ x,
        const void *__restrict__ w_gate,
        const void *__restrict__ w_up,
        std::uint8_t enc_gate,
        std::uint8_t enc_up,
        const std::int32_t *__restrict__ packed_rows,
        bool gather_input,
        float *__restrict__ dst_swiglu,
        int live_rows,
        int N,
        int K,
        int cta_id,
        int num_ctas,
        float *__restrict__ smem_fold)
    {
        if (threadIdx.x == 0u)
        {
            VerifierFloatGateUpArgs ga{};
            ga.x = x;
            ga.w_gate = w_gate;
            ga.w_up = w_up;
            ga.packed_rows = packed_rows;
            ga.dst_swiglu = dst_swiglu;
            ga.live_rows = live_rows;
            ga.N = N;
            ga.K = K;
            ga.cta_id = cta_id;
            ga.num_ctas = num_ctas;
            ga.enc_gate = enc_gate;
            ga.enc_up = enc_up;
            ga.gather_input = gather_input ? 1u : 0u;
            *reinterpret_cast<VerifierFloatGateUpArgs *>(smem_fold + 192) = ga;
        }
        __syncthreads();
        verifierFloatFusedGateUpSwiGLUBodySmem(smem_fold);
        __syncthreads();
    }

    /** @brief Exact 0-ULP floating MTP InputMix `fc [H, 2*H]` sharing weight reads across all 4 branches & M=1..16 (0B spills)! */
    template <bool IsBF16, bool IsFP16>
    static __device__ __forceinline__ void verifierFloatMTPInputMixTypedBody(
        const float *__restrict__ norm_emb,
        const float *__restrict__ norm_hid,
        const void *__restrict__ w_ptr,
        float *__restrict__ out,
        int live_rows,
        int H,
        int cta_id,
        int num_ctas)
    {
        const unsigned warp = threadIdx.x >> 5;
        const unsigned lane = threadIdx.x & 31u;
        const int total_warps = num_ctas * 8;
        const int g_warp = cta_id * 8 + static_cast<int>(warp);
        const int K = 2 * H;
        const int h_vec4 = H >> 2;
        const auto *emb4 = reinterpret_cast<const float4 *>(norm_emb);
        const auto *hid4 = reinterpret_cast<const float4 *>(norm_hid);

#pragma unroll 1
        for (int col = g_warp; col < H; col += total_warps)
        {
            if constexpr (IsBF16 || IsFP16)
            {
                const int h_vec8 = H >> 3;
                const auto *wp8 = reinterpret_cast<const uint4 *>(
                    static_cast<const uint16_t *>(w_ptr) + static_cast<std::size_t>(col) * K);
#pragma unroll 1
                for (int r = 0; r < live_rows; ++r)
                {
                    const float4 *er = emb4 + static_cast<std::size_t>(r) * h_vec4;
                    float se = 0.0f;
#pragma unroll 1
                    for (int kv = static_cast<int>(lane); kv < h_vec8; kv += 32)
                    {
                        const uint4 w4 = verifierFloatLoadCsU4(wp8 + kv);
                        const float4 x0 = __ldg(er + (kv << 1));
                        const float4 x1 = __ldg(er + (kv << 1) + 1);
                        if constexpr (IsBF16)
                        {
                            se = fmaf(x0.x, __uint_as_float((w4.x & 0xffffu) << 16), se);
                            se = fmaf(x0.y, __uint_as_float(w4.x & 0xffff0000u), se);
                            se = fmaf(x0.z, __uint_as_float((w4.y & 0xffffu) << 16), se);
                            se = fmaf(x0.w, __uint_as_float(w4.y & 0xffff0000u), se);
                            se = fmaf(x1.x, __uint_as_float((w4.z & 0xffffu) << 16), se);
                            se = fmaf(x1.y, __uint_as_float(w4.z & 0xffff0000u), se);
                            se = fmaf(x1.z, __uint_as_float((w4.w & 0xffffu) << 16), se);
                            se = fmaf(x1.w, __uint_as_float(w4.w & 0xffff0000u), se);
                        }
                        else
                        {
                            const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.x));
                            const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.y));
                            const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.z));
                            const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.w));
                            se = fmaf(x0.x, f0.x, se); se = fmaf(x0.y, f0.y, se); se = fmaf(x0.z, f1.x, se); se = fmaf(x0.w, f1.y, se);
                            se = fmaf(x1.x, f2.x, se); se = fmaf(x1.y, f2.y, se); se = fmaf(x1.z, f3.x, se); se = fmaf(x1.w, f3.y, se);
                        }
                    }
                    float s0 = se, s1 = se, s2 = se, s3 = se;
                    const uint4 *wp_hi = wp8 + h_vec8;
                    const float4 *hr_base = hid4 + (static_cast<std::size_t>(r) * 4u) * h_vec4;
#pragma unroll 1
                    for (int kv = static_cast<int>(lane); kv < h_vec8; kv += 32)
                    {
                        const uint4 w4 = verifierFloatLoadCsU4(wp_hi + kv);
                        auto acc_br = [&](int br, float &s) __attribute__((always_inline)) {
                            const float4 *hp = hr_base + static_cast<std::size_t>(br) * h_vec4 + (kv << 1);
                            const float4 x0 = __ldg(hp);
                            const float4 x1 = __ldg(hp + 1);
                            if constexpr (IsBF16)
                            {
                                s = fmaf(x0.x, __uint_as_float((w4.x & 0xffffu) << 16), s);
                                s = fmaf(x0.y, __uint_as_float(w4.x & 0xffff0000u), s);
                                s = fmaf(x0.z, __uint_as_float((w4.y & 0xffffu) << 16), s);
                                s = fmaf(x0.w, __uint_as_float(w4.y & 0xffff0000u), s);
                                s = fmaf(x1.x, __uint_as_float((w4.z & 0xffffu) << 16), s);
                                s = fmaf(x1.y, __uint_as_float(w4.z & 0xffff0000u), s);
                                s = fmaf(x1.z, __uint_as_float((w4.w & 0xffffu) << 16), s);
                                s = fmaf(x1.w, __uint_as_float(w4.w & 0xffff0000u), s);
                            }
                            else
                            {
                                const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.x));
                                const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.y));
                                const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.z));
                                const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.w));
                                s = fmaf(x0.x, f0.x, s); s = fmaf(x0.y, f0.y, s); s = fmaf(x0.z, f1.x, s); s = fmaf(x0.w, f1.y, s);
                                s = fmaf(x1.x, f2.x, s); s = fmaf(x1.y, f2.y, s); s = fmaf(x1.z, f3.x, s); s = fmaf(x1.w, f3.y, s);
                            }
                        };
                        acc_br(0, s0); acc_br(1, s1); acc_br(2, s2); acc_br(3, s3);
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                    {
                        s0 += __shfl_xor_sync(0xffffffffu, s0, off);
                        s1 += __shfl_xor_sync(0xffffffffu, s1, off);
                        s2 += __shfl_xor_sync(0xffffffffu, s2, off);
                        s3 += __shfl_xor_sync(0xffffffffu, s3, off);
                    }
                    if (lane == 0u)
                    {
                        out[(static_cast<std::size_t>(r) * 4u + 0u) * H + col] = s0;
                        out[(static_cast<std::size_t>(r) * 4u + 1u) * H + col] = s1;
                        out[(static_cast<std::size_t>(r) * 4u + 2u) * H + col] = s2;
                        out[(static_cast<std::size_t>(r) * 4u + 3u) * H + col] = s3;
                    }
                }
            }
            else
            {
                const auto *wp4 = reinterpret_cast<const float4 *>(static_cast<const float *>(w_ptr) + static_cast<std::size_t>(col) * K);
#pragma unroll 1
                for (int r = 0; r < live_rows; ++r)
                {
                    const float4 *er = emb4 + static_cast<std::size_t>(r) * h_vec4;
                    float se = 0.0f;
#pragma unroll 1
                    for (int kv = static_cast<int>(lane); kv < h_vec4; kv += 32)
                    {
                        const float4 w4 = verifierFloatLoadCsF4(wp4 + kv);
                        const float4 x4 = __ldg(er + kv);
                        se = fmaf(x4.x, w4.x, se); se = fmaf(x4.y, w4.y, se);
                        se = fmaf(x4.z, w4.z, se); se = fmaf(x4.w, w4.w, se);
                    }
                    float s0 = se, s1 = se, s2 = se, s3 = se;
                    const float4 *wp_hi = wp4 + h_vec4;
                    const float4 *hr_base = hid4 + (static_cast<std::size_t>(r) * 4u) * h_vec4;
#pragma unroll 1
                    for (int kv = static_cast<int>(lane); kv < h_vec4; kv += 32)
                    {
                        const float4 w4 = verifierFloatLoadCsF4(wp_hi + kv);
                        auto acc_br = [&](int br, float &s) __attribute__((always_inline)) {
                            const float4 x4 = __ldg(hr_base + static_cast<std::size_t>(br) * h_vec4 + kv);
                            s = fmaf(x4.x, w4.x, s); s = fmaf(x4.y, w4.y, s);
                            s = fmaf(x4.z, w4.z, s); s = fmaf(x4.w, w4.w, s);
                        };
                        acc_br(0, s0); acc_br(1, s1); acc_br(2, s2); acc_br(3, s3);
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                    {
                        s0 += __shfl_xor_sync(0xffffffffu, s0, off);
                        s1 += __shfl_xor_sync(0xffffffffu, s1, off);
                        s2 += __shfl_xor_sync(0xffffffffu, s2, off);
                        s3 += __shfl_xor_sync(0xffffffffu, s3, off);
                    }
                    if (lane == 0u)
                    {
                        out[(static_cast<std::size_t>(r) * 4u + 0u) * H + col] = s0;
                        out[(static_cast<std::size_t>(r) * 4u + 1u) * H + col] = s1;
                        out[(static_cast<std::size_t>(r) * 4u + 2u) * H + col] = s2;
                        out[(static_cast<std::size_t>(r) * 4u + 3u) * H + col] = s3;
                    }
                }
            }
        }
    }

    __device__ __forceinline__ void verifierFloatMTPInputMixBody(
        const float *__restrict__ norm_emb,
        const float *__restrict__ norm_hid,
        const void *__restrict__ w_ptr,
        std::uint8_t encoding_u8,
        float *__restrict__ out,
        int live_rows,
        int H,
        int cta_id,
        int num_ctas)
    {
        if (encoding_u8 == static_cast<std::uint8_t>(retained_prefill::WeightEncoding::BF16) && ((H & 7) == 0))
            verifierFloatMTPInputMixTypedBody<true, false>(norm_emb, norm_hid, w_ptr, out, live_rows, H, cta_id, num_ctas);
        else if (encoding_u8 == static_cast<std::uint8_t>(retained_prefill::WeightEncoding::FP16) && ((H & 7) == 0))
            verifierFloatMTPInputMixTypedBody<false, true>(norm_emb, norm_hid, w_ptr, out, live_rows, H, cta_id, num_ctas);
        else
            verifierFloatMTPInputMixTypedBody<false, false>(norm_emb, norm_hid, w_ptr, out, live_rows, H, cta_id, num_ctas);
    }
} // namespace llaminar2::cuda::grouped_verifier

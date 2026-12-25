/**
 * @file ROCmSmallNFP32ProjectionKernels.hip
 * @brief Graph-capturable fixed-order floating verifier and replicated-head projections.
 *
 * These kernels back MTP verifier publication for floating-point GDN-style
 * projections. They keep M=1 serial decode and runtime grouped verifier rows
 * on the same explicit HIP stream and the same reduction tree, avoiding
 * hipBLAS shape-dependent accumulation changes in publication-sensitive state.
 * Each output column has the same 256-lane K reduction regardless of physical
 * output width, so narrow shards and a mirrored full vocabulary remain exact.
 * Custom FP32/native16 consumers retain immutable matrix addresses by value;
 * pointer-table publication remains only for genuine table consumers.
 * Explicit half activation specializations read only live rows from the existing
 * retained half bank; serial and verifier dispatch share the same arithmetic.
 */

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "backends/rocm/ROCmHardwareMetadata.h"
#include "kernels/common/FloatingPointVerifierLaunch.h"
#include "kernels/common/FloatingProjectionRows.h"
#include "kernels/rocm/gemm/ROCmFP32ProjectionLoadPolicy.h"

#include <atomic>
#include <cstdio>
#include <cstdint>
#include <type_traits>

#include "../../../execution/local_execution/graph/GraphCaptureGuard.h"

#include "ROCmSmallNFP32ProjectionBody.hip.inc"
namespace
{
    constexpr int SMALL_N_FP32_BLOCK = 256;
    constexpr int SMALL_N_FP32_MAX_BATCH = 8;

    struct Fp32BatchedProjectionPointers
    {
        const float *A[SMALL_N_FP32_MAX_BATCH];
        const float *B[SMALL_N_FP32_MAX_BATCH];
        float *C[SMALL_N_FP32_MAX_BATCH];
    };

    enum SmallProjectionWeightDtype
    {
        SMALL_PROJECTION_WEIGHT_FP16 = 0,
        SMALL_PROJECTION_WEIGHT_BF16 = 1,
    };

    enum SmallSwiGLUDownWeightDtype
    {
        SMALL_SWIGLU_DOWN_WEIGHT_FP32 = 0,
        SMALL_SWIGLU_DOWN_WEIGHT_FP16 = 1,
        SMALL_SWIGLU_DOWN_WEIGHT_BF16 = 2,
    };

    __device__ __forceinline__ float uint32_bits_to_float(uint32_t bits)
    {
        union
        {
            uint32_t u;
            float f;
        } value{bits};
        return value.f;
    }

    /**
     * @brief Expand every IEEE half word exactly using native widening.
     * @param h Physical half word; no activation or weight requantization occurs.
     * @return The exact legacy FP32 bits, including signed zero and NaN payload.
     *
     * Native widening handles all finite words and infinities exactly. Signaling
     * NaNs use the original bit construction so conversion itself cannot quiet
     * their payload. This replaces exponent/normalization branches in each K
     * iteration without changing any product or reduction.
     */
    __device__ __forceinline__ float fp16_bits_to_float(uint16_t h)
    {
        const uint32_t native = __float_as_uint(__half2float(__ushort_as_half(h)));
        const uint32_t original_nan = (uint32_t(h & 0x8000u) << 16) |
            0x7F800000u | (uint32_t(h & 0x03FFu) << 13);
        const uint32_t nan_mask = 0u - uint32_t((h & 0x7FFFu) > 0x7C00u);
        // A bit select retains every NaN payload without divergent EXEC masks.
        return uint32_bits_to_float(native ^ ((native ^ original_nan) & nan_mask));
    }

    __device__ __forceinline__ float bf16_bits_to_float(uint16_t bf16)
    {
        return uint32_bits_to_float(static_cast<uint32_t>(bf16) << 16);
    }

    /**
     * @brief Load one FP32/FP16/BF16 down weight as FP32.
     *
     * The fused verifier kernel receives the persistent weight allocation
     * through the common floating GEMM adapter as an untyped device pointer.
     * Keeping the dtype switch in this helper lets the hot loop share one
     * fixed K traversal and one reduction tree across all floating formats.
     */
    __device__ __forceinline__ float load_swiglu_down_weight(
        const void *__restrict__ weights,
        size_t index,
        int weight_dtype)
    {
        if (weight_dtype == SMALL_SWIGLU_DOWN_WEIGHT_FP32)
            return reinterpret_cast<const float *>(weights)[index];

        const uint16_t bits = reinterpret_cast<const uint16_t *>(weights)[index];
        return (weight_dtype == SMALL_SWIGLU_DOWN_WEIGHT_BF16)
                   ? bf16_bits_to_float(bits)
                   : fp16_bits_to_float(bits);
    }

    bool stream_capture_active(hipStream_t stream)
    {
        if (llaminar2::isGraphCaptureActive())
            return true;

        hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
        const hipError_t err = hipStreamIsCapturing(stream, &status);
        return err == hipSuccess && status != hipStreamCaptureStatusNone;
    }

    bool complete_kernel_launch(hipStream_t stream, const char *name)
    {
        if (stream_capture_active(stream))
            return true;

        const hipError_t err = hipGetLastError();
        if (err == hipSuccess)
            return true;

        std::fprintf(stderr, "[%s] launch failed: %s\n", name, hipGetErrorString(err));
        return false;
    }

    /**
     * @brief Preserve the original 256-part tree with a native wave64 tail.
     * @param value Original stride-256 lane accumulator, including zero K tails.
     * @param scratch Exclusive 256-float CTA storage, populated by every lane.
     * @return Original reduced result in lane zero; other lanes are not consumed.
     * @pre Exactly 256 threads enter collectively; no participant returns early.
     *
     * LDS retains edges128/64 and their producer barriers. All64 lanes of
     * the first wave then execute every shuffle; only original owning lanes
     * perform additions. No multiply or rounded partial is reassociated.
     */
    __device__ __forceinline__ float reduceFloating256(float value,float* scratch)
    {return llaminar2::rocm::floating_projection_native::reduce(value,scratch);}

    __global__ void fp32_stage_batched_projection_pointers_kernel(
        const Fp32BatchedProjectionPointers ptrs,
        const float **__restrict__ d_A_array,
        const float **__restrict__ d_B_array,
        float **__restrict__ d_C_array,
        int batch_count)
    {
        const int batch = static_cast<int>(threadIdx.x);
        if (batch >= batch_count)
            return;

        d_A_array[batch] = ptrs.A[batch];
        d_B_array[batch] = ptrs.B[batch];
        d_C_array[batch] = ptrs.C[batch];
    }

    /**
     * @brief Project FP32 operands with the original lane and reduction ownership.
     * @param projections Immutable input, weight and output bindings per projection.
     * @param M Admitted physical input/output rows.
     * @param N Output columns owned by this participant.
     * @param K Number of original FP32 products in each dot product.
     * @param row_range Device-owned live-row selection for this invocation.
     *
     * @tparam LOAD_PAIRS Compiled scalar, four-pair or eight-pair scheduling.
     * Each lane consumes k=lane+256*j in ascending order with one accumulator.
     * Complete load groups expose independent operand requests; scalar tails
     * preserve partial K without padded reads. Scalar scheduling retains the
     * original loop. Selection depends only on the immutable captured CTA grid.
     */
    template<int LOAD_PAIRS, class Rows>
    __global__ __launch_bounds__(SMALL_N_FP32_BLOCK)
        void fp32_small_n_batched_projection_kernel(
            llaminar2::FixedFP32ProjectionGroup projections,
            int M,
            int N,
            int K,
            Rows row_range)
    {
        const int n = static_cast<int>(blockIdx.x);
        const int m = static_cast<int>(blockIdx.y);
        const int batch = static_cast<int>(blockIdx.z);
        if (!row_range.rowIsActiveUniform(m) || n >= N)
            return;

        const float *A = projections.input(batch);
        const float *B = projections.weight(batch);
        float *C = projections.output(batch);
        if (!A || !B || !C)
            return;

        __shared__ float scratch[SMALL_N_FP32_BLOCK];
        const float reduced=llaminar2::rocm::floating_projection_native::row<LOAD_PAIRS>(
            A+static_cast<size_t>(m)*K,B+static_cast<size_t>(n)*K,K,scratch);
        if(threadIdx.x==0)C[static_cast<size_t>(m)*N+n]=reduced;
}

    /**
     * @brief Fixed-order projection with 16-bit weights and original FP32 A.
     *
     * Original FP32 activation storage retains its 256 physical lane mapping.
     * Actual half A/B uses the compact kernel below with the same logical tree.
     * Inactive rows return before dereferencing either operand or output.
     * Native source encoding is immutable launch policy; specializing it removes
     * a uniform dtype branch from every K iteration without changing conversion.
     * @tparam WeightDtype Validated original FP16 or BF16 source encoding.
     */
    template<SmallProjectionWeightDtype WeightDtype, class Rows>
    __global__ __launch_bounds__(SMALL_N_FP32_BLOCK)
        void fp32x16_batched_projection_kernel(
            llaminar2::FixedFP32x16ProjectionGroup projections,
            int M,
            int N,
            int K,
            Rows row_range)
    {
        static_assert(WeightDtype == SMALL_PROJECTION_WEIGHT_FP16 ||
                      WeightDtype == SMALL_PROJECTION_WEIGHT_BF16);
        const int n = static_cast<int>(blockIdx.x);
        const int m = static_cast<int>(blockIdx.y);
        const int batch = static_cast<int>(blockIdx.z);
        if (!row_range.rowIsActiveUniform(m) || n >= N)
            return;

        const float *A = projections.input(batch);
        const uint16_t *B = projections.weight(batch);
        float *C = projections.output(batch);
        if (!A || !B || !C)
            return;

        float sum = 0.0f;
        for (int k = static_cast<int>(threadIdx.x); k < K; k += SMALL_N_FP32_BLOCK)
        {
            const uint16_t weight_bits =
                B[static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(k)];
            float weight;
            if constexpr (WeightDtype == SMALL_PROJECTION_WEIGHT_BF16)
                weight = bf16_bits_to_float(weight_bits);
            else
                weight = fp16_bits_to_float(weight_bits);
            const size_t activation_index =
                static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k);
            // Preserve the original FP32 products, strided lane ownership
            // and fixed 256-lane reduction tree.
            const float activation = A[activation_index];
            sum += activation * weight;
        }

        __shared__ float scratch[SMALL_N_FP32_BLOCK];
        const float reduced = reduceFloating256(sum, scratch);

        if (threadIdx.x == 0)
            C[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] = reduced;
    }

    /**
     * @brief Barrier-free register-tiled FP32 projection preserving exact 256-lane order.
     * @tparam RM Rows owned per CTA.
     * @tparam RN Columns owned per CTA.
     * @tparam LP Load-pair prefetch count in the full-tile K loop.
     * @tparam MB Minimum workgroups per CU for gfx906 occupancy budgeting.
     * @tparam Rows Device-owned live-row selection policy.
     *
     * Every active `(m, n)` accumulates `k = tid + 256*j` in strict ascending order
     * and reduces via the exact 256-lane `reduceFloating256` tree across 4 parallel
     * waves (wave64) or 8 parallel waves (wave32). Inactive rows are never read or
     * written; CTAs with zero active rows return immediately before operand loads.
     */
    template <int RM, int RN, int LP, int MB, class Rows, bool NT_A = false>
    __global__ __launch_bounds__(SMALL_N_FP32_BLOCK, MB)
    void fp32_small_n_tiled_batched_projection_kernel(
        llaminar2::FixedFP32ProjectionGroup projections,
        int M,
        int N,
        int K,
        Rows row_range)
    {
        const int n0 = static_cast<int>(blockIdx.x) * RN;
        const int m0 = static_cast<int>(blockIdx.y) * RM;
        const int batch = static_cast<int>(blockIdx.z);
        if (m0 >= M || n0 >= N)
            return;

        bool active[RM];
        bool any_active = false;
        bool all_rows_active = true;
#pragma unroll
        for (int r = 0; r < RM; ++r)
        {
            const int mr = m0 + r;
            const bool a = (mr < M) && row_range.rowIsActiveUniform(mr);
            active[r] = a;
            any_active = any_active || a;
            all_rows_active = all_rows_active && a;
        }
        if (!any_active)
            return;

        const float *A = projections.input(batch);
        const float *B = projections.weight(batch);
        float *C = projections.output(batch);
        if (!A || !B || !C)
            return;

        const int tid = static_cast<int>(threadIdx.x);
        const int n_cnt = (N - n0 < RN) ? (N - n0) : RN;
        const bool full = all_rows_active && (n_cnt == RN);

        float acc[RM][RN];
#pragma unroll
        for (int r = 0; r < RM; ++r)
#pragma unroll
            for (int c = 0; c < RN; ++c)
                acc[r][c] = 0.0f;

        if (full)
        {
            const float *a_ptrs[RM];
            const float *b_ptrs[RN];
#pragma unroll
            for (int r = 0; r < RM; ++r)
                a_ptrs[r] = A + static_cast<size_t>(m0 + r) * static_cast<size_t>(K);
#pragma unroll
            for (int c = 0; c < RN; ++c)
                b_ptrs[c] = B + static_cast<size_t>(n0 + c) * static_cast<size_t>(K);

            int k = tid;
            if constexpr (LP > 1)
            {
                constexpr int GRP = LP * SMALL_N_FP32_BLOCK;
                const int end = K - (K % GRP);
                for (; k < end; k += GRP)
                {
                    float bv[LP][RN];
#pragma unroll
                    for (int p = 0; p < LP; ++p)
#pragma unroll
                        for (int c = 0; c < RN; ++c)
                            bv[p][c] = b_ptrs[c][k + p * SMALL_N_FP32_BLOCK];
#pragma unroll
                    for (int r = 0; r < RM; ++r)
#pragma unroll
                        for (int p = 0; p < LP; ++p)
                        {
                            const int kp = k + p * SMALL_N_FP32_BLOCK;
                            const float av = NT_A ? __builtin_nontemporal_load(a_ptrs[r] + kp) : a_ptrs[r][kp];
#pragma unroll
                            for (int c = 0; c < RN; ++c)
                                acc[r][c] += av * bv[p][c];
                        }
                }
            }
            for (; k < K; k += SMALL_N_FP32_BLOCK)
            {
                float av[RM], bv[RN];
#pragma unroll
                for (int r = 0; r < RM; ++r)
                    av[r] = NT_A ? __builtin_nontemporal_load(a_ptrs[r] + k) : a_ptrs[r][k];
#pragma unroll
                for (int c = 0; c < RN; ++c)
                    bv[c] = b_ptrs[c][k];
#pragma unroll
                for (int r = 0; r < RM; ++r)
#pragma unroll
                    for (int c = 0; c < RN; ++c)
                        acc[r][c] += av[r] * bv[c];
            }
        }
        else
        {
            for (int k = tid; k < K; k += SMALL_N_FP32_BLOCK)
            {
                float av[RM], bv[RN];
#pragma unroll
                for (int r = 0; r < RM; ++r)
                    av[r] = active[r] ? A[static_cast<size_t>(m0 + r) * static_cast<size_t>(K) + static_cast<size_t>(k)] : 0.0f;
#pragma unroll
                for (int c = 0; c < RN; ++c)
                    bv[c] = (c < n_cnt) ? B[static_cast<size_t>(n0 + c) * static_cast<size_t>(K) + static_cast<size_t>(k)] : 0.0f;
#pragma unroll
                for (int r = 0; r < RM; ++r)
#pragma unroll
                    for (int c = 0; c < RN; ++c)
                        acc[r][c] += av[r] * bv[c];
            }
        }

        constexpr int TOTAL = RM * RN;
        constexpr int BATCH = (TOTAL <= 16) ? TOTAL : ((TOTAL % 16 == 0) ? 16 : ((TOTAL % 8 == 0) ? 8 : 4));
        __shared__ float sh[BATCH][SMALL_N_FP32_BLOCK];
#if defined(__GFX9__)
        const int wave = tid >> 6;
        const int lane = tid & 63;
#pragma unroll
        for (int base = 0; base < TOTAL; base += BATCH)
        {
#pragma unroll
            for (int b = 0; b < BATCH; ++b)
            {
                const int idx = base + b;
                sh[b][tid] = acc[idx / RN][idx % RN];
            }
            __syncthreads();
#pragma unroll
            for (int b = wave; b < BATCH; b += 4)
            {
                const int idx = base + b;
                const int r = idx / RN;
                const int c = idx % RN;
                if (active[r] && c < n_cnt)
                {
                    const float left = sh[b][lane] + sh[b][lane + 128];
                    const float right = sh[b][lane + 64] + sh[b][lane + 192];
                    float v = left + right;
#pragma unroll
                    for (unsigned stride = 32; stride; stride >>= 1)
                    {
                        const float partner = __shfl_down(v, stride, 64);
                        if (lane < stride)
                            v += partner;
                    }
                    if (lane == 0)
                        C[static_cast<size_t>(m0 + r) * static_cast<size_t>(N) + static_cast<size_t>(n0 + c)] = v;
                }
            }
            if (base + BATCH < TOTAL)
                __syncthreads();
        }
#else
        const int wave32 = tid >> 5;
        const int lane32 = tid & 31;
#pragma unroll
        for (int base = 0; base < TOTAL; base += BATCH)
        {
#pragma unroll
            for (int b = 0; b < BATCH; ++b)
            {
                const int idx = base + b;
                sh[b][tid] = acc[idx / RN][idx % RN];
            }
            __syncthreads();
#pragma unroll
            for (int b = wave32; b < BATCH; b += 8)
            {
                const int idx = base + b;
                const int r = idx / RN;
                const int c = idx % RN;
                if (active[r] && c < n_cnt)
                {
                    const float v0 = (sh[b][lane32] + sh[b][lane32 + 128]) + (sh[b][lane32 + 64] + sh[b][lane32 + 192]);
                    const float v1 = (sh[b][lane32 + 32] + sh[b][lane32 + 160]) + (sh[b][lane32 + 96] + sh[b][lane32 + 224]);
                    float v = v0 + v1;
#pragma unroll
                    for (unsigned stride = 16; stride; stride >>= 1)
                    {
                        const float partner = __shfl_down(v, stride, 32);
                        if (lane32 < stride)
                            v += partner;
                    }
                    if (lane32 == 0)
                        C[static_cast<size_t>(m0 + r) * static_cast<size_t>(N) + static_cast<size_t>(n0 + c)] = v;
                }
            }
            if (base + BATCH < TOTAL)
                __syncthreads();
        }
#endif
    }

    /**
     * @brief Multi-row N=1 FP32 projection reusing the single weight vector across RM rows.
     * @tparam RM Number of consecutive rows processed per CTA.
     * @tparam Rows Device-owned live-row selection policy.
     *
     * Cuts weight HBM2 traffic by RMx on N=1 projections (such as MoE shared-input gate)
     * while preserving exact 256-lane strided K accumulation and the fixed `reduceFloating256`
     * tree. Inactive rows never read A or write C.
     */
    template <int RM, class Rows>
    __global__ __launch_bounds__(SMALL_N_FP32_BLOCK, 4)
    void fp32_small_n_n1_multirow_kernel(
        llaminar2::FixedFP32ProjectionGroup projections,
        int M,
        int K,
        Rows row_range)
    {
        const int m0 = static_cast<int>(blockIdx.y) * RM;
        const int batch = static_cast<int>(blockIdx.z);
        if (m0 >= M)
            return;

        bool active[RM];
        bool any_active = false;
        bool all_active = true;
#pragma unroll
        for (int r = 0; r < RM; ++r)
        {
            const int mr = m0 + r;
            const bool a = (mr < M) && row_range.rowIsActiveUniform(mr);
            active[r] = a;
            any_active = any_active || a;
            all_active = all_active && a;
        }
        if (!any_active)
            return;

        const float *A = projections.input(batch);
        const float *B = projections.weight(batch);
        float *C = projections.output(batch);
        if (!A || !B || !C)
            return;

        const int tid = static_cast<int>(threadIdx.x);
        float acc[RM];
#pragma unroll
        for (int r = 0; r < RM; ++r)
            acc[r] = 0.0f;

        if (all_active)
        {
            const float *ap[RM];
#pragma unroll
            for (int r = 0; r < RM; ++r)
                ap[r] = A + static_cast<size_t>(m0 + r) * static_cast<size_t>(K);
            for (int k = tid; k < K; k += SMALL_N_FP32_BLOCK)
            {
                const float bv = B[k];
#pragma unroll
                for (int r = 0; r < RM; ++r)
                    acc[r] += ap[r][k] * bv;
            }
        }
        else
        {
            for (int k = tid; k < K; k += SMALL_N_FP32_BLOCK)
            {
                const float bv = B[k];
#pragma unroll
                for (int r = 0; r < RM; ++r)
                    if (active[r])
                        acc[r] += A[static_cast<size_t>(m0 + r) * static_cast<size_t>(K) + static_cast<size_t>(k)] * bv;
            }
        }

        __shared__ float sh[RM][SMALL_N_FP32_BLOCK];
#pragma unroll
        for (int r = 0; r < RM; ++r)
            sh[r][tid] = acc[r];
#if defined(__GFX9__)
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
        const int wave = tid >> 6;
        const int lane = tid & 63;
#pragma unroll
        for (int r = wave; r < RM; r += 4)
        {
            if (active[r])
            {
                float v = (sh[r][lane] + sh[r][lane + 128]) + (sh[r][lane + 64] + sh[r][lane + 192]);
#pragma unroll
                for (unsigned stride = 32; stride; stride >>= 1)
                {
                    const float partner = __shfl_down(v, stride, 64);
                    if (lane < stride)
                        v += partner;
                }
                if (lane == 0)
                    C[static_cast<size_t>(m0 + r)] = v;
            }
        }
#else
        __syncthreads();
        const int wave32 = tid >> 5;
        const int lane32 = tid & 31;
#pragma unroll
        for (int r = wave32; r < RM; r += 8)
        {
            if (active[r])
            {
                const float v0 = (sh[r][lane32] + sh[r][lane32 + 128]) + (sh[r][lane32 + 64] + sh[r][lane32 + 192]);
                const float v1 = (sh[r][lane32 + 32] + sh[r][lane32 + 160]) + (sh[r][lane32 + 96] + sh[r][lane32 + 224]);
                float v = v0 + v1;
#pragma unroll
                for (unsigned stride = 16; stride; stride >>= 1)
                {
                    const float partner = __shfl_down(v, stride, 32);
                    if (lane32 < stride)
                        v += partner;
                }
                if (lane32 == 0)
                    C[static_cast<size_t>(m0 + r)] = v;
            }
        }
#endif
    }

    /**
     * @brief Barrier-free register-tiled FP32x16 (BF16/FP16) projection preserving exact 256-lane order.
     * @tparam WeightDtype Validated original FP16 or BF16 source encoding.
     * @tparam RM Rows owned per CTA.
     * @tparam RN Columns owned per CTA.
     * @tparam BATCH Outputs reduced in parallel per LDS staging pass.
     * @tparam MB Minimum workgroups per CU.
     * @tparam Rows Device-owned live-row selection policy.
     *
     * Uses 2D L2 tile swizzling (4 column tiles across rows) and exact ascending
     * `k = tid + 256*j` accumulation + `reduceFloating256` reduction. Inactive rows
     * perform zero global loads or stores.
     */
    struct CachedGfx9DeviceProps
    {
        bool valid = false;
        bool is_gfx9_wave64 = false;
        int cu_count = 0;
    };

    inline CachedGfx9DeviceProps query_gfx9_device_props(int device_id) noexcept
    {
        if (device_id < 0)
            return {};
        try
        {
            const auto &hw = llaminar2::rocmHardwareMetadata().at(device_id);
            const int cu = hw.compute_units;
            if (cu <= 0)
                return {};
            const bool ok = (llaminar2::rocmHardwareArchMajor(hw) == 9) && (hw.native_wave_width == 64);
            return {true, ok, cu};
        }
        catch (...)
        {
            return {};
        }
    }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    using Fp32x16SlcU4 = std::uint32_t __attribute__((ext_vector_type(4)));

    template <SmallProjectionWeightDtype WeightDtype>
    __device__ __forceinline__ float decode_fp32x16_weight(uint16_t bits) noexcept
    {
        if constexpr (WeightDtype == SMALL_PROJECTION_WEIGHT_BF16)
            return bf16_bits_to_float(bits);
        else
            return fp16_bits_to_float(bits);
    }

    __device__ __forceinline__ void fp32x16_lds_barrier() noexcept
    {
        __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    }

    /**
     * @brief Exact IEEE-754 bit-identical lane-0 wave64 reduction matching
     *        `floating_projection_native::reduce` (`stride = 32, 16, 8, 4, 2, 1`).
     *
     * Uses GFX9 `row_shl:{8,4,2,1}` DPP within row 0 (lanes 0..15) so lanes
     * `0..(st-1)` strictly read `lane + st < 16` with identical operand order
     * and zero LDS `ds_bpermute` stalls on the final four tree steps.
     */
    __device__ __forceinline__ float fp32x16_reduce64_exact(float v, unsigned lane) noexcept
    {
        float p = __shfl_down(v, 32, 64);
        if (lane < 32u)
            v += p;
        p = __shfl_down(v, 16, 64);
        if (lane < 16u)
            v += p;
#if defined(__gfx906__)
        float r;
        __asm__ volatile(
            "s_nop 1\n\t"
            "v_mov_b32_dpp %0, %1 row_shl:8 row_mask:0x1 bank_mask:0xf\n\t"
            "s_nop 0\n\t"
            "v_add_f32 %1, %1, %0\n\t"
            "s_nop 1\n\t"
            "v_mov_b32_dpp %0, %1 row_shl:4 row_mask:0x1 bank_mask:0xf\n\t"
            "s_nop 0\n\t"
            "v_add_f32 %1, %1, %0\n\t"
            "s_nop 1\n\t"
            "v_mov_b32_dpp %0, %1 row_shl:2 row_mask:0x1 bank_mask:0xf\n\t"
            "s_nop 0\n\t"
            "v_add_f32 %1, %1, %0\n\t"
            "s_nop 1\n\t"
            "v_mov_b32_dpp %0, %1 row_shl:1 row_mask:0x1 bank_mask:0xf\n\t"
            "s_nop 0\n\t"
            "v_add_f32 %1, %1, %0"
            : "=&v"(r), "+v"(v));
        return v;
#else
#pragma unroll
        for (unsigned st = 8u; st > 0u; st >>= 1)
        {
            p = __shfl_down(v, static_cast<int>(st), 64);
            if (lane < st)
                v += p;
        }
        return v;
#endif
    }
#endif

    /**
     * @brief Persistent 1.00x-HBM2 SLC (`aux=2`, L1D-cached / L2-bypass) `K == 2560`
     *        register-resident-A projection for `M in [1..2]` (`BF16`/`FP16`, exact 0-ULP).
     *
     * Caches all 10 FP32 activation elements `A[r, tid + 256*j]` in VGPRs once per CTA
     * (zero redundant global `A` loads) and streams `B` via `raw_buffer_load_b16(..., slc)`
     * across `gridDim.x <= MaxBlocks * cu_count` CTAs so large weights (e.g. 65.5 MB
     * `blk.1` BF16 PLE) never evict hot activations or KV cache from the 4 MB L2.
     */
    template <SmallProjectionWeightDtype WeightDtype, int RM, int RN, int MaxBlocks, class Rows, int FixedK = 2560>
    __global__ __launch_bounds__(SMALL_N_FP32_BLOCK, MaxBlocks)
    void fp32x16_k2560_regA_slc_kernel(
        llaminar2::FixedFP32x16ProjectionGroup projections,
        int M,
        int N,
        Rows row_range)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int K = FixedK;
        constexpr int kChunks = FixedK / 256;
        static_assert(FixedK > 0 && (FixedK % 256) == 0);
        const int batch = static_cast<int>(blockIdx.z);
        const float *A = projections.input(batch);
        const uint16_t *B = projections.weight(batch);
        float *C = projections.output(batch);
        if (!A || !B || !C)
            return;

        bool active[RM];
        bool any_active = false;
#pragma unroll
        for (int r = 0; r < RM; ++r)
        {
            const bool a = (r < M) && row_range.rowIsActiveUniform(r);
            active[r] = a;
            any_active = any_active || a;
        }
        if (!any_active)
            return;

        const unsigned tid = static_cast<unsigned>(threadIdx.x);
        const unsigned wid = tid >> 6;
        const unsigned lane = tid & 63u;

        float a_reg[RM][kChunks];
#pragma unroll
        for (int r = 0; r < RM; ++r)
        {
#pragma unroll
            for (int j = 0; j < kChunks; ++j)
                a_reg[r][j] = active[r] ? A[static_cast<size_t>(r) * K + tid + static_cast<unsigned>(j) * 256u] : 0.0f;
        }

        __shared__ float s_red[4 * SMALL_N_FP32_BLOCK];
        bool need_pre = false;
        const int n_stride = static_cast<int>(gridDim.x) * RN;
        for (int n0 = static_cast<int>(blockIdx.x) * RN; n0 < N; n0 += n_stride)
        {
            const int n_cnt = (N - n0 < RN) ? (N - n0) : RN;
            const auto *bp = reinterpret_cast<const unsigned char *>(B + static_cast<size_t>(n0) * K);
            const std::uint32_t tile_bytes = static_cast<std::uint32_t>(n_cnt) * static_cast<std::uint32_t>(K * 2);
            const auto rsrc = __builtin_amdgcn_make_buffer_rsrc(
                const_cast<unsigned char *>(bp), 0, tile_bytes, 0x00020000u);

            float acc[RM][RN]{};
#pragma unroll
            for (int c = 0; c < RN; ++c)
            {
                if (c < n_cnt)
                {
                    const std::uint32_t bb = (static_cast<std::uint32_t>(c) * K + tid) * 2u;
                    uint16_t w[kChunks];
#pragma unroll
                    for (int j = 0; j < kChunks; ++j)
                        w[j] = __builtin_amdgcn_raw_buffer_load_b16(rsrc, bb + static_cast<std::uint32_t>(j) * 512u, 0, 2);
#pragma unroll
                    for (int j = 0; j < kChunks; ++j)
                    {
                        const float bv = decode_fp32x16_weight<WeightDtype>(w[j]);
#pragma unroll
                        for (int r = 0; r < RM; ++r)
                            acc[r][c] += a_reg[r][j] * bv;
                        if constexpr (WeightDtype == SMALL_PROJECTION_WEIGHT_FP16 && RM >= 2)
                            __asm__ volatile("" : "+v"(acc[0][c]), "+v"(acc[1][c]));
                    }
                }
            }

            constexpr int kTot = RM * RN;
#pragma unroll
            for (int base = 0; base < kTot; base += 4)
            {
                if (need_pre)
                    fp32x16_lds_barrier();
#pragma unroll
                for (int s = 0; s < 4; ++s)
                {
                    const int idx = base + s;
                    if (idx < kTot)
                        s_red[static_cast<unsigned>(s) * 256u + tid] = acc[idx / RN][idx % RN];
                }
                fp32x16_lds_barrier();
                need_pre = true;
                const int mi = base + static_cast<int>(wid);
                if (mi < kTot)
                {
                    const int r = mi / RN;
                    const int c = mi % RN;
                    if (active[r] && c < n_cnt)
                    {
                        const float *sp = s_red + wid * 256u;
                        float v = (sp[lane] + sp[lane + 128u]) + (sp[lane + 64u] + sp[lane + 192u]);
                        v = fp32x16_reduce64_exact(v, lane);
                        if (lane == 0u)
                            C[static_cast<size_t>(r) * static_cast<size_t>(N) + static_cast<size_t>(n0 + c)] = v;
                    }
                }
            }
        }
#else
        (void)projections; (void)M; (void)N; (void)row_range;
        __builtin_trap();
#endif
    }

    /**
     * @brief Persistent 512-thread (2 CTAs/CU) 1.00x-HBM2 SLC `K == 2560` pipelined
     *        LDS-B projection for `M in [3..4]` (`BF16`/`FP16`, exact 0-ULP, 0B spills).
     */
    template <SmallProjectionWeightDtype WeightDtype, class Rows, int FixedK = 2560>
    __global__ __launch_bounds__(512, 2)
    void fp32x16_k2560_m4_pipe_slc_kernel(
        llaminar2::FixedFP32x16ProjectionGroup projections,
        int M,
        int N,
        Rows row_range)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int K = FixedK;
        constexpr int kChunks = FixedK / 256;
        constexpr unsigned kQPerCol = static_cast<unsigned>(FixedK / 8);
        static_assert(FixedK > 0 && (FixedK % 256) == 0);
        constexpr int RN = 4;
        constexpr unsigned kThr = 512u;
        constexpr unsigned kNLoad = (RN * kQPerCol + kThr - 1u) / kThr;
        const int batch = static_cast<int>(blockIdx.z);
        const float *A = projections.input(batch);
        const uint16_t *B = projections.weight(batch);
        float *C = projections.output(batch);
        if (!A || !B || !C)
            return;

        // CTA-uniform early exit so all 512 lanes agree before any s_barrier.
        bool any_cta = false;
#pragma unroll
        for (int r = 0; r < 4; ++r)
            any_cta = any_cta || ((r < M) && row_range.rowIsActiveUniform(r));
        const int n_stride = static_cast<int>(gridDim.x) * RN;
        int n0 = static_cast<int>(blockIdx.x) * RN;
        if (!any_cta || n0 >= N)
            return;

        const unsigned tid = static_cast<unsigned>(threadIdx.x);
        const unsigned sg = tid >> 8;
        const unsigned lt = tid & 255u;
        const unsigned wid = lt >> 6;
        const unsigned lane = lt & 63u;
        const int m0 = static_cast<int>(sg) * 2;
        const bool act0 = (m0 < M) && row_range.rowIsActiveUniform(m0);
        const bool act1 = (m0 + 1 < M) && row_range.rowIsActiveUniform(m0 + 1);
        const bool any_sg = act0 || act1;

        float a0[kChunks], a1[kChunks];
#pragma unroll
        for (int j = 0; j < kChunks; ++j)
        {
            const size_t ko = lt + static_cast<unsigned>(j) * 256u;
            a0[j] = act0 ? A[static_cast<size_t>(m0) * K + ko] : 0.0f;
            a1[j] = act1 ? A[static_cast<size_t>(m0 + 1) * K + ko] : 0.0f;
        }

        __shared__ alignas(16) uint16_t s_B[RN * K];
        __shared__ float s_red[2 * 4 * 256];
        auto *sB4 = reinterpret_cast<uint4 *>(s_B);
        float *my_sred = s_red + sg * 1024u;

        auto issue = [&](int nb, Fp32x16SlcU4 out[kNLoad]) __attribute__((always_inline)) {
            const std::uint32_t tot_q = static_cast<std::uint32_t>((N - nb < RN) ? (N - nb) : RN) * kQPerCol;
            const auto *bp = reinterpret_cast<const unsigned char *>(B + static_cast<size_t>(nb) * K);
            const auto rsrc = __builtin_amdgcn_make_buffer_rsrc(
                const_cast<unsigned char *>(bp), 0, tot_q << 4, 0x00020000u);
#pragma unroll
            for (unsigned li = 0u; li < kNLoad; ++li)
            {
                const std::uint32_t q = tid + li * kThr;
                if (q < tot_q)
                    out[li] = __builtin_amdgcn_raw_buffer_load_b128(rsrc, q << 4, 0, 2);
            }
        };

        Fp32x16SlcU4 buf[kNLoad]{};
        issue(n0, buf);
        for (; n0 < N; n0 += n_stride)
        {
            const int n_cnt = (N - n0 < RN) ? (N - n0) : RN;
            const std::uint32_t tot_q = static_cast<std::uint32_t>(n_cnt) * kQPerCol;
#pragma unroll
            for (unsigned li = 0u; li < kNLoad; ++li)
            {
                const std::uint32_t q = tid + li * kThr;
                if (q < tot_q)
                    sB4[q] = make_uint4(buf[li][0], buf[li][1], buf[li][2], buf[li][3]);
            }
            fp32x16_lds_barrier();
            const int n_nxt = n0 + n_stride;
            if (n_nxt < N)
                issue(n_nxt, buf);

            float acc[2][RN]{};
            if (any_sg)
            {
#pragma unroll
                for (int c = 0; c < RN; ++c)
                {
                    if (c < n_cnt)
                    {
                        const uint16_t *col_b = s_B + c * K + lt;
#pragma unroll
                        for (int j = 0; j < kChunks; ++j)
                        {
                            const float bv = decode_fp32x16_weight<WeightDtype>(col_b[j * 256]);
                            acc[0][c] += a0[j] * bv;
                            acc[1][c] += a1[j] * bv;
                        }
                    }
                }
            }

#pragma unroll
            for (int base = 0; base < 2 * RN; base += 4)
            {
#pragma unroll
                for (int s = 0; s < 4; ++s)
                {
                    const int idx = base + s;
                    my_sred[static_cast<unsigned>(s) * 256u + lt] = acc[idx / RN][idx % RN];
                }
                fp32x16_lds_barrier();
                const int mi = base + static_cast<int>(wid);
                const int r = mi / RN;
                const int c = mi % RN;
                if (((r == 0) ? act0 : act1) && c < n_cnt)
                {
                    const float *sp = my_sred + wid * 256u;
                    float v = (sp[lane] + sp[lane + 128u]) + (sp[lane + 64u] + sp[lane + 192u]);
                    v = fp32x16_reduce64_exact(v, lane);
                    if (lane == 0u)
                        C[static_cast<size_t>(m0 + r) * static_cast<size_t>(N) + static_cast<size_t>(n0 + c)] = v;
                }
                if (base + 4 < 2 * RN || n_nxt < N)
                    fp32x16_lds_barrier();
            }
        }
#else
        (void)projections; (void)M; (void)N; (void)row_range;
        __builtin_trap();
#endif
    }

    /**
     * @brief Persistent 1024-thread (1 CTA/CU) single-barrier double-buffered 1.00x-HBM2
     *        SLC `K == 2560` projection for `M in [5..8]` (`BF16`/`FP16`, exact 0-ULP, 0B spills).
     *
     * Four 256-thread subgroups each hold 2 rows of `A` in 20 VGPRs and share a double-buffered
     * `2 x 10 KB` `s_B` (`RN=2`, 640 x `b128` SLC preload) plus double-buffered `s_red` (`32 KB`)
     * so every 2-column tile needs strictly ONE `s_waitcnt lgkmcnt(0); s_barrier`.
     */
    template <SmallProjectionWeightDtype WeightDtype, class Rows, int FixedK = 2560>
    __global__ __launch_bounds__(1024, 1)
    void fp32x16_k2560_m8_1bar_slc_kernel(
        llaminar2::FixedFP32x16ProjectionGroup projections,
        int M,
        int N,
        Rows row_range)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int K = FixedK;
        constexpr int kChunks = FixedK / 256;
        constexpr unsigned kQPerCol = static_cast<unsigned>(FixedK / 8);
        static_assert(FixedK > 0 && (FixedK % 256) == 0);
        constexpr int RN = 2;
        constexpr int kPipe = (WeightDtype == SMALL_PROJECTION_WEIGHT_BF16) ? 2 : 1;
        const int batch = static_cast<int>(blockIdx.z);
        const float *A = projections.input(batch);
        const uint16_t *B = projections.weight(batch);
        float *C = projections.output(batch);
        if (!A || !B || !C)
            return;

        bool any_cta = false;
#pragma unroll
        for (int r = 0; r < 8; ++r)
            any_cta = any_cta || ((r < M) && row_range.rowIsActiveUniform(r));
        const int n_stride = static_cast<int>(gridDim.x) * RN;
        int n0 = static_cast<int>(blockIdx.x) * RN;
        if (!any_cta || n0 >= N)
            return;

        const unsigned tid = static_cast<unsigned>(threadIdx.x);
        const unsigned sg = tid >> 8;
        const unsigned lt = tid & 255u;
        const unsigned wid = lt >> 6;
        const unsigned lane = lt & 63u;
        const int m0 = static_cast<int>(sg) * 2;
        const bool act0 = (m0 < M) && row_range.rowIsActiveUniform(m0);
        const bool act1 = (m0 + 1 < M) && row_range.rowIsActiveUniform(m0 + 1);
        const bool any_sg = act0 || act1;

        float a0[kChunks], a1[kChunks];
#pragma unroll
        for (int j = 0; j < kChunks; ++j)
        {
            const size_t ko = lt + static_cast<unsigned>(j) * 256u;
            a0[j] = act0 ? A[static_cast<size_t>(m0) * K + ko] : 0.0f;
            a1[j] = act1 ? A[static_cast<size_t>(m0 + 1) * K + ko] : 0.0f;
        }

        __shared__ alignas(16) uint16_t s_B[2][RN * K];
        __shared__ float s_red[2][4 * 4 * 256];

        auto issue = [&](int nb) __attribute__((always_inline)) -> Fp32x16SlcU4 {
            const std::uint32_t tq = static_cast<std::uint32_t>((N - nb < RN) ? (N - nb) : RN) * kQPerCol;
            const auto *bp = reinterpret_cast<const unsigned char *>(B + static_cast<size_t>(nb) * K);
            const auto rsrc = __builtin_amdgcn_make_buffer_rsrc(
                const_cast<unsigned char *>(bp), 0, tq << 4, 0x00020000u);
            return (tid < tq) ? __builtin_amdgcn_raw_buffer_load_b128(rsrc, tid << 4, 0, 2)
                              : Fp32x16SlcU4{0u, 0u, 0u, 0u};
        };

        Fp32x16SlcU4 p0 = issue(n0);
        Fp32x16SlcU4 p1{0u, 0u, 0u, 0u};
        if constexpr (kPipe >= 2)
        {
            if (n0 + n_stride < N)
                p1 = issue(n0 + n_stride);
        }
        {
            const std::uint32_t tq0 = static_cast<std::uint32_t>((N - n0 < RN) ? (N - n0) : RN) * kQPerCol;
            if (tid < tq0)
                reinterpret_cast<uint4 *>(s_B[0])[tid] = make_uint4(p0[0], p0[1], p0[2], p0[3]);
        }
        fp32x16_lds_barrier();

        int bi = 0;
        for (; n0 < N; n0 += n_stride)
        {
            const int n_cnt = (N - n0 < RN) ? (N - n0) : RN;
            const int n_nxt = n0 + n_stride;
            if constexpr (kPipe == 1)
            {
                if (n_nxt < N)
                    p0 = issue(n_nxt);
            }
            else
            {
                p0 = p1;
                if (n0 + 2 * n_stride < N)
                    p1 = issue(n0 + 2 * n_stride);
            }
            const uint16_t *curB = s_B[bi];
            float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
            if (any_sg)
            {
                const uint16_t *b0 = curB + lt;
#pragma unroll
                for (int j = 0; j < kChunks; ++j)
                {
                    const float bf = decode_fp32x16_weight<WeightDtype>(b0[j * 256]);
                    c00 += a0[j] * bf;
                    c10 += a1[j] * bf;
                    if constexpr (WeightDtype == SMALL_PROJECTION_WEIGHT_FP16)
                        __asm__ volatile("" : "+v"(c00), "+v"(c10));
                }
                if (n_cnt > 1)
                {
                    const uint16_t *b1 = curB + K + lt;
#pragma unroll
                    for (int j = 0; j < kChunks; ++j)
                    {
                        const float bf = decode_fp32x16_weight<WeightDtype>(b1[j * 256]);
                        c01 += a0[j] * bf;
                        c11 += a1[j] * bf;
                        if constexpr (WeightDtype == SMALL_PROJECTION_WEIGHT_FP16)
                            __asm__ volatile("" : "+v"(c01), "+v"(c11));
                    }
                }
            }
            float *ms = s_red[bi] + sg * 1024u;
            ms[0u * 256u + lt] = c00;
            ms[1u * 256u + lt] = c01;
            ms[2u * 256u + lt] = c10;
            ms[3u * 256u + lt] = c11;
            if (n_nxt < N)
            {
                const std::uint32_t tqn = static_cast<std::uint32_t>((N - n_nxt < RN) ? (N - n_nxt) : RN) * kQPerCol;
                if (tid < tqn)
                    reinterpret_cast<uint4 *>(s_B[bi ^ 1])[tid] = make_uint4(p0[0], p0[1], p0[2], p0[3]);
            }
            fp32x16_lds_barrier();
            const int r = static_cast<int>(wid >> 1);
            const int c = static_cast<int>(wid & 1u);
            if (((r == 0) ? act0 : act1) && c < n_cnt)
            {
                const float *sp = ms + wid * 256u;
                float v = (sp[lane] + sp[lane + 128u]) + (sp[lane + 64u] + sp[lane + 192u]);
                v = fp32x16_reduce64_exact(v, lane);
                if (lane == 0u)
                    C[static_cast<size_t>(m0 + r) * static_cast<size_t>(N) + static_cast<size_t>(n0 + c)] = v;
            }
            bi ^= 1;
        }
#else
        (void)projections; (void)M; (void)N; (void)row_range;
        __builtin_trap();
#endif
    }

    /**
     * @brief Persistent 1024-thread (1 CTA/CU) single-pass 1.00x-HBM2 SLC `K == 2560`
     *        projection for `M in [9..16]` (`BF16`/`FP16`, exact 0-ULP, 0B spills).
     *
     * Four 256-thread subgroups each hold 4 rows of `A` in 40 VGPRs and retire `RN=2`
     * columns per double-buffered `s_B` preload one column at a time (only 4 live
     * accumulators -> `<= 64` VGPRs, zero register spills) with 2-stage LDS read-ahead.
     */
    template <SmallProjectionWeightDtype WeightDtype, class Rows, int FixedK = 2560>
    __global__ __launch_bounds__(1024, 1)
    void fp32x16_k2560_m16_1pass_slc_kernel(
        llaminar2::FixedFP32x16ProjectionGroup projections,
        int M,
        int N,
        Rows row_range)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int K = FixedK;
        constexpr int kChunks = FixedK / 256;
        constexpr unsigned kQPerCol = static_cast<unsigned>(FixedK / 8);
        static_assert(FixedK > 0 && (FixedK % 512) == 0);
        constexpr int RN = 2;
        const int batch = static_cast<int>(blockIdx.z);
        const float *A = projections.input(batch);
        const uint16_t *B = projections.weight(batch);
        float *C = projections.output(batch);
        if (!A || !B || !C)
            return;

        const bool empty_lo = row_range.template nativeTile<8>(0, M).empty();
        const bool empty_hi = (M <= 8) || row_range.template nativeTile<8>(8, M).empty();
        const int n_stride = static_cast<int>(gridDim.x) * RN;
        int n0 = static_cast<int>(blockIdx.x) * RN;
        if ((empty_lo && empty_hi) || n0 >= N)
            return;

        const unsigned tid = static_cast<unsigned>(threadIdx.x);
        const unsigned sg = tid >> 8;
        const unsigned lt = tid & 255u;
        const unsigned wid = lt >> 6;
        const unsigned lane = lt & 63u;
        const int m0 = static_cast<int>(__builtin_amdgcn_readfirstlane(sg)) * 4;
        const auto sg_tile = row_range.template nativeTile<4>(m0, M);
        unsigned act_mask = 0u;
#pragma unroll
        for (int r = 0; r < 4; ++r)
        {
            if (sg_tile.contains(r))
                act_mask |= (1u << static_cast<unsigned>(r));
        }
        act_mask = __builtin_amdgcn_readfirstlane(act_mask);

        float a0[kChunks], a1[kChunks], a2[kChunks], a3[kChunks];
#pragma unroll
        for (int j = 0; j < kChunks; ++j)
        {
            const size_t ko = lt + static_cast<unsigned>(j) * 256u;
            a0[j] = (act_mask & 1u) ? A[static_cast<size_t>(m0 + 0) * K + ko] : 0.0f;
            a1[j] = (act_mask & 2u) ? A[static_cast<size_t>(m0 + 1) * K + ko] : 0.0f;
            a2[j] = (act_mask & 4u) ? A[static_cast<size_t>(m0 + 2) * K + ko] : 0.0f;
            a3[j] = (act_mask & 8u) ? A[static_cast<size_t>(m0 + 3) * K + ko] : 0.0f;
        }

        __shared__ alignas(16) uint16_t s_B[2][RN * K];
        __shared__ float s_red[2][4 * 4 * 256];

        auto issue = [&](int nb) __attribute__((always_inline)) -> Fp32x16SlcU4 {
            const std::uint32_t tq = static_cast<std::uint32_t>((N - nb < RN) ? (N - nb) : RN) * kQPerCol;
            const auto *bp = reinterpret_cast<const unsigned char *>(B + static_cast<size_t>(nb) * K);
            const auto rsrc = __builtin_amdgcn_make_buffer_rsrc(
                const_cast<unsigned char *>(bp), 0, tq << 4, 0x00020000u);
            return (tid < tq) ? __builtin_amdgcn_raw_buffer_load_b128(rsrc, tid << 4, 0, 2)
                              : Fp32x16SlcU4{0u, 0u, 0u, 0u};
        };

        Fp32x16SlcU4 p0 = issue(n0);
        {
            const std::uint32_t tq0 = static_cast<std::uint32_t>((N - n0 < RN) ? (N - n0) : RN) * kQPerCol;
            if (tid < tq0)
                reinterpret_cast<uint4 *>(s_B[0])[tid] = make_uint4(p0[0], p0[1], p0[2], p0[3]);
        }
        fp32x16_lds_barrier();

        int bi = 0;
        int rb = 0;
#pragma unroll 1
        for (; n0 < N; n0 += n_stride)
        {
            const int n_cnt = (N - n0 < RN) ? (N - n0) : RN;
            const int n_nxt = n0 + n_stride;
            if (n_nxt < N)
                p0 = issue(n_nxt);
            const uint16_t *curB = s_B[bi];
            auto do_col = [&](int c, bool is_last) __attribute__((always_inline)) {
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                if (act_mask != 0u && c < n_cnt)
                {
                    const uint16_t *bc = curB + c * K + lt;
                    if constexpr (WeightDtype == SMALL_PROJECTION_WEIGHT_BF16)
                    {
                        uint16_t b0 = bc[0];
                        uint16_t b1 = bc[256];
#pragma unroll
                        for (int j = 0; j < kChunks; j += 2)
                        {
                            const float f0 = bf16_bits_to_float(b0);
                            if (j + 2 < kChunks)
                                b0 = bc[(j + 2) * 256];
                            c0 += a0[j] * f0;
                            c1 += a1[j] * f0;
                            c2 += a2[j] * f0;
                            c3 += a3[j] * f0;
                            __asm__ volatile("" : "+v"(c0), "+v"(c1), "+v"(c2), "+v"(c3));
                            const float f1 = bf16_bits_to_float(b1);
                            if (j + 3 < kChunks)
                                b1 = bc[(j + 3) * 256];
                            c0 += a0[j + 1] * f1;
                            c1 += a1[j + 1] * f1;
                            c2 += a2[j + 1] * f1;
                            c3 += a3[j + 1] * f1;
                            __asm__ volatile("" : "+v"(c0), "+v"(c1), "+v"(c2), "+v"(c3));
                        }
                    }
                    else
                    {
                        uint16_t b_cur = bc[0];
#pragma unroll
                        for (int j = 0; j < kChunks; ++j)
                        {
                            const float f0 = fp16_bits_to_float(b_cur);
                            if (j + 1 < kChunks)
                                b_cur = bc[(j + 1) * 256];
                            c0 += a0[j] * f0;
                            c1 += a1[j] * f0;
                            c2 += a2[j] * f0;
                            c3 += a3[j] * f0;
                            __asm__ volatile("" : "+v"(c0), "+v"(c1), "+v"(c2), "+v"(c3));
                        }
                    }
                }
                float *ms = s_red[rb] + sg * 1024u;
                ms[0u * 256u + lt] = c0;
                ms[1u * 256u + lt] = c1;
                ms[2u * 256u + lt] = c2;
                ms[3u * 256u + lt] = c3;
                if (is_last && n_nxt < N)
                {
                    const std::uint32_t tqn = static_cast<std::uint32_t>((N - n_nxt < RN) ? (N - n_nxt) : RN) * kQPerCol;
                    if (tid < tqn)
                        reinterpret_cast<uint4 *>(s_B[bi ^ 1])[tid] = make_uint4(p0[0], p0[1], p0[2], p0[3]);
                }
                fp32x16_lds_barrier();
                if (((act_mask >> wid) & 1u) != 0u && c < n_cnt)
                {
                    const float *sp = ms + wid * 256u;
                    float v = (sp[lane] + sp[lane + 128u]) + (sp[lane + 64u] + sp[lane + 192u]);
                    v = fp32x16_reduce64_exact(v, lane);
                    if (lane == 0u)
                        C[static_cast<size_t>(m0 + static_cast<int>(wid)) * static_cast<size_t>(N) + static_cast<size_t>(n0 + c)] = v;
                }
                rb ^= 1;
            };
            do_col(0, false);
            do_col(1, true);
            bi ^= 1;
        }
#else
        (void)projections; (void)M; (void)N; (void)row_range;
        __builtin_trap();
#endif
    }

    template <SmallProjectionWeightDtype WeightDtype, int RM, int RN, int BATCH, int MB, class Rows>
    __global__ __launch_bounds__(SMALL_N_FP32_BLOCK, MB)
    void fp32x16_tiled_batched_projection_kernel(
        llaminar2::FixedFP32x16ProjectionGroup projections,
        int M,
        int N,
        int K,
        Rows row_range)
    {
        static_assert(WeightDtype == SMALL_PROJECTION_WEIGHT_FP16 ||
                      WeightDtype == SMALL_PROJECTION_WEIGHT_BF16);
        static_assert((RM * RN) % BATCH == 0 && BATCH % 4 == 0);
        const int n_tiles = static_cast<int>(gridDim.x);
        const int m_tiles = static_cast<int>(gridDim.y);
        const int linear = static_cast<int>(blockIdx.y) * n_tiles + static_cast<int>(blockIdx.x);
        constexpr int kGroupN = 4;
        const int tpg = kGroupN * m_tiles;
        const int g = linear / tpg;
        const int rem = linear - g * tpg;
        const int gn = (n_tiles - g * kGroupN < kGroupN) ? (n_tiles - g * kGroupN) : kGroupN;
        const int n0 = (g * kGroupN + (rem % gn)) * RN;
        const int m0 = (rem / gn) * RM;
        const int batch = static_cast<int>(blockIdx.z);
        if (m0 >= M || n0 >= N)
            return;

        bool active[RM];
        bool any_active = false;
        bool all_rows_active = true;
#pragma unroll
        for (int r = 0; r < RM; ++r)
        {
            const int mr = m0 + r;
            const bool a = (mr < M) && row_range.rowIsActiveUniform(mr);
            active[r] = a;
            any_active = any_active || a;
            all_rows_active = all_rows_active && a;
        }
        if (!any_active)
            return;

        const float *A = projections.input(batch);
        const uint16_t *B = projections.weight(batch);
        float *C = projections.output(batch);
        if (!A || !B || !C)
            return;

        const int tid = static_cast<int>(threadIdx.x);
        const int n_cnt = (N - n0 < RN) ? (N - n0) : RN;
        const bool full = all_rows_active && (n_cnt == RN);

        float acc[RM][RN];
#pragma unroll
        for (int r = 0; r < RM; ++r)
#pragma unroll
            for (int c = 0; c < RN; ++c)
                acc[r][c] = 0.0f;

        if (full)
        {
            const float *a_ptrs[RM];
            const uint16_t *b_ptrs[RN];
#pragma unroll
            for (int r = 0; r < RM; ++r)
                a_ptrs[r] = A + static_cast<size_t>(m0 + r) * static_cast<size_t>(K);
#pragma unroll
            for (int c = 0; c < RN; ++c)
                b_ptrs[c] = B + static_cast<size_t>(n0 + c) * static_cast<size_t>(K);

            if (tid < K)
            {
                float av[RM], bv[RN];
#pragma unroll
                for (int r = 0; r < RM; ++r)
                    av[r] = a_ptrs[r][tid];
#pragma unroll
                for (int c = 0; c < RN; ++c)
                {
                    const uint16_t bits = b_ptrs[c][tid];
                    if constexpr (WeightDtype == SMALL_PROJECTION_WEIGHT_BF16)
                        bv[c] = bf16_bits_to_float(bits);
                    else
                        bv[c] = fp16_bits_to_float(bits);
                }
                for (int k = tid + SMALL_N_FP32_BLOCK; k < K; k += SMALL_N_FP32_BLOCK)
                {
                    float av_n[RM], bv_n[RN];
#pragma unroll
                    for (int r = 0; r < RM; ++r)
                        av_n[r] = a_ptrs[r][k];
#pragma unroll
                    for (int c = 0; c < RN; ++c)
                    {
                        const uint16_t bits = b_ptrs[c][k];
                        if constexpr (WeightDtype == SMALL_PROJECTION_WEIGHT_BF16)
                            bv_n[c] = bf16_bits_to_float(bits);
                        else
                            bv_n[c] = fp16_bits_to_float(bits);
                    }
#pragma unroll
                    for (int r = 0; r < RM; ++r)
#pragma unroll
                        for (int c = 0; c < RN; ++c)
                            acc[r][c] += av[r] * bv[c];
#pragma unroll
                    for (int r = 0; r < RM; ++r)
                        av[r] = av_n[r];
#pragma unroll
                    for (int c = 0; c < RN; ++c)
                        bv[c] = bv_n[c];
                }
#pragma unroll
                for (int r = 0; r < RM; ++r)
#pragma unroll
                    for (int c = 0; c < RN; ++c)
                        acc[r][c] += av[r] * bv[c];
            }
        }
        else
        {
            for (int k = tid; k < K; k += SMALL_N_FP32_BLOCK)
            {
                float av[RM], bv[RN];
#pragma unroll
                for (int r = 0; r < RM; ++r)
                    av[r] = active[r] ? A[static_cast<size_t>(m0 + r) * static_cast<size_t>(K) + static_cast<size_t>(k)] : 0.0f;
#pragma unroll
                for (int c = 0; c < RN; ++c)
                {
                    if (c < n_cnt)
                    {
                        const uint16_t bits = B[static_cast<size_t>(n0 + c) * static_cast<size_t>(K) + static_cast<size_t>(k)];
                        if constexpr (WeightDtype == SMALL_PROJECTION_WEIGHT_BF16)
                            bv[c] = bf16_bits_to_float(bits);
                        else
                            bv[c] = fp16_bits_to_float(bits);
                    }
                    else
                        bv[c] = 0.0f;
                }
#pragma unroll
                for (int r = 0; r < RM; ++r)
#pragma unroll
                    for (int c = 0; c < RN; ++c)
                        acc[r][c] += av[r] * bv[c];
            }
        }

        __shared__ float sh[BATCH][SMALL_N_FP32_BLOCK];
        constexpr int TOTAL = RM * RN;
#if defined(__GFX9__)
        const int wave = tid >> 6;
        const int lane = tid & 63;
        constexpr int PER_WAVE = BATCH / 4;
#pragma unroll
        for (int base = 0; base < TOTAL; base += BATCH)
        {
#pragma unroll
            for (int b = 0; b < BATCH; ++b)
            {
                const int idx = base + b;
                sh[b][tid] = acc[idx / RN][idx % RN];
            }
            asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#pragma unroll
            for (int pw = 0; pw < PER_WAVE; ++pw)
            {
                const int b = wave * PER_WAVE + pw;
                const int idx = base + b;
                const int r = idx / RN;
                const int c = idx % RN;
                if (active[r] && c < n_cnt)
                {
                    const float left = sh[b][lane] + sh[b][lane + 128];
                    const float right = sh[b][lane + 64] + sh[b][lane + 192];
                    float v = left + right;
#pragma unroll
                    for (unsigned stride = 32; stride; stride >>= 1)
                    {
                        const float partner = __shfl_down(v, stride, 64);
                        if (lane < stride)
                            v += partner;
                    }
                    if (lane == 0)
                        C[static_cast<size_t>(m0 + r) * static_cast<size_t>(N) + static_cast<size_t>(n0 + c)] = v;
                }
            }
            if (base + BATCH < TOTAL)
                __syncthreads();
        }
#else
        const int wave32 = tid >> 5;
        const int lane32 = tid & 31;
#pragma unroll
        for (int base = 0; base < TOTAL; base += BATCH)
        {
#pragma unroll
            for (int b = 0; b < BATCH; ++b)
            {
                const int idx = base + b;
                sh[b][tid] = acc[idx / RN][idx % RN];
            }
            __syncthreads();
#pragma unroll
            for (int b = wave32; b < BATCH; b += 8)
            {
                const int idx = base + b;
                const int r = idx / RN;
                const int c = idx % RN;
                if (active[r] && c < n_cnt)
                {
                    const float v0 = (sh[b][lane32] + sh[b][lane32 + 128]) + (sh[b][lane32 + 64] + sh[b][lane32 + 192]);
                    const float v1 = (sh[b][lane32 + 32] + sh[b][lane32 + 160]) + (sh[b][lane32 + 96] + sh[b][lane32 + 224]);
                    float v = v0 + v1;
#pragma unroll
                    for (unsigned stride = 16; stride; stride >>= 1)
                    {
                        const float partner = __shfl_down(v, stride, 32);
                        if (lane32 < stride)
                            v += partner;
                    }
                    if (lane32 == 0)
                        C[static_cast<size_t>(m0 + r) * static_cast<size_t>(N) + static_cast<size_t>(n0 + c)] = v;
                }
            }
            if (base + BATCH < TOTAL)
                __syncthreads();
        }
#endif
    }

    /**
     * @brief Double-buffered LDS-tiled FP32x16 (BF16/FP16) projection with exact 256-lane order.
     * @tparam WeightDtype Validated original FP16 or BF16 source encoding.
     * @tparam RM Rows owned per CTA (must be a multiple of 4).
     * @tparam RN Columns owned per CTA (must be a multiple of 8).
     * @tparam MB Minimum workgroups per CU.
     * @tparam Rows Device-owned live-row selection policy.
     *
     * Loads 256-element K tiles via 128-bit coalesced `float4` (A) and `uint4` (B, 8 elements)
     * into double-buffered LDS, then every lane `tid` accumulates `k = tid + 256*j` in exact
     * ascending order and reduces via the canonical `reduceFloating256` tree. Inactive rows
     * perform zero global loads or stores.
     */
    template <SmallProjectionWeightDtype WeightDtype, int RM, int RN, int MB, class Rows>
#if defined(__GFX9__)
    __global__ __launch_bounds__(SMALL_N_FP32_BLOCK, MB)
#else
    __global__ __launch_bounds__(SMALL_N_FP32_BLOCK, MB > 2 ? 2 : MB)
#endif
    void fp32x16_lds_tiled_batched_projection_kernel(
        llaminar2::FixedFP32x16ProjectionGroup projections,
        int M,
        int N,
        int K,
        Rows row_range)
    {
        static_assert(WeightDtype == SMALL_PROJECTION_WEIGHT_FP16 ||
                      WeightDtype == SMALL_PROJECTION_WEIGHT_BF16);
        static_assert((RM % 4) == 0 && (RN % 8) == 0);
        const int n0 = static_cast<int>(blockIdx.x) * RN;
        const int m0 = static_cast<int>(blockIdx.y) * RM;
        const int batch = static_cast<int>(blockIdx.z);
        if (m0 >= M || n0 >= N)
            return;

        bool active[RM];
        bool any_active = false;
        bool all_rows_active = true;
#pragma unroll
        for (int r = 0; r < RM; ++r)
        {
            const int mr = m0 + r;
            const bool a = (mr < M) && row_range.rowIsActiveUniform(mr);
            active[r] = a;
            any_active = any_active || a;
            all_rows_active = all_rows_active && a;
        }
        if (!any_active)
            return;

        const float *A = projections.input(batch);
        const uint16_t *B = projections.weight(batch);
        float *C = projections.output(batch);
        if (!A || !B || !C)
            return;

        const int tid = static_cast<int>(threadIdx.x);
        const int n_cnt = (N - n0 < RN) ? (N - n0) : RN;
        const bool n_full = (n_cnt == RN);

        __shared__ __align__(16) float sA[2][RM][SMALL_N_FP32_BLOCK];
        __shared__ __align__(16) uint16_t sB[2][RN][SMALL_N_FP32_BLOCK];

        float4 a_buf[RM / 4];
        uint4 b_buf[RN / 8];
        auto issue = [&](int kb) __attribute__((always_inline)) {
#pragma unroll
            for (int p = 0; p < RM / 4; ++p)
            {
                const int idx = p * SMALL_N_FP32_BLOCK + tid;
                const int r = idx >> 6;
                const int v = idx & 63;
                a_buf[p] = (all_rows_active || active[r])
                    ? reinterpret_cast<const float4 *>(A + static_cast<size_t>(m0 + r) * static_cast<size_t>(K) + kb)[v]
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
#pragma unroll
            for (int p = 0; p < RN / 8; ++p)
            {
                const int idx = p * SMALL_N_FP32_BLOCK + tid;
                const int c = idx >> 5;
                const int v = idx & 31;
                b_buf[p] = (n_full || c < n_cnt)
                    ? reinterpret_cast<const uint4 *>(B + static_cast<size_t>(n0 + c) * static_cast<size_t>(K) + kb)[v]
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        };
        auto stage = [&](int buf) __attribute__((always_inline)) {
#pragma unroll
            for (int p = 0; p < RM / 4; ++p)
            {
                const int idx = p * SMALL_N_FP32_BLOCK + tid;
                const int r = idx >> 6;
                const int v = idx & 63;
                reinterpret_cast<float4 *>(sA[buf][r])[v] = a_buf[p];
            }
#pragma unroll
            for (int p = 0; p < RN / 8; ++p)
            {
                const int idx = p * SMALL_N_FP32_BLOCK + tid;
                const int c = idx >> 5;
                const int v = idx & 31;
                reinterpret_cast<uint4 *>(sB[buf][c])[v] = b_buf[p];
            }
        };

        float acc[RM][RN];
#pragma unroll
        for (int r = 0; r < RM; ++r)
#pragma unroll
            for (int c = 0; c < RN; ++c)
                acc[r][c] = 0.0f;

        issue(0);
        stage(0);
        __syncthreads();
        int cur = 0;
#pragma unroll 1
        for (int kb = 0; kb < K; kb += SMALL_N_FP32_BLOCK)
        {
            const bool has_next = (kb + SMALL_N_FP32_BLOCK < K);
            if (has_next)
                issue(kb + SMALL_N_FP32_BLOCK);
            float av[RM], bv[RN];
#pragma unroll
            for (int r = 0; r < RM; ++r)
                av[r] = sA[cur][r][tid];
#pragma unroll
            for (int c = 0; c < RN; ++c)
            {
                const uint16_t bits = sB[cur][c][tid];
                if constexpr (WeightDtype == SMALL_PROJECTION_WEIGHT_BF16)
                    bv[c] = bf16_bits_to_float(bits);
                else
                    bv[c] = fp16_bits_to_float(bits);
            }
#pragma unroll
            for (int r = 0; r < RM; ++r)
#pragma unroll
                for (int c = 0; c < RN; ++c)
                    acc[r][c] += av[r] * bv[c];
            if (has_next)
            {
                cur ^= 1;
                stage(cur);
                __syncthreads();
            }
        }

        // Reuse sA[0] (RM * 256 floats >= 4 * 256 floats) for exact reduceFloating256.
        __syncthreads();
        float *red = &sA[0][0][0];
        constexpr int TOTAL = RM * RN;
#if defined(__GFX9__)
        const int wave = tid >> 6;
        const int lane = tid & 63;
        for (int base = 0; base < TOTAL; base += 4)
        {
#pragma unroll
            for (int b = 0; b < 4; ++b)
            {
                const int idx = base + b;
                red[b * SMALL_N_FP32_BLOCK + tid] = acc[idx / RN][idx % RN];
            }
            asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
            const int idx = base + wave;
            const int r = idx / RN;
            const int c = idx % RN;
            if (active[r] && c < n_cnt)
            {
                const float left = red[wave * SMALL_N_FP32_BLOCK + lane] +
                                   red[wave * SMALL_N_FP32_BLOCK + lane + 128];
                const float right = red[wave * SMALL_N_FP32_BLOCK + lane + 64] +
                                    red[wave * SMALL_N_FP32_BLOCK + lane + 192];
                float v = left + right;
#pragma unroll
                for (unsigned stride = 32; stride; stride >>= 1)
                {
                    const float partner = __shfl_down(v, stride, 64);
                    if (lane < stride)
                        v += partner;
                }
                if (lane == 0)
                    C[static_cast<size_t>(m0 + r) * static_cast<size_t>(N) + static_cast<size_t>(n0 + c)] = v;
            }
            if (base + 4 < TOTAL)
                __syncthreads();
        }
#else
        const int wave32 = tid >> 5;
        const int lane32 = tid & 31;
        for (int base = 0; base < TOTAL; base += 4)
        {
#pragma unroll
            for (int b = 0; b < 4; ++b)
            {
                const int idx = base + b;
                red[b * SMALL_N_FP32_BLOCK + tid] = acc[idx / RN][idx % RN];
            }
            __syncthreads();
            if (wave32 < 4)
            {
                const int idx = base + wave32;
                const int r = idx / RN;
                const int c = idx % RN;
                if (active[r] && c < n_cnt)
                {
                    const float v0 = (red[wave32 * SMALL_N_FP32_BLOCK + lane32] +
                                      red[wave32 * SMALL_N_FP32_BLOCK + lane32 + 128]) +
                                     (red[wave32 * SMALL_N_FP32_BLOCK + lane32 + 64] +
                                      red[wave32 * SMALL_N_FP32_BLOCK + lane32 + 192]);
                    const float v1 = (red[wave32 * SMALL_N_FP32_BLOCK + lane32 + 32] +
                                      red[wave32 * SMALL_N_FP32_BLOCK + lane32 + 160]) +
                                     (red[wave32 * SMALL_N_FP32_BLOCK + lane32 + 96] +
                                      red[wave32 * SMALL_N_FP32_BLOCK + lane32 + 224]);
                    float v = v0 + v1;
#pragma unroll
                    for (unsigned stride = 16; stride; stride >>= 1)
                    {
                        const float partner = __shfl_down(v, stride, 32);
                        if (lane32 < stride)
                            v += partner;
                    }
                    if (lane32 == 0)
                        C[static_cast<size_t>(m0 + r) * static_cast<size_t>(N) + static_cast<size_t>(n0 + c)] = v;
                }
            }
            if (base + 4 < TOTAL)
                __syncthreads();
        }
#endif
    }

    /**
     * @brief Reuse at most128 column CTAs for explicitly scoped FP32/native16 work.
     * @tparam WeightDtype Original FP16 or BF16 source encoding.
     * @param projections Immutable input/weight/output addresses, one set per batch.
     * @param M Admitted physical rows; the device publication decides live work.
     * @param N Independent output columns, each retaining its original dot/tree.
     * @param K Original reduction width, with unchanged256-lane K ownership.
     * @param row_range Typed execution-owned row/ranking demand publication.
     *
     * Inactive rows return uniformly before operand reads. Active CTAs visit only
     * their own columns; no partial sum crosses a column or CTA. The reducer's
     * final wave reads scratch without a closing CTA barrier, so every continuing
     * CTA explicitly retires those reads before reusing the same LDS bank. The
     * subtraction guard proves the next signed addition remains below N.
     * Ordinary prefix/request and unscoped programs retain the original kernel.
     */
    template<SmallProjectionWeightDtype WeightDtype>
    __global__ __launch_bounds__(SMALL_N_FP32_BLOCK)
        void fp32x16_scoped_projection_columns_kernel(
            llaminar2::FixedFP32x16ProjectionGroup projections,
            int M,
            int N,
            int K,
            llaminar2::FloatingProjectionRows row_range)
    {
        static_assert(WeightDtype == SMALL_PROJECTION_WEIGHT_FP16 ||
                      WeightDtype == SMALL_PROJECTION_WEIGHT_BF16);
        int n = static_cast<int>(blockIdx.x);
        const int m = static_cast<int>(blockIdx.y);
        const int batch = static_cast<int>(blockIdx.z);
        if (!row_range.rowIsActiveUniform(m) || n >= N)
            return;

        const float *A = projections.input(batch);
        const uint16_t *B = projections.weight(batch);
        float *C = projections.output(batch);
        if (!A || !B || !C)
            return;

        __shared__ float scratch[SMALL_N_FP32_BLOCK];
        const int column_stride = static_cast<int>(gridDim.x);
        for (;;)
        {
            float sum = 0.0f;
            for (int k = static_cast<int>(threadIdx.x); k < K; k += SMALL_N_FP32_BLOCK)
            {
                const uint16_t weight_bits =
                    B[static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(k)];
                float weight;
                if constexpr (WeightDtype == SMALL_PROJECTION_WEIGHT_BF16)
                    weight = bf16_bits_to_float(weight_bits);
                else
                    weight = fp16_bits_to_float(weight_bits);
                const size_t activation_index =
                    static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k);
                const float activation = A[activation_index];
                sum += activation * weight;
            }
            const float reduced = reduceFloating256(sum, scratch);
            if (threadIdx.x == 0)
                C[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] = reduced;

            if (N - n <= column_stride)
                break;
            // All256 lanes retire the previous column's LDS reads before overwrite.
            __syncthreads();
            n += column_stride;
        }
    }

    /**
     * @brief Adjacent canonical lanes share one packed load, retaining their sums.
     *
     * Two independent logical lane sums per physical thread preserve stride256.
     * Packed aligned operand words cut memory instructions. Scalar edge loads
     * cover odd alignment/K without changing either accumulator. The first two
     * reduction levels use shared memory; the remaining wave64 tree is identical
     * on the configured gfx906 production target.
     * @param ap Device array of physical-half activation owners.
     * @param bp Device array of physical-half weight owners.
     * @param cp Device array of FP32 result owners.
     * @tparam FixedK Measured model widths specialize address/loop bounds; zero retains arbitrary K.
     * @param m Admitted physical rows. @param n Output columns. @param runtime_k Reduction width.
     * @param rows Device-owned live-row range, resolved before any operand load.
     */
    template<int FixedK, class Rows>
    __global__ __launch_bounds__(128)
    void fp16_packed_batched_projection_kernel(
        const float *const *ap,
        const float *const *bp,
        float *const *cp,
        int m,
        int n,
        int runtime_k,
        Rows rows)
    {
        const int k = FixedK ? FixedK : runtime_k;
        const int col = static_cast<int>(blockIdx.x);
        const int row = static_cast<int>(blockIdx.y);
        const int lane = static_cast<int>(threadIdx.x);
        if (!rows.rowIsActiveUniform(row) || col >= n)
            return;

        const auto *a = reinterpret_cast<const uint16_t *>(ap[blockIdx.z]);
        const auto *b = reinterpret_cast<const uint16_t *>(bp[blockIdx.z]);
        float *c = cp[blockIdx.z];
        if (!a || !b || !c)
            return;
        a += static_cast<size_t>(row) * k;
        b += static_cast<size_t>(col) * k;
        const bool packed =
            ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) & 3u) == 0;

        // Physical lane i carries the original independent logical lanes 2i
        // and 2i+1. Combining their products before reduction would change MTP.
        float first = 0.0f;
        float second = 0.0f;
        int j = 2 * lane;
    #pragma unroll
        for (; j + 1 < k; j += SMALL_N_FP32_BLOCK)
        {
            uint32_t aw;
            uint32_t bw;
            if (packed)
            {
                aw = *reinterpret_cast<const uint32_t *>(a + j);
                bw = *reinterpret_cast<const uint32_t *>(b + j);
            }
            else
            {
                aw = uint32_t(a[j]) | (uint32_t(a[j + 1]) << 16);
                bw = uint32_t(b[j]) | (uint32_t(b[j + 1]) << 16);
            }
            const float w0 = fp16_bits_to_float(uint16_t(bw));
            const float w1 = fp16_bits_to_float(uint16_t(bw >> 16));
            first += fp16_bits_to_float(uint16_t(aw)) * w0;
            second += fp16_bits_to_float(uint16_t(aw >> 16)) * w1;
        }
        if (j < k)
            first += fp16_bits_to_float(a[j]) * fp16_bits_to_float(b[j]);

        // Publish every original lane sum before changing ownership. The first
        // two levels join offsets128 and64; the last wave retains offsets32..1.
        __shared__ float scratch[SMALL_N_FP32_BLOCK];
        scratch[2 * lane] = first;
        scratch[2 * lane + 1] = second;
        __syncthreads();
        float value = scratch[lane] + scratch[lane + 128];
        scratch[lane] = value;
        __syncthreads();
        if (lane < 64)
        {
            value += scratch[lane + 64];
            for (int stride = 32; stride > 0; stride >>= 1)
                value += __shfl_down(value, stride, 64);
            if (lane == 0)
                c[static_cast<size_t>(row) * n + col] = value;
        }
    }


    /**
     * @brief Fuse ragged half projections while retaining each original FP32 operation.
     *
     * The compact column grid selects immutable bindings directly from kernel
     * arguments. There is no device pointer publication, padding, new workspace,
     * or changed reduction partition. Inactive rows retire before operand loads.
     * @tparam FixedK Measured width specialization; zero admits arbitrary K.
     * @param g Validated borrowed input/weight/output owners and column ends.
     * @param runtime_k Positive reduction width. @param rows Device-live row authority.
     */
    template<int FixedK, class Rows>
    __global__ __launch_bounds__(128)
    void short_half_projection_group_kernel(
        llaminar2::FixedHalfProjectionGroup g, int runtime_k,
        Rows rows)
    {
        const int k = FixedK ? FixedK : runtime_k;
        const int row = blockIdx.y, flat = blockIdx.x, lane = threadIdx.x;
        if (!rows.rowIsActiveUniform(row)) return;
        int p = 0;
        while (flat >= g.columnEnd(p)) ++p;
        const int first_column = p ? g.columnEnd(p - 1) : 0;
        const int col = flat - first_column, n = g.columnEnd(p) - first_column;
        const uint16_t *a = g.input() + size_t(row) * k;
        const uint16_t *b = g.weight(p) + size_t(col) * k;
        const bool packed = ((reinterpret_cast<uintptr_t>(a) |
                              reinterpret_cast<uintptr_t>(b)) & 3u) == 0;
        float first = 0.0f, second = 0.0f;
        int j = 2 * lane;
    #pragma unroll
        for (; j + 1 < k; j += 256)
        {
            uint32_t aw, bw;
            if (packed)
            {
                aw = *reinterpret_cast<const uint32_t *>(a + j);
                bw = *reinterpret_cast<const uint32_t *>(b + j);
            }
            else
            {
                aw = uint32_t(a[j]) | (uint32_t(a[j + 1]) << 16);
                bw = uint32_t(b[j]) | (uint32_t(b[j + 1]) << 16);
            }
            const float w0 = fp16_bits_to_float(uint16_t(bw));
            const float w1 = fp16_bits_to_float(uint16_t(bw >> 16));
            first += fp16_bits_to_float(uint16_t(aw)) * w0;
            second += fp16_bits_to_float(uint16_t(aw >> 16)) * w1;
        }
        if (j < k) first += fp16_bits_to_float(a[j]) * fp16_bits_to_float(b[j]);

        // Each physical lane retains two independent original sums. Publish
        // them before the unchanged 128/64 and final wave64 reduction edges.
        __shared__ float scratch[256];
        scratch[2 * lane] = first;
        scratch[2 * lane + 1] = second;
        __syncthreads();
        float value = scratch[lane] + scratch[lane + 128];
        scratch[lane] = value;
        __syncthreads();
        if (lane < 64)
        {
            value += scratch[lane + 64];
            for (int stride = 32; stride > 0; stride >>= 1)
                value += __shfl_down(value, stride, 64);
            if (lane == 0) g.output(p)[size_t(row) * n + col] = value;
        }
    }

    /**
     * @brief Fixed-order fused SwiGLU plus floating down projection.
     *
     * MTP shared-expert verifier rows publish the result of `down(swiglu(g,u))`
     * into live state. This kernel keeps serial M=1 and runtime grouped rows on
     * the same HIP code path: one block owns one output element, every thread
     * walks a deterministic strided K subsequence, and the block reduction tree
     * is identical for all M values.
     */
    template<class Rows>
    __global__ __launch_bounds__(SMALL_N_FP32_BLOCK)
        void floating_swiglu_down_projection_kernel(
            const float *__restrict__ gate,
            const float *__restrict__ up,
            const void *__restrict__ weights,
            float *__restrict__ output,
            int M,
            int N,
            int K,
            int weight_dtype,
            Rows row_range)
    {
        const int n = static_cast<int>(blockIdx.x);
        const int m = static_cast<int>(blockIdx.y);
        if (!row_range.rowIsActiveUniform(m) || n >= N)
            return;

        float sum = 0.0f;
        const size_t row_base = static_cast<size_t>(m) * static_cast<size_t>(K);
        const size_t weight_base = static_cast<size_t>(n) * static_cast<size_t>(K);
        for (int k = static_cast<int>(threadIdx.x); k < K; k += SMALL_N_FP32_BLOCK)
        {
            const float gate_value = gate[row_base + static_cast<size_t>(k)];
            const float up_value = up[row_base + static_cast<size_t>(k)];
            const float swiglu_value = (gate_value / (1.0f + expf(-gate_value))) * up_value;
            const float weight_value = load_swiglu_down_weight(
                weights,
                weight_base + static_cast<size_t>(k),
                weight_dtype);
            sum += swiglu_value * weight_value;
        }

        __shared__ float scratch[SMALL_N_FP32_BLOCK];
        const float reduced = reduceFloating256(sum, scratch);

        if (threadIdx.x == 0)
            output[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] = reduced;
    }
} // namespace

extern "C" bool rocmFp32_stage_batched_projection_pointers(
    const float **d_A_array,
    const float **d_B_array,
    float **d_C_array,
    const float *const *h_A_ptrs,
    const float *const *h_B_ptrs,
    float *const *h_C_ptrs,
    int batch_count,
    int device_id,
    void *stream)
{
    if (!d_A_array || !d_B_array || !d_C_array ||
        !h_A_ptrs || !h_B_ptrs || !h_C_ptrs ||
        batch_count <= 0 || batch_count > SMALL_N_FP32_MAX_BATCH ||
        !stream)
    {
        std::fprintf(
            stderr,
            "[rocmFp32_stage_batched_projection_pointers] invalid arguments: batch=%d stream=%p\n",
            batch_count,
            stream);
        return false;
    }

    Fp32BatchedProjectionPointers ptrs{};
    for (int i = 0; i < batch_count; ++i)
    {
        if (!h_A_ptrs[i] || !h_B_ptrs[i] || !h_C_ptrs[i])
        {
            std::fprintf(
                stderr,
                "[rocmFp32_stage_batched_projection_pointers] null pointer in batch %d\n",
                i);
            return false;
        }
        ptrs.A[i] = h_A_ptrs[i];
        ptrs.B[i] = h_B_ptrs[i];
        ptrs.C[i] = h_C_ptrs[i];
    }

    hipStream_t hip_stream = static_cast<hipStream_t>(stream);
    hipError_t err = hipSetDevice(device_id);
    if (err != hipSuccess)
    {
        std::fprintf(
            stderr,
            "[rocmFp32_stage_batched_projection_pointers] hipSetDevice failed: %s\n",
            hipGetErrorString(err));
        return false;
    }

    hipLaunchKernelGGL(
        fp32_stage_batched_projection_pointers_kernel,
        dim3(1),
        dim3(SMALL_N_FP32_MAX_BATCH),
        0,
        hip_stream,
        ptrs,
        d_A_array,
        d_B_array,
        d_C_array,
        batch_count);

    return complete_kernel_launch(hip_stream, "rocmFp32_stage_batched_projection_pointers");
}

/**
 * @brief Launch fixed-column FP32 reductions at any positive output width.
 *
 * N indexes independent blocks; it never changes shared storage or the K tree.
 * The former N<=64 restriction described a caller, not a kernel limitation.
 */
extern "C" bool rocmFp32_small_n_batched_projection(
    llaminar2::FixedFP32ProjectionGroup projections,
    int M,
    int N,
    int K,
    int device_id,
    void *stream,
    const llaminar2::DeviceRowRange *row_range,
    const llaminar2::DeviceRequestRowRanges *request_rows)
{
    const int batch_count = projections.size();
    if (M<=0 || (row_range && request_rows) ||
        (row_range && row_range->physicalRows()!=M) ||
        (request_rows && request_rows->physicalRows()!=M))return false;
    return llaminar2::FloatingProjectionRows::dispatchNative(M,row_range,request_rows, [&](auto rows) {
        using Rows = decltype(rows);
        if (M <= 0 ||
            N <= 0 ||
            K <= 0 ||
            batch_count <= 0 || batch_count > SMALL_N_FP32_MAX_BATCH ||
            !stream)
        {
            std::fprintf(
                stderr,
                "[rocmFp32_small_n_batched_projection] invalid arguments: M=%d N=%d K=%d batch=%d stream=%p\n",
                M,
                N,
                K,
                batch_count,
                stream);
            return false;
        }

        hipStream_t hip_stream = static_cast<hipStream_t>(stream);
        hipError_t err = hipSetDevice(device_id);
        if (err != hipSuccess)
        {
            std::fprintf(
                stderr,
                "[rocmFp32_small_n_batched_projection] hipSetDevice failed: %s\n",
                hipGetErrorString(err));
            return false;
        }

        dim3 block(SMALL_N_FP32_BLOCK);
        // The actual chunk cardinality is already sealed in projections. Mutable
        // live rows cannot change the retained function or dispatch geometry.
        if (N == 1 && M >= 16)
        {
            dim3 multirow_grid(
                1u,
                static_cast<unsigned>((M + 7) / 8),
                static_cast<unsigned>(batch_count));
            hipLaunchKernelGGL(
                (fp32_small_n_n1_multirow_kernel<8, Rows>),
                multirow_grid, block, 0, hip_stream, projections, M, K, rows);
        }
        else if (M >= 8 && N >= 4)
        {
            if (M >= 256 || (M >= 16 && N >= 8))
            {
                dim3 tiled_grid(
                    static_cast<unsigned>((N + 3) / 4),
                    static_cast<unsigned>((M + 3) / 4),
                    static_cast<unsigned>(batch_count));
                hipLaunchKernelGGL(
                    (fp32_small_n_tiled_batched_projection_kernel<4, 4, 2, 3, Rows, false>),
                    tiled_grid, block, 0, hip_stream, projections, M, N, K, rows);
            }
            else
            {
                dim3 tiled_grid(
                    static_cast<unsigned>((N + 3) / 4),
                    static_cast<unsigned>(M),
                    static_cast<unsigned>(batch_count));
                hipLaunchKernelGGL(
                    (fp32_small_n_tiled_batched_projection_kernel<1, 4, 4, 4, Rows, false>),
                    tiled_grid, block, 0, hip_stream, projections, M, N, K, rows);
            }
        }
        else
        {
            dim3 grid(static_cast<unsigned>(N), static_cast<unsigned>(M), static_cast<unsigned>(batch_count));
            const auto launch = [&]<int LoadPairs>() {
                hipLaunchKernelGGL((fp32_small_n_batched_projection_kernel<LoadPairs, Rows>),
                    grid, block, 0, hip_stream, projections, M, N, K, rows);
            };
            using LoadPairs = llaminar2::rocm::FP32ProjectionLoadPairs;
            switch (llaminar2::rocm::selectFP32ProjectionLoadPairs(M, N, batch_count, K))
            {
            case LoadPairs::Eight: launch.template operator()<8>(); break;
            case LoadPairs::Four: launch.template operator()<4>(); break;
            case LoadPairs::Scalar: launch.template operator()<1>(); break;
            }
        }

        return complete_kernel_launch(hip_stream, "rocmFp32_small_n_batched_projection");
    });
}

extern "C" bool rocmFp32x16_batched_projection(
    llaminar2::FixedFP32x16ProjectionGroup projections,
    int M,
    int N,
    int K,
    int weight_dtype,
    int device_id,
    void *stream,
    const llaminar2::DeviceRowRange *row_range,
    const llaminar2::DeviceRequestRowRanges *request_rows)
{
    const int batch_count = projections.size();
    if (M<=0 || (row_range && request_rows) ||
        (row_range && row_range->physicalRows()!=M) ||
        (request_rows && request_rows->physicalRows()!=M))return false;
    return llaminar2::FloatingProjectionRows::dispatchNative(M,row_range,request_rows, [&](auto rows) {
        using Rows = decltype(rows);
        if (M <= 0 ||
            N <= 0 ||
            K <= 0 ||
            batch_count <= 0 || batch_count > SMALL_N_FP32_MAX_BATCH ||
            (weight_dtype != SMALL_PROJECTION_WEIGHT_FP16 &&
             weight_dtype != SMALL_PROJECTION_WEIGHT_BF16) ||
            !stream)
        {
            std::fprintf(
                stderr,
                "[rocmFp32x16_batched_projection] invalid arguments: M=%d N=%d K=%d batch=%d dtype=%d stream=%p\n",
                M,
                N,
                K,
                batch_count,
                weight_dtype,
                stream);
            return false;
        }

        hipStream_t hip_stream = static_cast<hipStream_t>(stream);
        hipError_t err = hipSetDevice(device_id);
        if (err != hipSuccess)
        {
            std::fprintf(
                stderr,
                "[rocmFp32x16_batched_projection] hipSetDevice failed: %s\n",
                hipGetErrorString(err));
            return false;
        }

        if constexpr (std::is_same_v<Rows, llaminar2::FloatingProjectionRows>)
        {
            // Only explicit ranking-demand work shares column CTAs. Its geometry
            // is immutable capture identity; device live words never choose a grid.
            constexpr int scoped_column_ctas = 128;
            const unsigned columns = static_cast<unsigned>(N < scoped_column_ctas ? N : scoped_column_ctas);
            dim3 scoped_grid(columns, static_cast<unsigned>(M), static_cast<unsigned>(batch_count));
            dim3 scoped_block(SMALL_N_FP32_BLOCK);
            if (weight_dtype == SMALL_PROJECTION_WEIGHT_BF16)
            {
                hipLaunchKernelGGL(
                    (fp32x16_scoped_projection_columns_kernel<SMALL_PROJECTION_WEIGHT_BF16>),
                    scoped_grid, scoped_block, 0, hip_stream, projections, M, N, K, rows);
            }
            else
            {
                hipLaunchKernelGGL(
                    (fp32x16_scoped_projection_columns_kernel<SMALL_PROJECTION_WEIGHT_FP16>),
                    scoped_grid, scoped_block, 0, hip_stream, projections, M, N, K, rows);
            }
            return complete_kernel_launch(hip_stream, "rocmFp32x16_batched_projection");
        }

        else
        {
            dim3 block(SMALL_N_FP32_BLOCK);
            // Admission above authenticates the original native encoding once. Each
            // retained graph records its exact specialization; live rows remain device
            // owned and never participate in this immutable source-format selection.
            const CachedGfx9DeviceProps props = ((K == 2560 || K == 2048) && M <= 16 && N >= 4)
                ? query_gfx9_device_props(device_id)
                : CachedGfx9DeviceProps{};
            const bool use_gfx9_slc = props.valid && props.is_gfx9_wave64 && props.cu_count > 0;
            auto launch_dtype = [&]<SmallProjectionWeightDtype Dtype>() {
                auto launch_slc_k = [&]<int FixedK>() {
                    auto capped_grid_x = [&](int rn, int max_blocks_per_cu) -> unsigned {
                        const int tiles = (N + rn - 1) / rn;
                        const int cap = props.cu_count * max_blocks_per_cu;
                        return static_cast<unsigned>(tiles < cap ? tiles : cap);
                    };
                    if (M == 1)
                    {
                        dim3 g(capped_grid_x(2, 4), 1u, static_cast<unsigned>(batch_count));
                        hipLaunchKernelGGL(
                            (fp32x16_k2560_regA_slc_kernel<Dtype, 1, 2, 4, Rows, FixedK>),
                            g, dim3(256u), 0, hip_stream, projections, M, N, rows);
                        return;
                    }
                    if (M == 2)
                    {
                        if constexpr (Dtype == SMALL_PROJECTION_WEIGHT_BF16)
                        {
                            dim3 g(capped_grid_x(4, 4), 1u, static_cast<unsigned>(batch_count));
                            hipLaunchKernelGGL(
                                (fp32x16_k2560_regA_slc_kernel<Dtype, 2, 4, 4, Rows, FixedK>),
                                g, dim3(256u), 0, hip_stream, projections, M, N, rows);
                        }
                        else
                        {
                            dim3 g(capped_grid_x(2, 4), 1u, static_cast<unsigned>(batch_count));
                            hipLaunchKernelGGL(
                                (fp32x16_k2560_regA_slc_kernel<Dtype, 2, 2, 4, Rows, FixedK>),
                                g, dim3(256u), 0, hip_stream, projections, M, N, rows);
                        }
                        return;
                    }
                    if (M <= 4)
                    {
                        dim3 g(capped_grid_x(4, 2), 1u, static_cast<unsigned>(batch_count));
                        hipLaunchKernelGGL(
                            (fp32x16_k2560_m4_pipe_slc_kernel<Dtype, Rows, FixedK>),
                            g, dim3(512u), 0, hip_stream, projections, M, N, rows);
                        return;
                    }
                    if (M <= 8)
                    {
                        dim3 g(capped_grid_x(2, 1), 1u, static_cast<unsigned>(batch_count));
                        hipLaunchKernelGGL(
                            (fp32x16_k2560_m8_1bar_slc_kernel<Dtype, Rows, FixedK>),
                            g, dim3(1024u), 0, hip_stream, projections, M, N, rows);
                        return;
                    }
                    dim3 g(capped_grid_x(2, 1), 1u, static_cast<unsigned>(batch_count));
                    hipLaunchKernelGGL(
                        (fp32x16_k2560_m16_1pass_slc_kernel<Dtype, Rows, FixedK>),
                        g, dim3(1024u), 0, hip_stream, projections, M, N, rows);
                };
                if (use_gfx9_slc)
                {
                    if (K == 2560)
                        launch_slc_k.template operator()<2560>();
                    else
                        launch_slc_k.template operator()<2048>();
                    return;
                }
                if (M >= 16 && N >= 64)
                {
                    dim3 tiled_grid(
                        static_cast<unsigned>((N + 7) / 8),
                        static_cast<unsigned>((M + 3) / 4),
                        static_cast<unsigned>(batch_count));
                    hipLaunchKernelGGL(
                        (fp32x16_tiled_batched_projection_kernel<Dtype, 4, 8, 16, 3, Rows>),
                        tiled_grid, block, 0, hip_stream, projections, M, N, K, rows);
                }
                else if (M >= 8 && N >= 4)
                {
                    dim3 tiled_grid(
                        static_cast<unsigned>((N + 3) / 4),
                        static_cast<unsigned>((M + 3) / 4),
                        static_cast<unsigned>(batch_count));
                    hipLaunchKernelGGL(
                        (fp32x16_tiled_batched_projection_kernel<Dtype, 4, 4, 16, 3, Rows>),
                        tiled_grid, block, 0, hip_stream, projections, M, N, K, rows);
                }
                else
                {
                    dim3 grid(static_cast<unsigned>(N), static_cast<unsigned>(M), static_cast<unsigned>(batch_count));
                    hipLaunchKernelGGL(
                        (fp32x16_batched_projection_kernel<Dtype, Rows>),
                        grid, block, 0, hip_stream, projections, M, N, K, rows);
                }
            };
            if (weight_dtype == SMALL_PROJECTION_WEIGHT_BF16)
                launch_dtype.template operator()<SMALL_PROJECTION_WEIGHT_BF16>();
            else
                launch_dtype.template operator()<SMALL_PROJECTION_WEIGHT_FP16>();

            return complete_kernel_launch(hip_stream, "rocmFp32x16_batched_projection");
        }
    });
}

/**
 * @brief Submit fixed-order physical half A/B projections on exact live rows.
 * @details Pointer arrays are the existing opaque ABI; the specialization widens
 * each half operand and keeps the serial 256-lane accumulation/reduction tree.
 * No inactive suffix, host count, allocation or alternate launch is consumed.
 */
extern "C" bool rocmFp16_batched_projection(
    const float *const *d_A_array,
    const float *const *d_B_array,
    float *const *d_C_array,
    int M,
    int N,
    int K,
    int batch_count,
    int device_id,
    void *stream,
    const llaminar2::DeviceRowRange *row_range)
{
    if (row_range && row_range->physicalRows() != M)
        return false;
    return llaminar2::FloatingProjectionRows::dispatchNative(M,row_range,nullptr, [&](auto rows) {
        using Rows = decltype(rows);
        if (!d_A_array || !d_B_array || !d_C_array ||
            M <= 0 ||
            N <= 0 ||
            K <= 0 ||
            batch_count <= 0 || batch_count > SMALL_N_FP32_MAX_BATCH ||
            !stream)
        {
            std::fprintf(
                stderr,
                "[rocmFp16_batched_projection] invalid arguments: M=%d N=%d K=%d batch=%d stream=%p\n",
                M,
                N,
                K,
                batch_count,
                stream);
            return false;
        }

        hipStream_t hip_stream = static_cast<hipStream_t>(stream);
        hipError_t err = hipSetDevice(device_id);
        if (err != hipSuccess)
        {
            std::fprintf(
                stderr,
                "[rocmFp16_batched_projection] hipSetDevice failed: %s\n",
                hipGetErrorString(err));
            return false;
        }

        dim3 grid(static_cast<unsigned>(N), static_cast<unsigned>(M), static_cast<unsigned>(batch_count));
        dim3 block(SMALL_N_FP32_BLOCK / 2);
        // All widths retain the same canonical lane order; the measured model
        // widths expose constant loop bounds without limiting generic geometry.
        const auto launch = [&]<int FixedK>() {
            hipLaunchKernelGGL((fp16_packed_batched_projection_kernel<FixedK, Rows>),
                grid, block, 0, hip_stream, d_A_array, d_B_array, d_C_array, M, N, K, rows);
        };
        if (K == 2048) launch.template operator()<2048>();
        else if (K == 4096) launch.template operator()<4096>();
        else launch.template operator()<0>();

        return complete_kernel_launch(hip_stream, "rocmFp16_batched_projection");
    });
}

extern "C" bool rocmFloating_swiglu_down_projection(
    const float *d_gate,
    const float *d_up,
    const void *d_weights,
    float *d_output,
    int M,
    int N,
    int K,
    int weight_dtype,
    int device_id,
    void *stream,
    const llaminar2::DeviceRowRange *row_range)
{
    if (row_range && row_range->physicalRows() != M)
        return false;
    return llaminar2::FloatingProjectionRows::dispatchNative(M,row_range,nullptr, [&](auto rows) {
        using Rows = decltype(rows);
        if (!d_gate || !d_up || !d_weights || !d_output ||
            M <= 0 ||
            N <= 0 ||
            K <= 0 ||
            (weight_dtype != SMALL_SWIGLU_DOWN_WEIGHT_FP32 &&
             weight_dtype != SMALL_SWIGLU_DOWN_WEIGHT_FP16 &&
             weight_dtype != SMALL_SWIGLU_DOWN_WEIGHT_BF16) ||
            !stream)
        {
            std::fprintf(
                stderr,
                "[rocmFloating_swiglu_down_projection] invalid arguments: gate=%p up=%p weights=%p output=%p M=%d N=%d K=%d dtype=%d stream=%p\n",
                static_cast<const void *>(d_gate),
                static_cast<const void *>(d_up),
                d_weights,
                static_cast<void *>(d_output),
                M,
                N,
                K,
                weight_dtype,
                stream);
            return false;
        }

        hipStream_t hip_stream = static_cast<hipStream_t>(stream);
        hipError_t err = hipSetDevice(device_id);
        if (err != hipSuccess)
        {
            std::fprintf(
                stderr,
                "[rocmFloating_swiglu_down_projection] hipSetDevice failed: %s\n",
                hipGetErrorString(err));
            return false;
        }

        hipLaunchKernelGGL(
            (floating_swiglu_down_projection_kernel<Rows>),
            dim3(static_cast<unsigned>(N), static_cast<unsigned>(M), 1),
            dim3(SMALL_N_FP32_BLOCK),
            0,
            hip_stream,
            d_gate,
            d_up,
            d_weights,
            d_output,
            M,
            N,
            K,
            weight_dtype,
            rows);

        return complete_kernel_launch(hip_stream, "rocmFloating_swiglu_down_projection");
    });
}

/** @brief Submit validated short-row bindings; see the shared launch ABI contract. */
extern "C" bool rocmFp16_short_projection_group(
    const llaminar2::FixedHalfProjectionGroup &group, int m, int k,
    int device_id, void *stream, const llaminar2::DeviceRowRange *row_range)
{
    if (!stream || m <= 0 || m > llaminar2::kShortHalfProjectionMaxRows || k <= 0 ||
        (row_range && row_range->physicalRows() != m)) return false;
    return llaminar2::FloatingProjectionRows::dispatchNative(m,row_range,nullptr, [&](auto rows) {
        using Rows = decltype(rows);
        if (hipSetDevice(device_id) != hipSuccess) return false;
        const auto native = static_cast<hipStream_t>(stream);
        const auto launch = [&]<int K>() {
            hipLaunchKernelGGL((short_half_projection_group_kernel<K, Rows>),
                dim3(group.totalColumns(), m), dim3(128), 0, native, group, k, rows);
        };
        if (k == 2048) launch.template operator()<2048>();
        else if (k == 4096) launch.template operator()<4096>();
        else launch.template operator()<0>();
        return complete_kernel_launch(native, "rocmFp16_short_projection_group");
    });
}

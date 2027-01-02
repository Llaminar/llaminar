/**
 * @file CUDATinyFP32ProjectionKernels.cu
 * @brief Graph-capturable fixed-order small-N floating-point verifier projections.
 *
 * These kernels serve MTP verifier publication paths where grouped runtime-M rows
 * must match the backend's serial decode row contract.  They avoid cuBLAS
 * shape-dependent reduction choices for tiny output projections such as GDN
 * alpha/beta publication, while still grouping rows and projection batches in
 * one explicit-stream device path. Projection warps retain the legacy 256-way
 * arithmetic tree in registers, eliminating block barriers without changing
 * any serial, grouped-verifier, or prefill output bits. Large prefill batches
 * reuse native weights and FP32 activations in CTA-local shared tiles; they
 * never allocate another persistent weight or activation representation.
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "CUDATinyProjectionSharedKernel.cuh"
#include "CUDAOriginalFloatingProjectionTile.cuh"

#include "kernels/common/FloatingPointVerifierLaunch.h"
#include "kernels/common/FloatingProjectionRows.h"

#include <cstdio>
#include <cstdint>
#include <type_traits>

namespace
{
    namespace floating_tile = llaminar2::cuda::floating_projection;
    constexpr int TINY_FP32_BLOCK = floating_tile::kOriginalBlockThreads;
    constexpr int TINY_FP32_MAX_BATCH = 8;
    constexpr int TINY_PROJECTION_WARP_SIZE = 32;
    constexpr int TINY_PROJECTION_WARPS = TINY_FP32_BLOCK / TINY_PROJECTION_WARP_SIZE;
    // Measured crossover between the latency and throughput schedules. This is
    // launch geometry, never a different precision or a different reduction.
    constexpr int TINY_PROJECTION_PREFILL_MIN_ROWS = llaminar2::kShortHalfProjectionMaxRows + 1;
    // Captured floating-format tournaments place the shared-operand crossover
    // at large batches. Narrow columns and sub-tile K retain the warp schedule
    // because their unused lanes cannot amortize both CTA publication barriers.
    constexpr int TINY_PROJECTION_SHARED_MIN_ROWS = 512;
    constexpr int TINY_PROJECTION_SHARED_MIN_COLUMNS = 32;
    constexpr int TINY_PROJECTION_SHARED_MIN_K = 256;

    using Fp32BatchedProjectionPointers = llaminar2::cuda::detail::TinyProjectionPointers;
    static_assert(TINY_FP32_MAX_BATCH == Fp32BatchedProjectionPointers::kMaxBatch);

    /** @brief Native weight encodings accepted by the projection launch bridges. */
    enum TinyProjectionWeightDtype
    {
        TINY_PROJECTION_WEIGHT_FP32 = -1,
        TINY_PROJECTION_WEIGHT_FP16 = 0,
        TINY_PROJECTION_WEIGHT_BF16 = 1,
    };

    /** @brief Public SwiGLU bridge encodings, independent of the projection ABI. */
    enum TinySwiGLUDownWeightDtype
    {
        TINY_SWIGLU_DOWN_WEIGHT_FP32 = 0,
        TINY_SWIGLU_DOWN_WEIGHT_FP16 = 1,
        TINY_SWIGLU_DOWN_WEIGHT_BF16 = 2,
    };

    /**
     * @brief Convert IEEE FP16 bits to FP32 using device-side scalar logic.
     *
     * The fused SwiGLU-down kernel retains its established scalar conversion.
     * Tiny projections instead use the exactly equivalent finite-weight native
     * conversion instruction; the integration oracle checks all finite encodings.
     * @param h IEEE binary16 encoding.
     * @return Its FP32 representation.
     */
    __device__ __forceinline__ float fp16_bits_to_float(uint16_t h)
    {
        uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
        int32_t exp = (static_cast<int32_t>(h) & 0x7C00) >> 10;
        uint32_t mantissa = static_cast<uint32_t>(h) & 0x03FFu;

        uint32_t f = 0;
        if (exp == 0)
        {
            if (mantissa == 0)
            {
                f = sign;
            }
            else
            {
                exp = 1;
                while ((mantissa & 0x400u) == 0)
                {
                    mantissa <<= 1;
                    --exp;
                }
                mantissa &= 0x3FFu;
                f = sign | (static_cast<uint32_t>(exp + 112) << 23) | (mantissa << 13);
            }
        }
        else if (exp == 0x1F)
        {
            f = sign | 0x7F800000u | (mantissa << 13);
        }
        else
        {
            f = sign | (static_cast<uint32_t>(exp + 112) << 23) | (mantissa << 13);
        }
        return __uint_as_float(f);
    }

    /** @brief Expand a BF16 encoding into FP32 without rounding. */
    __device__ __forceinline__ float bf16_bits_to_float(uint16_t bf16)
    {
        return __uint_as_float(static_cast<uint32_t>(bf16) << 16);
    }

    /**
     * @brief Read an unchanged persistent weight using its native encoding.
     * @tparam WeightDtype Encoding selected once by the public launch bridge.
     * @param weights Persistent native matrix, represented by the pointer-array ABI.
     * @param index Native element offset, not a byte offset.
     * @return Exactly expanded FP32 weight.
     */
    template <int WeightDtype>
    __device__ __forceinline__ float projection_weight(const float *weights, size_t index)
    {
        return floating_tile::readWeight<static_cast<floating_tile::NativeWeight>(WeightDtype)>(weights, index);
    }

    template <int WeightDtype>
    __device__ __forceinline__ float projection_weight_cs(const float *weights, size_t index)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        if constexpr (WeightDtype == TINY_PROJECTION_WEIGHT_FP32)
        {
            float v;
            asm volatile("ld.global.cs.f32 %0, [%1];" : "=f"(v) : "l"(weights + index));
            return v;
        }
        else if constexpr (WeightDtype == TINY_PROJECTION_WEIGHT_BF16)
        {
            uint16_t v;
            asm volatile("ld.global.cs.u16 %0, [%1];"
                         : "=h"(v)
                         : "l"(reinterpret_cast<const uint16_t *>(weights) + index));
            return bf16_bits_to_float(v);
        }
        else
        {
            uint16_t v;
            asm volatile("ld.global.cs.u16 %0, [%1];"
                         : "=h"(v)
                         : "l"(reinterpret_cast<const uint16_t *>(weights) + index));
            return __half2float(__ushort_as_half(v));
        }
#else
        return projection_weight<WeightDtype>(weights, index);
#endif
    }

    /** @brief Widen an admitted activation; HalfActivation selects physical half storage.
     * @tparam HalfActivation True only for actual FP16 A with FP32 accumulation.
     * @param values Opaque existing pointer-array ABI address.
     * @param index Logical element index. @return Exact FP32 operand expansion.
     */
    template<bool HalfActivation>
    __device__ __forceinline__ float projection_activation(const float *values, size_t index)
    {
        if constexpr (HalfActivation)
            return __half2float(reinterpret_cast<const __half *>(values)[index]);
        else
            return values[index];
    }

    /** @brief Read-only cached (`__ldg`) activation load for standalone disjoint-output projection kernels. */
    template<bool HalfActivation>
    __device__ __forceinline__ float projection_activation_ldg(const float *values, size_t index)
    {
        if constexpr (HalfActivation)
            return __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t *>(values) + index)));
        else
            return __ldg(values + index);
    }

    /**
     * @brief Latency schedule for short batches, preserving the original tree.
     *
     * A 256-thread block distributes each output's K work across eight warps.
     * Short decode/verifier batches need that parallelism to occupy the device;
     * the register-tiled prefill schedule becomes economical with more rows.
     * @tparam WeightDtype Native FP32, FP16 or BF16 weight encoding.
     * @tparam HalfActivation Select actual half A without changing arithmetic ownership.
     * @param operands Device addresses of activations [M,K], native weights [N,K] and disjoint outputs [M,N].
     * @param M Number of activation rows.
     * @param N Number of output columns.
     * @param K Reduction width; each original thread visits stride-256 positions.
     */
    template <int WeightDtype, bool HalfActivation = false, class Rows = llaminar2::FloatingProjectionPrefixRows>
    __global__ __launch_bounds__(TINY_FP32_BLOCK)
    void floating_tiny_block_projection_kernel(
        const __grid_constant__ Fp32BatchedProjectionPointers operands, int M, int N, int K,
        const __grid_constant__ Rows row_range)
    {
        const int n = blockIdx.x, m = blockIdx.y, batch = blockIdx.z;
        if (!row_range.rowIsActiveUniform(m) || n >= N) return;
        const float *a = operands.A[batch], *b = operands.B[batch];
        float *c = operands.C[batch];
        if (!a || !b || !c) return;
        __shared__ float parts[TINY_FP32_BLOCK];
        const float result = floating_tile::originalBlockDot(K,
            [&](int k) { return projection_activation<HalfActivation>(a, static_cast<size_t>(m) * K + k); },
            [&](int k) { return projection_weight<WeightDtype>(b, static_cast<size_t>(n) * K + k); }, parts);
        if (threadIdx.x == 0) c[static_cast<size_t>(m) * N + n] = result;
    }

    /**
     * @brief M=1 4-column activation-reuse projection preserving the exact stride-256 reduction tree (0-ULP!).
     *
     * Cuts CTA count and activation read traffic 4x on wide BF16/FP16/FP32 M=1 projections (e.g.
     * PLE N=10240/2560, K=2560: 10,240 -> 2,560 CTAs) while keeping all 4 columns reduced in parallel
     * by warps 0..3 using the identical 128/64/32/16/8/4/2/1 reduction order.
     */
    template <int WeightDtype, bool HalfActivation = false, class Rows = llaminar2::FloatingProjectionPrefixRows>
    __global__ __launch_bounds__(TINY_FP32_BLOCK)
    void floating_tiny_block_m1_4col_projection_kernel(
        const __grid_constant__ Fp32BatchedProjectionPointers operands, int N, int K,
        const __grid_constant__ Rows row_range)
    {
        if (!row_range.rowIsActiveUniform(0)) return;
        const int n_base = static_cast<int>(blockIdx.x) * 4;
        const int batch = static_cast<int>(blockIdx.z);
        if (n_base >= N) return;
        const float *a = operands.A[batch], *b = operands.B[batch];
        float *c = operands.C[batch];
        if (!a || !b || !c) return;

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        const size_t k_sz = static_cast<size_t>(K);
        if (n_base + 3 < N)
        {
            const size_t r0 = static_cast<size_t>(n_base + 0) * k_sz;
            const size_t r1 = static_cast<size_t>(n_base + 1) * k_sz;
            const size_t r2 = static_cast<size_t>(n_base + 2) * k_sz;
            const size_t r3 = static_cast<size_t>(n_base + 3) * k_sz;
#pragma unroll 1
            for (int k = threadIdx.x; k < K; k += TINY_FP32_BLOCK)
            {
                const float av = projection_activation<HalfActivation>(a, static_cast<size_t>(k));
                const size_t ks = static_cast<size_t>(k);
                s0 += av * projection_weight<WeightDtype>(b, r0 + ks);
                s1 += av * projection_weight<WeightDtype>(b, r1 + ks);
                s2 += av * projection_weight<WeightDtype>(b, r2 + ks);
                s3 += av * projection_weight<WeightDtype>(b, r3 + ks);
            }
        }
        else
        {
#pragma unroll 1
            for (int k = threadIdx.x; k < K; k += TINY_FP32_BLOCK)
            {
                const float av = projection_activation<HalfActivation>(a, static_cast<size_t>(k));
                const size_t ks = static_cast<size_t>(k);
                if (n_base + 0 < N) s0 += av * projection_weight<WeightDtype>(b, static_cast<size_t>(n_base + 0) * k_sz + ks);
                if (n_base + 1 < N) s1 += av * projection_weight<WeightDtype>(b, static_cast<size_t>(n_base + 1) * k_sz + ks);
                if (n_base + 2 < N) s2 += av * projection_weight<WeightDtype>(b, static_cast<size_t>(n_base + 2) * k_sz + ks);
                if (n_base + 3 < N) s3 += av * projection_weight<WeightDtype>(b, static_cast<size_t>(n_base + 3) * k_sz + ks);
            }
        }

        __shared__ float parts[4][TINY_FP32_BLOCK];
        parts[0][threadIdx.x] = s0;
        parts[1][threadIdx.x] = s1;
        parts[2][threadIdx.x] = s2;
        parts[3][threadIdx.x] = s3;
        __syncthreads();

        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        if (warp < 4 && (n_base + warp) < N)
        {
            const float *p = parts[warp];
            const float low = (p[lane] + p[lane + 128]) + (p[lane + 64] + p[lane + 192]);
            const float high = (p[lane + 32] + p[lane + 160]) + (p[lane + 96] + p[lane + 224]);
            float result = low + high;
            #pragma unroll
            for (int stride = 16; stride > 0; stride >>= 1)
                result += __shfl_down_sync(0xffffffffu, result, stride);
            if (lane == 0)
                c[n_base + warp] = result;
        }
    }

    /** Widest input row the streaming one-row schedule holds in one CTA's shared memory. */
    constexpr int TINY_PROJECTION_HELD_ROW = 4096;
    /** Columns one CTA projects at a time: two per warp. */
    constexpr int TINY_PROJECTION_STREAM_COLUMNS = 2 * TINY_PROJECTION_WARPS;
    /** Persistent CTAs per processor. Three already reach the memory rate; the held rows then use 48 KiB. */
    constexpr int TINY_PROJECTION_STREAM_RESIDENTS = 3;

    /** @return Whether a row of @p k values fits the held row and splits into whole pairs of stride-256 steps. */
    constexpr bool streams_held_row(int k)
    {
        return k > 0 && k <= TINY_PROJECTION_HELD_ROW && k % (2 * TINY_FP32_BLOCK) == 0;
    }

    /** @brief Two adjacent native 16-bit weights as one word. @tparam Aligned The matrix starts on a 4-byte boundary. */
    template <bool Aligned>
    __device__ __forceinline__ unsigned load_weight_pair(const uint16_t *weights)
    {
        if constexpr (Aligned)
        {
            unsigned pair;
            // Issue now. The compiler must not sink the load to its use behind the other loads of the batch.
            asm volatile("ld.global.u32 %0,[%1];" : "=r"(pair) : "l"(weights));
            return pair;
        }
        else
            return unsigned(weights[0]) | (unsigned(weights[1]) << 16);
    }

    /** @brief Exactly expand one half of a loaded pair. @tparam Upper Select the weight with the higher index. */
    template <int WeightDtype, bool Upper>
    __device__ __forceinline__ float widen_weight_half(unsigned pair)
    {
        static_assert(WeightDtype == TINY_PROJECTION_WEIGHT_BF16 || WeightDtype == TINY_PROJECTION_WEIGHT_FP16);
        if constexpr (WeightDtype == TINY_PROJECTION_WEIGHT_BF16)
            return __uint_as_float(Upper ? pair & 0xffff0000u : pair << 16);
        else
            return __half2float(__ushort_as_half(static_cast<unsigned short>(Upper ? pair >> 16 : pair)));
    }

    /**
     * @brief M=1 projection by persistent warps around one held input row (0-ULP against the 4-column kernel).
     *
     * An FP32 input row is twice as large as one column of 16-bit weights. Blocks that load it again for every few
     * columns spend most of their memory operations on it, and each 256-weight step waits for the previous one. Here a
     * CTA copies the row once. Each warp then streams two columns, two steps at a time, and goes on to its next two
     * columns without a new launch. A lane owns two adjacent chains of each quarter, so every column keeps its 256
     * stride-256 chains and the 128/64/32/16/8/4/2/1 fold. A 129,280 x 4,096 BF16 vocabulary head on an H100 NVL
     * streams at 3.47 instead of 2.86 TB/s.
     * @param N Number of output columns. @param K Reduction width accepted by streams_held_row().
     */
    template <int WeightDtype, bool HalfActivation = false, class Rows = llaminar2::FloatingProjectionPrefixRows>
    __global__ __launch_bounds__(TINY_FP32_BLOCK, TINY_PROJECTION_STREAM_RESIDENTS)
    void floating_tiny_block_m1_streaming_projection_kernel(
        const __grid_constant__ Fp32BatchedProjectionPointers operands, int N, int K,
        const __grid_constant__ Rows row_range)
    {
        if (!row_range.rowIsActiveUniform(0)) return;
        const int batch = static_cast<int>(blockIdx.z);
        const float *a = operands.A[batch];
        const auto *b = reinterpret_cast<const uint16_t *>(operands.B[batch]);
        float *c = operands.C[batch];
        if (!a || !b || !c) return;

        __shared__ __align__(8) float held[TINY_PROJECTION_HELD_ROW];
#pragma unroll 16
        for (int k = threadIdx.x; k < K; k += TINY_FP32_BLOCK)
            held[k] = projection_activation<HalfActivation>(a, static_cast<size_t>(k));
        __syncthreads();

        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const auto stream = [&]<bool Aligned>() {
            for (int col = (static_cast<int>(blockIdx.x) * TINY_PROJECTION_WARPS + warp) * 2; col < N;
                 col += static_cast<int>(gridDim.x) * TINY_PROJECTION_STREAM_COLUMNS)
            {
                // An odd N ends with one column: its warp reads that column twice and publishes it once.
                const uint16_t *weights[2] = {
                    b + static_cast<size_t>(col) * K + 2 * lane,
                    b + static_cast<size_t>(col + 1 < N ? col + 1 : col) * K + 2 * lane};
                float chain[2][4][2] = {};
#pragma unroll 1
                for (int base = 0; base < K; base += 2 * TINY_FP32_BLOCK)
                {
                    unsigned pair[2][8];
#pragma unroll
                    for (int j = 0; j < 8; ++j)
#pragma unroll
                        for (int n = 0; n < 2; ++n)
                            pair[n][j] = load_weight_pair<Aligned>(weights[n] + base + 64 * j);
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                    {
                        const float2 x = *reinterpret_cast<const float2 *>(held + base + 64 * j + 2 * lane);
#pragma unroll
                        for (int n = 0; n < 2; ++n)
                        {
                            chain[n][j & 3][0] += x.x * widen_weight_half<WeightDtype, false>(pair[n][j]);
                            chain[n][j & 3][1] += x.y * widen_weight_half<WeightDtype, true>(pair[n][j]);
                        }
                    }
                }
#pragma unroll
                for (int n = 0; n < 2; ++n)
                {
                    // Strides 128 and 64 are private to the lane, 32 to 2 cross the warp, stride 1 joins the two halves.
                    float low = (chain[n][0][0] + chain[n][2][0]) + (chain[n][1][0] + chain[n][3][0]);
                    float high = (chain[n][0][1] + chain[n][2][1]) + (chain[n][1][1] + chain[n][3][1]);
#pragma unroll
                    for (int stride = 16; stride > 0; stride >>= 1)
                    {
                        low += __shfl_down_sync(0xffffffffu, low, stride);
                        high += __shfl_down_sync(0xffffffffu, high, stride);
                    }
                    if (lane == 0 && col + n < N) c[col + n] = low + high;
                }
            }
        };
        if (reinterpret_cast<uintptr_t>(b) & 3u)
            stream.template operator()<false>();
        else
            stream.template operator()<true>();
    }

    /**
     * @brief Shape of the held-row schedule for 2 to 6 rows.
     *
     * More columns per warp share one read of the held rows, more steps ahead keep more weights in flight, and both cost registers. Each choice compiles
     * without spills. Isolated on an H100 NVL, 129,280 x 4,096 BF16, 2/3/4/5/6 rows: 310/334/362/418/400 us. The six-column blocks below take
     * 998/1018/1064/1124/1083 us, because each of them loads every input row again. Measured on Hopper (sm_90) only, and the wide shapes spill in the
     * code for other architectures: those keep the blocks below.
     * @tparam Joint Four rows of up to 8,192 values, the joint projection of a hyper-connected NextN step. Its few columns give every CTA only one round.
     * Isolated, 4,096 x 8,192 BF16: 33 us, and 66 to 74 us with the six-column blocks below.
     */
    template <int HeldRows, bool Joint = false>
    struct HeldRowsSchedule
    {
        static_assert(HeldRows >= 2 && HeldRows <= 6 && (!Joint || HeldRows == 4));
        static constexpr int columns = Joint ? 4 : HeldRows == 2 ? 1 : HeldRows <= 4 ? 2 : HeldRows == 5 ? 4 : 3; ///< Per warp and round.
        static constexpr int steps = HeldRows == 2 || HeldRows == 6 ? 4 : 2;                                      ///< Stride-256 steps requested together.
        static constexpr int residents = Joint ? 1 : HeldRows == 2 ? 3 : HeldRows <= 4 ? 2 : 1;                   ///< CTAs per processor.
        static constexpr int roundColumns = columns * TINY_PROJECTION_WARPS;
        /**
         * @return Whether rows of @p k values split into whole batches of steps and @p n columns keep the resident CTAs busy: several rounds each, or for
         * the joint projection one round for at least three quarters of the processors.
         */
        static constexpr bool admits(int n, int k, int processors)
        {
            if constexpr (Joint)
                return k > TINY_PROJECTION_HELD_ROW && k <= 2 * TINY_PROJECTION_HELD_ROW && k % (steps * TINY_FP32_BLOCK) == 0 &&
                    n / roundColumns >= processors * 3 / 4;
            return k > 0 && k <= TINY_PROJECTION_HELD_ROW && k % (steps * TINY_FP32_BLOCK) == 0 && n / (4 * roundColumns) >= residents * processors;
        }
        static constexpr int sharedBytes(int k) { return HeldRows * k * static_cast<int>(sizeof(float)); }
        /** @return CTAs that have at least one of the @p n columns. */
        static constexpr int blocks(int n, int processors)
        {
            const int rounds = (n + roundColumns - 1) / roundColumns;
            return rounds < residents * processors ? rounds : residents * processors;
        }
    };

    /**
     * @brief The one-row streaming schedule for several held input rows (0-ULP against the original kernel for every row).
     *
     * A CTA copies all live rows once and then streams weights, column after column, without a new launch. Every weight is read once for all rows.
     * @tparam HeldRows Physical rows. @param row_range Device-owned live rows. Rows behind them are neither read nor written.
     */
    template <int WeightDtype, bool HalfActivation, int HeldRows, bool Joint, class Rows = llaminar2::FloatingProjectionPrefixRows>
    __global__ __launch_bounds__(TINY_FP32_BLOCK, HeldRowsSchedule<HeldRows, Joint>::residents)
    void floating_tiny_block_held_rows_projection_kernel(
        const __grid_constant__ Fp32BatchedProjectionPointers operands, int N, int K,
        const __grid_constant__ Rows row_range)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        using Schedule = HeldRowsSchedule<HeldRows, Joint>;
        constexpr int kColumns = Schedule::columns, kPairs = 4 * Schedule::steps;
        extern __shared__ __align__(16) float held[]; // [HeldRows][K]
        const int batch = static_cast<int>(blockIdx.z);
        const auto *b = reinterpret_cast<const uint16_t *>(operands.B[batch]);
        float *c = operands.C[batch];
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        {
            const float *a = operands.A[batch];
            const auto live = row_range.template nativeTile<HeldRows>(0, HeldRows);
            if (live.empty() || !a || !b || !c) return;
#pragma unroll 1
            for (int r = 0; r < HeldRows; ++r)
                if (live.contains(r))
#pragma unroll 8
                    for (int k = threadIdx.x; k < K; k += TINY_FP32_BLOCK)
                        held[r * K + k] = projection_activation<HalfActivation>(a, static_cast<size_t>(r) * K + k);
        }
        __syncthreads();

        const auto stream = [&]<bool Aligned>() {
            for (int col = (static_cast<int>(blockIdx.x) * TINY_PROJECTION_WARPS + warp) * kColumns; col < N;
                 col += static_cast<int>(gridDim.x) * Schedule::roundColumns)
            {
                float chain[kColumns][HeldRows][4][2] = {};
#pragma unroll 1
                for (int base = 0; base < K; base += Schedule::steps * TINY_FP32_BLOCK)
                {
                    unsigned pair[kColumns][kPairs];
#pragma unroll
                    for (int j = 0; j < kPairs; ++j)
#pragma unroll
                        for (int n = 0; n < kColumns; ++n) // Behind the last column a warp reads that column again and does not publish it.
                            pair[n][j] = load_weight_pair<Aligned>(b + static_cast<size_t>(col + n < N ? col + n : N - 1) * K + 2 * lane + base + 64 * j);
#pragma unroll
                    for (int j = 0; j < kPairs; ++j)
#pragma unroll
                        for (int r = 0; r < HeldRows; ++r)
                        {
                            const float2 x = *reinterpret_cast<const float2 *>(held + r * K + base + 64 * j + 2 * lane);
#pragma unroll
                            for (int n = 0; n < kColumns; ++n)
                            {
                                chain[n][r][j & 3][0] += x.x * widen_weight_half<WeightDtype, false>(pair[n][j]);
                                chain[n][r][j & 3][1] += x.y * widen_weight_half<WeightDtype, true>(pair[n][j]);
                            }
                        }
                }
                const auto live = row_range.template nativeTile<HeldRows>(0, HeldRows);
#pragma unroll
                for (int n = 0; n < kColumns; ++n)
#pragma unroll
                    for (int r = 0; r < HeldRows; ++r)
                    {
                        float low = (chain[n][r][0][0] + chain[n][r][2][0]) + (chain[n][r][1][0] + chain[n][r][3][0]);
                        float high = (chain[n][r][0][1] + chain[n][r][2][1]) + (chain[n][r][1][1] + chain[n][r][3][1]);
#pragma unroll
                        for (int stride = 16; stride > 0; stride >>= 1)
                        {
                            low += __shfl_down_sync(0xffffffffu, low, stride);
                            high += __shfl_down_sync(0xffffffffu, high, stride);
                        }
                        if (lane == 0 && col + n < N && live.contains(r)) c[static_cast<size_t>(r) * N + col + n] = low + high;
                    }
            }
        };
        if (reinterpret_cast<uintptr_t>(b) & 3u)
            stream.template operator()<false>();
        else
            stream.template operator()<true>();
#else
        __trap(); // launch_held_rows() admits Hopper only.
#endif
    }

    /** @return Whether the held-row schedule was submitted. A failed call stays in cudaGetLastError(), which every public bridge checks after the launch. */
    template <int WeightDtype, bool HalfActivation, int HeldRows, bool Joint = false, class Rows = llaminar2::FloatingProjectionPrefixRows>
    bool launch_held_rows(const Fp32BatchedProjectionPointers &operands, int n, int k, int batches, cudaStream_t stream,
                          Rows row_range)
    {
        using Schedule = HeldRowsSchedule<HeldRows, Joint>;
        int device = 0;
        if (cudaGetDevice(&device) != cudaSuccess) return true;
        const auto &hardware = ::llaminar2::cudaHardwareMetadata().at(device);
        const int processors = hardware.sm_count;
        if (hardware.sm_major != 9 || hardware.sm_minor != 0 || !Schedule::admits(n, k, processors)) return false;
        const auto kernel = floating_tiny_block_held_rows_projection_kernel<WeightDtype, HalfActivation, HeldRows, Joint, Rows>;
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Schedule::sharedBytes(k)) != cudaSuccess) return true;
        kernel<<<dim3(Schedule::blocks(n, processors), 1, batches), TINY_FP32_BLOCK, Schedule::sharedBytes(k), stream>>>(operands, n, k, row_range);
        return true;
    }

    /** @brief Exact 256-lane warp-32 reduction tree matching `floating_tiny_block_projection_kernel` (0-ULP). */
    __device__ __forceinline__ float reduce_tiny_block_256_warp(const float *p, int lane)
    {
        const float low = (p[lane] + p[lane + 128]) +
                          (p[lane + 64] + p[lane + 192]);
        const float high = (p[lane + 32] + p[lane + 160]) +
                           (p[lane + 96] + p[lane + 224]);
        float result = low + high;
        #pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1)
            result += __shfl_down_sync(0xffffffffu, result, stride);
        return result;
    }

    /**
     * @brief Tiled Hopper held-row streaming schedule for wider decode/serving LM-head batches (`M >= 7`, 0-ULP).
     *
     * Holds `TileRows` (`6` -> 96 KB SMEM, `kColumns=3, kSteps=4` matching `HeldRowsSchedule<6>`) FP32 activation rows
     * in Hopper dynamic SMEM so `A` is read once per SM per tile while streaming `3` BF16/FP16 output columns per warp
     * (`24` cols/round) in exact 0-ULP stride-256 8-chain FP32 reduction order.
     */
    template <int WeightDtype, bool HalfActivation, int TileRows, class Rows = llaminar2::FloatingProjectionPrefixRows>
    __global__ __launch_bounds__(TINY_FP32_BLOCK, 1)
    void floating_tiny_block_held_rows_tiled_projection_kernel(
        const __grid_constant__ Fp32BatchedProjectionPointers operands, int M, int N, int K,
        const __grid_constant__ Rows row_range)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        static_assert(TileRows == 6 || TileRows == 8);
        constexpr int kColumns = 3;
        constexpr int kSteps = (TileRows == 6) ? 4 : 2;
        constexpr int kPairs = 4 * kSteps;
        constexpr int kRoundColumns = kColumns * TINY_PROJECTION_WARPS;
        extern __shared__ __align__(16) float held[]; // [TileRows][K]
        const int batch = static_cast<int>(blockIdx.z);
        const float *a = operands.A[batch];
        const auto *b = reinterpret_cast<const uint16_t *>(operands.B[batch]);
        float *c = operands.C[batch];
        if (!a || !b || !c) return;
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const bool aligned = (reinterpret_cast<uintptr_t>(b) & 3u) == 0u;

#pragma unroll 1
        for (int row_base = 0; row_base < M; row_base += TileRows)
        {
            const int rem = M - row_base;
            const int tile_m = rem < TileRows ? rem : TileRows;
            uint32_t tile_mask = 0u;
            {
                const auto sub = row_range.template nativeTile<TileRows>(row_base, row_base + tile_m);
                if (!sub.empty())
                {
#pragma unroll
                    for (int r = 0; r < TileRows; ++r)
                        if (r < tile_m && sub.contains(r)) tile_mask |= (1u << r);
                }
            }
            if (tile_mask == 0u) continue;
            if (row_base > 0) __syncthreads();
#pragma unroll 1
            for (int r = 0; r < TileRows; ++r)
                if ((tile_mask >> r) & 1u)
#pragma unroll 8
                    for (int k = threadIdx.x; k < K; k += TINY_FP32_BLOCK)
                        held[r * K + k] = projection_activation<HalfActivation>(a, static_cast<size_t>(row_base + r) * K + k);
            __syncthreads();

            const auto stream = [&]<bool Aligned>() {
                for (int col = (static_cast<int>(blockIdx.x) * TINY_PROJECTION_WARPS + warp) * kColumns; col < N;
                     col += static_cast<int>(gridDim.x) * kRoundColumns)
                {
                    float chain[kColumns][TileRows][4][2] = {};
#pragma unroll 1
                    for (int base = 0; base < K; base += kSteps * TINY_FP32_BLOCK)
                    {
                        unsigned pair[kColumns][kPairs];
#pragma unroll
                        for (int j = 0; j < kPairs; ++j)
#pragma unroll
                            for (int n = 0; n < kColumns; ++n)
                                pair[n][j] = load_weight_pair<Aligned>(b + static_cast<size_t>(col + n < N ? col + n : N - 1) * K + 2 * lane + base + 64 * j);
#pragma unroll
                        for (int j = 0; j < kPairs; ++j)
#pragma unroll
                            for (int r = 0; r < TileRows; ++r)
                            {
                                const float2 x = *reinterpret_cast<const float2 *>(held + r * K + base + 64 * j + 2 * lane);
#pragma unroll
                                for (int n = 0; n < kColumns; ++n)
                                {
                                    chain[n][r][j & 3][0] += x.x * widen_weight_half<WeightDtype, false>(pair[n][j]);
                                    chain[n][r][j & 3][1] += x.y * widen_weight_half<WeightDtype, true>(pair[n][j]);
                                }
                            }
                    }
#pragma unroll
                    for (int n = 0; n < kColumns; ++n)
#pragma unroll
                        for (int r = 0; r < TileRows; ++r)
                        {
                            float low = (chain[n][r][0][0] + chain[n][r][2][0]) + (chain[n][r][1][0] + chain[n][r][3][0]);
                            float high = (chain[n][r][0][1] + chain[n][r][2][1]) + (chain[n][r][1][1] + chain[n][r][3][1]);
#pragma unroll
                            for (int stride = 16; stride > 0; stride >>= 1)
                            {
                                low += __shfl_down_sync(0xffffffffu, low, stride);
                                high += __shfl_down_sync(0xffffffffu, high, stride);
                            }
                            if (lane == 0 && col + n < N && ((tile_mask >> r) & 1u))
                                c[static_cast<size_t>(row_base + r) * N + col + n] = low + high;
                        }
                }
            };
            if (aligned)
                stream.template operator()<true>();
            else
                stream.template operator()<false>();
        }
#else
        __trap();
#endif
    }

    template <int WeightDtype, bool HalfActivation, int TileRows, class Rows>
    bool launch_held_rows_tiled(const Fp32BatchedProjectionPointers &operands, int m, int n, int k, int batches, cudaStream_t stream,
                                Rows row_range)
    {
        constexpr int kColumns = 3;
        constexpr int kSteps = (TileRows == 6) ? 4 : 2;
        constexpr int kRoundColumns = kColumns * TINY_PROJECTION_WARPS;
        int device = 0;
        if (cudaGetDevice(&device) != cudaSuccess) return true;
        const auto &hardware = ::llaminar2::cudaHardwareMetadata().at(device);
        const int processors = hardware.sm_count;
        if (hardware.sm_major != 9 || hardware.sm_minor != 0) return false;
        if (k <= 0 || k > TINY_PROJECTION_HELD_ROW || k % (kSteps * TINY_FP32_BLOCK) != 0) return false;
        if (n / (4 * kRoundColumns) < processors) return false;
        const int smem = TileRows * k * static_cast<int>(sizeof(float));
        const int max_smem = TileRows * TINY_PROJECTION_HELD_ROW * static_cast<int>(sizeof(float));
        const auto kernel = floating_tiny_block_held_rows_tiled_projection_kernel<WeightDtype, HalfActivation, TileRows, Rows>;
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, max_smem) != cudaSuccess) return true;
        const int rounds = (n + kRoundColumns - 1) / kRoundColumns;
        const int blocks = rounds < processors ? rounds : processors;
        kernel<<<dim3(blocks, 1, batches), TINY_FP32_BLOCK, smem, stream>>>(operands, m, n, k, row_range);
        return true;
    }

    /** @brief Split one FP32 activation into 3 exact BF16 limbs (21-bit mantissa, < 5e-7 rel error vs FP32). */
    __device__ __forceinline__ void split3_bf16_limbs(float v, uint16_t &h0, uint16_t &h1, uint16_t &h2)
    {
        const __nv_bfloat16 b0 = __float2bfloat16_rn(v);
        const float r1 = isfinite(v) ? (v - __bfloat162float(b0)) : 0.f;
        const __nv_bfloat16 b1 = __float2bfloat16_rn(r1);
        const float r2 = r1 - __bfloat162float(b1);
        const __nv_bfloat16 b2 = __float2bfloat16_rn(r2);
        h0 = __bfloat16_as_ushort(b0);
        h1 = __bfloat16_as_ushort(b1);
        h2 = __bfloat16_as_ushort(b2);
    }

    /**
     * @brief Batch-invariant sm_80+ 3-limb exact BF16 Tensor-Core LM-head (`BM=32, BN=128|256, BK=64`, 3-stage XOR-swizzled B `cp.async`, `ldmatrix.m8n8.x4`, 256 threads).
     *
     * Computes `C[M, N] = A_fp32[M, K] @ B_bf16[N, K]^T` via `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
     * with 3-limb BF16 activation decomposition (21-bit mantissa, exact 7-bit BF16 weights, FP32 accumulation) in
     * fixed ascending `BK=64` (128-byte coalesced HBM3 cache-line) order. On Hopper (`sm_90+`), `BN=256` fits in
     * 108 KiB SMEM (2 CTAs/SM = 264 concurrent CTAs >= 253 blocks for N=64,640: single-wave execution with 2x less
     * A/split3 work and 16.9 MB B in flight); on `sm_80..89`, `BN=128` fits in 60 KiB SMEM. Uses XOR-swizzled
     * 64-element rows with zero bank conflicts and `ldmatrix.sync.aligned.m8n8.x4` for 4x fewer SMEM loads, preserving
     * exact 0-ULP `M=1 == M=2..32` equivalence.
     */
    template <int BN>
    constexpr int exact3LimbTCLMHeadSmemBytes()
    {
        return (3 * BN * 64 + 3 * 32 * 64) * static_cast<int>(sizeof(uint16_t)); // BN=256: 110,592 B (108 KiB); BN=128: 61,440 B (60 KiB)
    }

    template <int BN, class Rows>
    __global__ __launch_bounds__(256, 2)
    void fp32_x_bf16_exact_3limb_tc_lmhead_kernel(
        const float *__restrict__ A,
        const uint16_t *__restrict__ B_bf16,
        float *__restrict__ C,
        int M, int N, int K,
        const __grid_constant__ Rows row_range)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        static_assert(BN == 128 || BN == 256);
        constexpr int BM = 32;
        constexpr int BK = 64;
        constexpr int kStagesB = 3;
        constexpr int kWarpN = BN / 8;     // 16 (BN=128) or 32 (BN=256)
        constexpr int kNI = kWarpN / 8;    // 2 or 4
        constexpr int kNPairs = kNI / 2;   // 1 or 2

        const int m_base = static_cast<int>(blockIdx.y) * BM;
        const int n_base = static_cast<int>(blockIdx.x) * BN;
        if (m_base >= M || n_base >= N) return;

        const int rem_m = M - m_base;
        const int tile_m = rem_m < BM ? rem_m : BM;
        uint32_t active_mask = 0u;
        #pragma unroll
        for (int rb = 0; rb < BM; rb += 8)
        {
            if (rb < tile_m)
            {
                const auto sub = row_range.template nativeTile<8>(m_base + rb, m_base + tile_m);
                if (!sub.empty())
                {
                    const int lim = (rb + 8 <= tile_m) ? 8 : (tile_m - rb);
                    #pragma unroll
                    for (int r = 0; r < 8; ++r)
                        if (r < lim && sub.contains(r)) active_mask |= (1u << (rb + r));
                }
            }
        }
        if (active_mask == 0u) return;
        const bool has_hi = (active_mask >> 16) != 0u;

        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int group_id = lane >> 2;
        const int tid_in_group = lane & 3;
        const int warp_n = warp * kWarpN;

        extern __shared__ __align__(16) uint16_t smem_raw[];
        uint16_t (*const smem_b)[BN][BK] = reinterpret_cast<uint16_t (*)[BN][BK]>(smem_raw);
        uint16_t (*const smem_a)[BM][BK] = reinterpret_cast<uint16_t (*)[BM][BK]>(smem_raw + kStagesB * BN * BK);

        const int b_row0 = tid >> 3;      // 0..31 (8 threads per row -> exact 128-byte coalesced HBM3 line!)
        const int b_c = tid & 7;          // 0..7 (16B chunk index)
        const int b_col = b_c * 8;        // 0, 8, ..., 56
        const int b_c_swiz = b_c ^ (b_row0 & 7);
        const int a_row0 = tid >> 4;      // 0..15 (16 threads per row -> exact 256-byte coalesced L2 load!)
        const int a_sub = tid & 15;       // 0..15 (4 floats per thread)
        const int a_col = a_sub * 4;      // 0, 4, ..., 60
        const int a_c_swiz = (a_sub >> 1) ^ (a_row0 & 7);
        const int a_dst_col = a_c_swiz * 8 + ((a_sub & 1) << 2);
        const size_t k_sz = static_cast<size_t>(K);
        const int num_tiles = K / BK;

        const auto issue_b_stage = [&](int tile_idx, int stage) {
            const int k0 = tile_idx * BK;
            #pragma unroll
            for (int q = 0; q < BN / 32; ++q)
            {
                const int row = b_row0 + q * 32;
                const int gc = n_base + row;
                uint16_t *const dst = &smem_b[stage][row][b_c_swiz * 8];
                if (gc < N)
                {
                    const unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
                    const void *const src = B_bf16 + static_cast<size_t>(gc) * k_sz + static_cast<size_t>(k0 + b_col);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(src) : "memory");
                }
                else
                {
                    *reinterpret_cast<uint4 *>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        };

        const auto load_a_stage = [&](int tile_idx) {
            const int k0 = tile_idx * BK;
            #pragma unroll
            for (int half = 0; half < 2; ++half)
            {
                if (half == 1 && !has_hi) break;
                const int r = a_row0 + half * 16;
                if ((active_mask >> r) & 1u)
                {
                    const float4 va = __ldg(reinterpret_cast<const float4 *>(
                        A + static_cast<size_t>(m_base + r) * k_sz + static_cast<size_t>(k0 + a_col)));
                    uint16_t h0[4], h1[4], h2[4];
                    split3_bf16_limbs(va.x, h0[0], h1[0], h2[0]);
                    split3_bf16_limbs(va.y, h0[1], h1[1], h2[1]);
                    split3_bf16_limbs(va.z, h0[2], h1[2], h2[2]);
                    split3_bf16_limbs(va.w, h0[3], h1[3], h2[3]);
                    *reinterpret_cast<uint2 *>(&smem_a[0][r][a_dst_col]) =
                        make_uint2(uint32_t(h0[0]) | (uint32_t(h0[1]) << 16), uint32_t(h0[2]) | (uint32_t(h0[3]) << 16));
                    *reinterpret_cast<uint2 *>(&smem_a[1][r][a_dst_col]) =
                        make_uint2(uint32_t(h1[0]) | (uint32_t(h1[1]) << 16), uint32_t(h1[2]) | (uint32_t(h1[3]) << 16));
                    *reinterpret_cast<uint2 *>(&smem_a[2][r][a_dst_col]) =
                        make_uint2(uint32_t(h2[0]) | (uint32_t(h2[1]) << 16), uint32_t(h2[2]) | (uint32_t(h2[3]) << 16));
                }
                else
                {
                    *reinterpret_cast<uint2 *>(&smem_a[0][r][a_dst_col]) = make_uint2(0u, 0u);
                    *reinterpret_cast<uint2 *>(&smem_a[1][r][a_dst_col]) = make_uint2(0u, 0u);
                    *reinterpret_cast<uint2 *>(&smem_a[2][r][a_dst_col]) = make_uint2(0u, 0u);
                }
            }
        };

        // Prime 2 stages of B (3-stage ring -> 2 stages in flight while 3rd is consumed).
        issue_b_stage(0, 0);
        if (num_tiles > 1) issue_b_stage(1, 1);
        load_a_stage(0);

        float acc[2][kNI][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < kNI; ++ni)
                #pragma unroll
                for (int e = 0; e < 4; ++e)
                    acc[mi][ni][e] = 0.0f;

        const int b_ld_lane_row = ((lane >> 4) * 8) + (lane & 7);
        const int b_ld_k_half = (lane >> 3) & 1;
        const int a_ld_lane_row = (((lane >> 3) & 1) * 8) + (lane & 7);
        const int a_ld_k_half = lane >> 4;

        int b_stage = 0;
#pragma unroll 1
        for (int tile = 0; tile < num_tiles; ++tile)
        {
            const int rem = num_tiles - 1 - tile;
            if (rem >= 1) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();

            if (tile + 2 < num_tiles)
            {
                const int next2_stage = (b_stage == 0) ? 2 : (b_stage - 1);
                issue_b_stage(tile + 2, next2_stage);
            }

            #pragma unroll
            for (int ks = 0; ks < BK; ks += 16)
            {
                const int c0 = ks >> 3;
                uint32_t b_lo[kNI], b_hi[kNI];
                #pragma unroll
                for (int np = 0; np < kNPairs; ++np)
                {
                    const int brow = warp_n + np * 16 + b_ld_lane_row;
                    const int bc = (c0 + b_ld_k_half) ^ (brow & 7);
                    const unsigned b_addr = static_cast<unsigned>(__cvta_generic_to_shared(&smem_b[b_stage][brow][bc * 8]));
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                        : "=r"(b_lo[np * 2]), "=r"(b_hi[np * 2]), "=r"(b_lo[np * 2 + 1]), "=r"(b_hi[np * 2 + 1])
                        : "r"(b_addr));
                }

                #pragma unroll
                for (int limb = 0; limb < 3; ++limb)
                {
                    const int ac0 = (c0 + a_ld_k_half) ^ (a_ld_lane_row & 7);
                    const unsigned a_addr0 = static_cast<unsigned>(__cvta_generic_to_shared(&smem_a[limb][a_ld_lane_row][ac0 * 8]));
                    uint32_t a0, a1, a2, a3;
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_addr0));
                    #pragma unroll
                    for (int ni = 0; ni < kNI; ++ni)
                    {
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc[0][ni][0]), "+f"(acc[0][ni][1]), "+f"(acc[0][ni][2]), "+f"(acc[0][ni][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_lo[ni]), "r"(b_hi[ni]));
                    }
                    if (has_hi)
                    {
                        const unsigned a_addr1 = static_cast<unsigned>(__cvta_generic_to_shared(&smem_a[limb][16 + a_ld_lane_row][ac0 * 8]));
                        uint32_t p0, p1, p2, p3;
                        asm volatile(
                            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                            : "=r"(p0), "=r"(p1), "=r"(p2), "=r"(p3) : "r"(a_addr1));
                        #pragma unroll
                        for (int ni = 0; ni < kNI; ++ni)
                        {
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                : "+f"(acc[1][ni][0]), "+f"(acc[1][ni][1]), "+f"(acc[1][ni][2]), "+f"(acc[1][ni][3])
                                : "r"(p0), "r"(p1), "r"(p2), "r"(p3), "r"(b_lo[ni]), "r"(b_hi[ni]));
                        }
                    }
                }
            }

            if (tile + 1 < num_tiles)
            {
                __syncthreads();
                load_a_stage(tile + 1);
            }
            b_stage = (b_stage == 2) ? 0 : (b_stage + 1);
        }

        const size_t n_sz = static_cast<size_t>(N);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
        {
            if (mi == 1 && !has_hi) break;
            const int r0 = mi * 16 + group_id;
            const int r1 = r0 + 8;
            const bool act0 = ((active_mask >> r0) & 1u) != 0u;
            const bool act1 = ((active_mask >> r1) & 1u) != 0u;
            #pragma unroll
            for (int ni = 0; ni < kNI; ++ni)
            {
                const int c0 = n_base + warp_n + ni * 8 + tid_in_group * 2;
                const int c1 = c0 + 1;
                if (act0)
                {
                    if (c0 < N) C[static_cast<size_t>(m_base + r0) * n_sz + c0] = acc[mi][ni][0];
                    if (c1 < N) C[static_cast<size_t>(m_base + r0) * n_sz + c1] = acc[mi][ni][1];
                }
                if (act1)
                {
                    if (c0 < N) C[static_cast<size_t>(m_base + r1) * n_sz + c0] = acc[mi][ni][2];
                    if (c1 < N) C[static_cast<size_t>(m_base + r1) * n_sz + c1] = acc[mi][ni][3];
                }
            }
        }
#else
        __trap();
#endif
    }

    /**
     * @brief Branchless 1-pass `ColsPerCta x FixedRows` streaming accumulator loop (0-ULP, exact stride-256 order).
     */
    template <int WeightDtype, bool HalfActivation, int ColsPerCta, int FixedRows>
    __device__ __forceinline__ void accumulate_multirow_prefix_fixed(
        const float *__restrict__ a,
        const float *__restrict__ b,
        int n_base, int N, int K, int rb, int tid, bool full_c,
        float (&sums)[ColsPerCta][8])
    {
        const size_t k_sz = static_cast<size_t>(K);
        size_t b_off = static_cast<size_t>(n_base) * k_sz + static_cast<size_t>(tid);
        size_t a_off = static_cast<size_t>(rb) * k_sz + static_cast<size_t>(tid);
#pragma unroll 1
        for (int k = tid; k < K; k += TINY_FP32_BLOCK)
        {
            float w[ColsPerCta];
            #pragma unroll
            for (int ci = 0; ci < ColsPerCta; ++ci)
                w[ci] = (full_c || n_base + ci < N)
                    ? projection_weight_cs<WeightDtype>(b, b_off + static_cast<size_t>(ci) * k_sz)
                    : 0.0f;
            #pragma unroll
            for (int r = 0; r < FixedRows; ++r)
            {
                const float av = projection_activation_ldg<HalfActivation>(a, a_off + static_cast<size_t>(r) * k_sz);
                #pragma unroll
                for (int ci = 0; ci < ColsPerCta; ++ci)
                    sums[ci][r] += av * w[ci];
            }
            b_off += TINY_FP32_BLOCK;
            a_off += TINY_FP32_BLOCK;
        }
    }

    /**
     * @brief Inlined 1-pass partial-mask helper for `floating_tiny_block_multirow_projection_kernel` (`0-ULP`, `STACK:0`, `LOCAL:0`).
     *
     * Runs on the early-return `active_mask != kFullMask` path before the full-mask `ColsPerCta x MaxRows`
     * accumulator lifetime begins. Uses full `ColsPerCta` width (`6x8 = 48` FP32 accumulators <= full-mask
     * budget) so both `A` and `B` are read ONCE per 8-row tile (eliminating `kSubCols=2` 3-pass `A` replay
     * on `dyn15`!). Dispatches every contiguous prefix mask (`1..8` rows) to a zero-branch inner loop so
     * every dynamic MTP depth (`live_m = 1..15`) runs branch-free, plus an exact arbitrary-mask fallback.
     */
    template <int WeightDtype, bool HalfActivation, int MaxRows, int ColsPerCta>
    __device__ __forceinline__ void run_multirow_partial_mask(
        const float *__restrict__ a,
        const float *__restrict__ b,
        float *__restrict__ c,
        float (*parts)[TINY_FP32_BLOCK],
        int n_base, int N, int K, uint32_t active_mask)
    {
        // MaxRows >= 16 (128-reg budget at 2 CTAs/SM, covering f15 & dyn15) runs full
        // ColsPerCta (6x8 = 48 accs, single pass over both A and B!) across all 8
        // branchless prefix widths. Smaller MaxRows (80-reg budget at 3 CTAs/SM) splits
        // 6 cols into 2x3 (24 accs) to stay strictly spill-free with branchless prefixes.
        constexpr int kSubCols = (MaxRows >= 16) ? ColsPerCta : ((ColsPerCta == 6) ? 3 : ColsPerCta);
        static_assert((ColsPerCta % kSubCols) == 0);
        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const size_t k_sz = static_cast<size_t>(K);

#pragma unroll 1
        for (int rb = 0; rb < MaxRows; rb += 8)
        {
            const uint32_t block_mask = (active_mask >> rb) & 0xFFu;
            if (block_mask == 0u) continue;

#pragma unroll 1
            for (int cb = 0; cb < ColsPerCta; cb += kSubCols)
            {
                const int col0 = n_base + cb;
                if (col0 >= N) break;
                const bool full_c = (col0 + kSubCols <= N);

                float sums[kSubCols][8];
                #pragma unroll
                for (int ci = 0; ci < kSubCols; ++ci)
                    #pragma unroll
                    for (int r = 0; r < 8; ++r)
                        sums[ci][r] = 0.0f;

                switch (block_mask)
                {
                case 0xFFu: accumulate_multirow_prefix_fixed<WeightDtype, HalfActivation, kSubCols, 8>(a, b, col0, N, K, rb, tid, full_c, sums); break;
                case 0x7Fu: accumulate_multirow_prefix_fixed<WeightDtype, HalfActivation, kSubCols, 7>(a, b, col0, N, K, rb, tid, full_c, sums); break;
                case 0x3Fu: accumulate_multirow_prefix_fixed<WeightDtype, HalfActivation, kSubCols, 6>(a, b, col0, N, K, rb, tid, full_c, sums); break;
                case 0x1Fu: accumulate_multirow_prefix_fixed<WeightDtype, HalfActivation, kSubCols, 5>(a, b, col0, N, K, rb, tid, full_c, sums); break;
                case 0x0Fu: accumulate_multirow_prefix_fixed<WeightDtype, HalfActivation, kSubCols, 4>(a, b, col0, N, K, rb, tid, full_c, sums); break;
                case 0x07u: accumulate_multirow_prefix_fixed<WeightDtype, HalfActivation, kSubCols, 3>(a, b, col0, N, K, rb, tid, full_c, sums); break;
                case 0x03u: accumulate_multirow_prefix_fixed<WeightDtype, HalfActivation, kSubCols, 2>(a, b, col0, N, K, rb, tid, full_c, sums); break;
                case 0x01u: accumulate_multirow_prefix_fixed<WeightDtype, HalfActivation, kSubCols, 1>(a, b, col0, N, K, rb, tid, full_c, sums); break;
                default:
                {
                    size_t b_off = static_cast<size_t>(col0) * k_sz + static_cast<size_t>(tid);
                    size_t a_off = static_cast<size_t>(rb) * k_sz + static_cast<size_t>(tid);
#pragma unroll 1
                    for (int k = tid; k < K; k += TINY_FP32_BLOCK)
                    {
                        float w[kSubCols];
                        #pragma unroll
                        for (int ci = 0; ci < kSubCols; ++ci)
                            w[ci] = (full_c || col0 + ci < N)
                                ? projection_weight_cs<WeightDtype>(b, b_off + static_cast<size_t>(ci) * k_sz)
                                : 0.0f;
                        #pragma unroll
                        for (int r = 0; r < 8; ++r)
                        {
                            if ((block_mask >> r) & 1u)
                            {
                                const float av = projection_activation_ldg<HalfActivation>(a, a_off + static_cast<size_t>(r) * k_sz);
                                #pragma unroll
                                for (int ci = 0; ci < kSubCols; ++ci)
                                    sums[ci][r] += av * w[ci];
                            }
                        }
                        b_off += TINY_FP32_BLOCK;
                        a_off += TINY_FP32_BLOCK;
                    }
                    break;
                }
                }

                #pragma unroll
                for (int ci = 0; ci < kSubCols; ++ci)
                {
                    const int col = col0 + ci;
                    if (!full_c && col >= N) break;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r)
                        if ((block_mask >> r) & 1u) parts[r][tid] = sums[ci][r];
                    __syncthreads();
                    if ((block_mask >> warp) & 1u)
                    {
                        const float result = reduce_tiny_block_256_warp(parts[warp], lane);
                        if (lane == 0)
                            c[static_cast<size_t>(rb + warp) * static_cast<size_t>(N) + col] = result;
                    }
                    if (ci + 1 < kSubCols || cb + kSubCols < ColsPerCta || rb + 8 < MaxRows)
                        __syncthreads();
                }
            }
        }
    }

    /**
     * @brief Multi-row (2 <= M <= 16) 1-pass zero-barrier streaming schedule (0-ULP, 0B spills).
     *
     * Full-mask bursts (`active_mask == 0xFFu` for `MaxRows == 8` at `3` CTAs/SM, `0xFFFFu` for
     * `MaxRows == 16` at `2` CTAs/SM) execute a pure branchless 1-pass streaming K-loop (`ld.global.cs`
     * on `B`, `__ldg` on `A`, zero K-loop barriers, `8 KB` SMEM). Partial/dynamic masks (`dyn15`,
     * tree verification) take the early-return `__forceinline__` full-`ColsPerCta` helper with
     * branchless prefix loops (`1..8` rows) and an exact arbitrary-mask path so they read both `A`
     * and `B` once per 8-row tile without bloating the full-row register allocation.
     */
    template <int WeightDtype, bool HalfActivation, int MaxRows, class Rows = llaminar2::FloatingProjectionPrefixRows,
              int ColsPerCta = 6>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 900 || __CUDA_ARCH__ >= 1200)
    __global__ __launch_bounds__(TINY_FP32_BLOCK, MaxRows == 8 ? 2 : 1)
#else
    __global__ __launch_bounds__(TINY_FP32_BLOCK, MaxRows == 8 ? 3 : 2)
#endif
    void floating_tiny_block_multirow_projection_kernel(
        const __grid_constant__ Fp32BatchedProjectionPointers operands, int M, int N, int K,
        const __grid_constant__ Rows row_range)
    {
        static_assert(MaxRows == 8 || MaxRows == 12 || MaxRows == 16 || MaxRows == 24 || MaxRows == 32);
        static_assert(ColsPerCta == 2 || ColsPerCta == 4 || ColsPerCta == 6);
        const int n_base = static_cast<int>(blockIdx.x) * ColsPerCta;
        const int row_offset = static_cast<int>(blockIdx.y) * MaxRows;
        const int batch = static_cast<int>(blockIdx.z);
        if (n_base >= N || row_offset >= M) return;

        uint32_t active_mask = 0u;
        const int rem_m = M - row_offset;
        const int clamped_m = rem_m < MaxRows ? rem_m : MaxRows;
        #pragma unroll
        for (int rb = 0; rb < MaxRows; rb += 8)
        {
            if (rb < clamped_m)
            {
                const auto tile = row_range.template nativeTile<8>(row_offset + rb, row_offset + clamped_m);
                if (!tile.empty())
                {
                    const int lim = (rb + 8 <= clamped_m) ? 8 : (clamped_m - rb);
                    #pragma unroll
                    for (int r = 0; r < 8; ++r)
                        if (r < lim && tile.contains(r)) active_mask |= (1u << (rb + r));
                }
            }
        }
        if (active_mask == 0u) return;

        const float *__restrict__ a_base = operands.A[batch];
        const float *__restrict__ b = operands.B[batch];
        float *__restrict__ c_base = operands.C[batch];
        if (!a_base || !b || !c_base) return;

        const float *__restrict__ a = a_base + (HalfActivation
            ? (static_cast<size_t>(row_offset) * static_cast<size_t>(K)) / 2u
            : static_cast<size_t>(row_offset) * static_cast<size_t>(K));
        float *__restrict__ c = c_base + static_cast<size_t>(row_offset) * static_cast<size_t>(N);

        __shared__ float parts[8][TINY_FP32_BLOCK];

        constexpr uint32_t kFullMask = MaxRows >= 32 ? 0xffffffffu : ((1u << MaxRows) - 1u);
        if constexpr (std::is_same_v<Rows, llaminar2::FloatingProjectionRows>)
        {
            run_multirow_partial_mask<WeightDtype, HalfActivation, MaxRows, ColsPerCta>(
                a, b, c, parts, n_base, N, K, active_mask);
            return;
        }
        else
        {
        if (active_mask != kFullMask)
        {
            run_multirow_partial_mask<WeightDtype, HalfActivation, MaxRows, ColsPerCta>(
                a, b, c, parts, n_base, N, K, active_mask);
            return;
        }

        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const bool full_c = (n_base + ColsPerCta <= N);
        const size_t k_sz = static_cast<size_t>(K);

        float sums[ColsPerCta][MaxRows];
        #pragma unroll
        for (int ci = 0; ci < ColsPerCta; ++ci)
            #pragma unroll
            for (int r = 0; r < MaxRows; ++r)
                sums[ci][r] = 0.0f;

        size_t b_off = static_cast<size_t>(n_base) * k_sz + static_cast<size_t>(tid);
        size_t a_off = static_cast<size_t>(tid);
#pragma unroll 1
        for (int k = tid; k < K; k += TINY_FP32_BLOCK)
        {
            float w[ColsPerCta];
            #pragma unroll
            for (int ci = 0; ci < ColsPerCta; ++ci)
                w[ci] = (full_c || n_base + ci < N)
                    ? projection_weight_cs<WeightDtype>(b, b_off + static_cast<size_t>(ci) * k_sz)
                    : 0.0f;
            #pragma unroll
            for (int r = 0; r < MaxRows; ++r)
            {
                const float av = projection_activation_ldg<HalfActivation>(a, a_off + static_cast<size_t>(r) * k_sz);
                #pragma unroll
                for (int ci = 0; ci < ColsPerCta; ++ci)
                    sums[ci][r] += av * w[ci];
            }
            b_off += TINY_FP32_BLOCK;
            a_off += TINY_FP32_BLOCK;
        }

        #pragma unroll
        for (int ci = 0; ci < ColsPerCta; ++ci)
        {
            const int col = n_base + ci;
            if (!full_c && col >= N) break;
            #pragma unroll
            for (int rb = 0; rb < MaxRows; rb += 8)
            {
                constexpr int rEnd = 8;
                const int live = (rb + rEnd <= MaxRows) ? rEnd : (MaxRows - rb);
                #pragma unroll
                for (int r = 0; r < rEnd; ++r)
                    if (r < live) parts[r][tid] = sums[ci][rb + r];
                __syncthreads();
                if (warp < live)
                {
                    const float result = reduce_tiny_block_256_warp(parts[warp], lane);
                    if (lane == 0)
                        c[static_cast<size_t>(rb + warp) * static_cast<size_t>(N) + col] = result;
                }
                if (ci + 1 < ColsPerCta || rb + 8 < MaxRows)
                    __syncthreads();
            }
        }
        }
    }

    /**
     * @brief sm_86+ TF32 Tensor-Core GEMM for wide non-verifier BF16-weight prefill (e.g. PLE).
     *
     * Computes `C[M, N] = A_fp32[M, K] @ B_bf16[N, K]^T` in fixed BK=16 ascending K-tile order
     * (100% batch-invariant across M, zero spills, zero workspace) using `mma.sync.m16n8k8.tf32`
     * (10-bit TF32 A mantissa, exact 7-bit BF16 B mantissa, FP32 accumulation).
     */
    __global__ __launch_bounds__(128, 4)
    void fp32_x_bf16_prefill_tc_gemm_kernel(
        const float *__restrict__ A,
        const uint16_t *__restrict__ B_bf16,
        float *__restrict__ C,
        int M,
        int N,
        int K)
    {
        constexpr int BM = 64;
        constexpr int BN = 64;
        constexpr int BK = 16;
        constexpr int kPad = 4; // Stride 20 floats -> bank-conflict-free SMEM reads

        const int m_base = static_cast<int>(blockIdx.y) * BM;
        const int n_base = static_cast<int>(blockIdx.x) * BN;
        if (m_base >= M || n_base >= N) return;

        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int warp_m = (warp >> 1) * 32;
        const int warp_n = (warp & 1) * 32;
        const int group_id = lane >> 2;
        const int tid_in_group = lane & 3;
        const int load_row = tid >> 2;         // 0..31
        const int load_col = (tid & 3) * 4;    // 0, 4, 8, 12

        __shared__ alignas(16) float smem_a[BM][BK + kPad];
        __shared__ alignas(16) float smem_b[BN][BK + kPad];

        float acc[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                #pragma unroll
                for (int e = 0; e < 4; ++e)
                    acc[mi][ni][e] = 0.0f;

        const bool k_aligned4 = ((K & 3) == 0);
        for (int k0 = 0; k0 < K; k0 += BK)
        {
            const int gk = k0 + load_col;
            const bool full_k4 = k_aligned4 && (gk + 3 < K);
            #pragma unroll
            for (int half = 0; half < 2; ++half)
            {
                const int r = load_row + half * 32;
                const int gr = m_base + r;
                if (gr < M && full_k4)
                {
                    const float4 va = __ldg(reinterpret_cast<const float4 *>(
                        A + static_cast<size_t>(gr) * K + gk));
                    smem_a[r][load_col + 0] = va.x;
                    smem_a[r][load_col + 1] = va.y;
                    smem_a[r][load_col + 2] = va.z;
                    smem_a[r][load_col + 3] = va.w;
                }
                else
                {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        smem_a[r][load_col + j] = (gr < M && gk + j < K)
                            ? A[static_cast<size_t>(gr) * K + gk + j] : 0.0f;
                }

                const int c = load_row + half * 32;
                const int gc = n_base + c;
                if (gc < N && full_k4)
                {
                    const uint2 w2 = __ldg(reinterpret_cast<const uint2 *>(
                        B_bf16 + static_cast<size_t>(gc) * K + gk));
                    smem_b[c][load_col + 0] = __uint_as_float((w2.x & 0xffffu) << 16);
                    smem_b[c][load_col + 1] = __uint_as_float(w2.x & 0xffff0000u);
                    smem_b[c][load_col + 2] = __uint_as_float((w2.y & 0xffffu) << 16);
                    smem_b[c][load_col + 3] = __uint_as_float(w2.y & 0xffff0000u);
                }
                else
                {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        smem_b[c][load_col + j] = (gc < N && gk + j < K)
                            ? bf16_bits_to_float(B_bf16[static_cast<size_t>(gc) * K + gk + j]) : 0.0f;
                }
            }
            __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            #pragma unroll
            for (int ks = 0; ks < BK; ks += 8)
            {
                uint32_t a_hi[2][4];
                uint32_t a_lo[2][4];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi)
                {
                    const int mr = warp_m + mi * 16 + group_id;
                    const float fa[4] = {
                        smem_a[mr][ks + tid_in_group],
                        smem_a[mr + 8][ks + tid_in_group],
                        smem_a[mr][ks + tid_in_group + 4],
                        smem_a[mr + 8][ks + tid_in_group + 4]
                    };
                    #pragma unroll
                    for (int e = 0; e < 4; ++e)
                    {
                        uint32_t hi_u;
                        asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(hi_u) : "f"(fa[e]));
                        const float rem = fa[e] - __uint_as_float(hi_u);
                        uint32_t lo_u;
                        asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(lo_u) : "f"(rem));
                        a_hi[mi][e] = hi_u;
                        a_lo[mi][e] = lo_u;
                    }
                }
                uint32_t b_reg[4][2];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                {
                    const int nc = warp_n + ni * 8 + group_id;
                    // BF16 expanded to FP32 already has 0 in bits [15:0], so bit pattern is exact TF32!
                    b_reg[ni][0] = __float_as_uint(smem_b[nc][ks + tid_in_group]);
                    b_reg[ni][1] = __float_as_uint(smem_b[nc][ks + tid_in_group + 4]);
                }
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi)
                {
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni)
                    {
                        asm volatile(
                            "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]),
                              "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                            : "r"(a_hi[mi][0]), "r"(a_hi[mi][1]),
                              "r"(a_hi[mi][2]), "r"(a_hi[mi][3]),
                              "r"(b_reg[ni][0]), "r"(b_reg[ni][1]));
                        asm volatile(
                            "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]),
                              "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                            : "r"(a_lo[mi][0]), "r"(a_lo[mi][1]),
                              "r"(a_lo[mi][2]), "r"(a_lo[mi][3]),
                              "r"(b_reg[ni][0]), "r"(b_reg[ni][1]));
                    }
                }
            }
#else
            #pragma unroll
            for (int ks = 0; ks < BK; ++ks)
            {
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi)
                {
                    const int mr = warp_m + mi * 16 + group_id;
                    const float a0 = smem_a[mr][ks];
                    const float a1 = smem_a[mr + 8][ks];
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni)
                    {
                        const int nc = warp_n + ni * 8 + tid_in_group * 2;
                        const float b0 = smem_b[nc][ks];
                        const float b1 = smem_b[nc + 1][ks];
                        acc[mi][ni][0] = fmaf(a0, b0, acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf(a0, b1, acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf(a1, b0, acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf(a1, b1, acc[mi][ni][3]);
                    }
                }
            }
#endif
            __syncthreads();
        }

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
        {
            const int r0 = m_base + warp_m + mi * 16 + group_id;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
            {
                const int c0 = n_base + warp_n + ni * 8 + tid_in_group * 2;
                const int c1 = c0 + 1;
                if (r0 < M)
                {
                    if (c0 < N) C[static_cast<size_t>(r0) * N + c0] = acc[mi][ni][0];
                    if (c1 < N) C[static_cast<size_t>(r0) * N + c1] = acc[mi][ni][1];
                }
                if (r1 < M)
                {
                    if (c0 < N) C[static_cast<size_t>(r1) * N + c0] = acc[mi][ni][2];
                    if (c1 < N) C[static_cast<size_t>(r1) * N + c1] = acc[mi][ni][3];
                }
            }
        }
    }

    /**
     * @brief Load one down-projection weight as FP32 for fused verifier rows.
     *
     * The public C++ adapter stores the persistent weight pointer as `void *`.
     * This helper keeps the dtype-dependent reinterpret casts in one place so
     * the verifier kernel itself can keep a single fixed reduction body for
     * FP32, FP16, and BF16 weights.
     * @param weights Stable native down-projection matrix.
     * @param index Element offset in that native format.
     * @param weight_dtype Validated SwiGLU bridge encoding.
     * @return Exactly expanded FP32 weight.
     */
    __device__ __forceinline__ float load_swiglu_down_weight(
        const void *__restrict__ weights,
        size_t index,
        int weight_dtype)
    {
        if (weight_dtype == TINY_SWIGLU_DOWN_WEIGHT_FP32)
            return reinterpret_cast<const float *>(weights)[index];

        const uint16_t bits = reinterpret_cast<const uint16_t *>(weights)[index];
        return (weight_dtype == TINY_SWIGLU_DOWN_WEIGHT_BF16)
                   ? bf16_bits_to_float(bits)
                   : fp16_bits_to_float(bits);
    }

    /**
     * @brief Project one output per warp with the fixed 256-part arithmetic tree.
     *
     * Lane L carries the old threads L, L+32, ..., L+224 in eight independent
     * accumulators. Each still visits K with stride 256. Register additions
     * implement the old strides 128, 64 and 32; warp shuffles implement strides
     * 16 through 1. Thus the physical launch changes but every FP32 addition
     * and multiply-add retains its original operands and parenthesization.
     * Eight warps produce eight neighboring columns without shared memory or
     * block barriers. Tail columns return as complete warps before shuffles.
     *
     * @tparam WeightDtype FP32, FP16 or BF16 persistent weight encoding.
     * @param operands Device addresses of activations [M,K], native weights [N,K] and disjoint outputs [M,N].
     * @param M Number of independent activation rows.
     * @param N Number of output columns per projection.
     * @param K Reduction width; positive unaligned tails are supported.
     */
    template <int WeightDtype, bool HalfActivation = false, class Rows = llaminar2::FloatingProjectionPrefixRows>
    __global__ __launch_bounds__(TINY_FP32_BLOCK)
        void floating_tiny_warp_projection_kernel(
            const __grid_constant__ Fp32BatchedProjectionPointers operands,
            int M,
            int N,
            int K,
            const __grid_constant__ Rows row_range)
    {
        constexpr int warp_size = TINY_PROJECTION_WARP_SIZE;
        constexpr int partials_per_lane = TINY_FP32_BLOCK / warp_size;
        const int lane = static_cast<int>(threadIdx.x) % warp_size;
        const int n = static_cast<int>(blockIdx.x) * TINY_PROJECTION_WARPS +
                      static_cast<int>(threadIdx.x) / warp_size;
        const int m = static_cast<int>(blockIdx.y);
        const int batch = static_cast<int>(blockIdx.z);
        if (!row_range.rowIsActiveUniform(m) || n >= N)
            return;

        const float *A = operands.A[batch];
        const float *B = operands.B[batch];
        float *C = operands.C[batch];
        if (!A || !B || !C)
            return;

        float sums[partials_per_lane] = {};
        const size_t activation_base = static_cast<size_t>(m) * K;
        const size_t weight_base = static_cast<size_t>(n) * K;
        for (int base = lane; base < K; base += TINY_FP32_BLOCK)
        {
            #pragma unroll
            for (int part = 0; part < partials_per_lane; ++part)
            {
                const int k = base + part * warp_size;
                if (k < K)
                {
                    const float weight = projection_weight<WeightDtype>(B, weight_base + k);
                    sums[part] += projection_activation<HalfActivation>(A, activation_base + k) * weight;
                }
            }
        }

        #pragma unroll
        for (int stride = partials_per_lane / 2; stride > 0; stride >>= 1)
        {
            #pragma unroll
            for (int part = 0; part < stride; ++part)
                sums[part] += sums[part + stride];
        }
        float result = sums[0];
        #pragma unroll
        for (int stride = warp_size / 2; stride > 0; stride >>= 1)
            result += __shfl_down_sync(0xffffffffu, result, stride);
        if (lane == 0)
            C[static_cast<size_t>(m) * N + n] = result;
    }

    /**
     * @brief Select a launch schedule without changing arithmetic or native storage.
     *
     * Decode/verifier batches distribute one dot product across a block; prefill
     * gives each warp a complete dot product. Large batches share both operands
     * across output rows/columns. Every schedule has the same stride-256 tree
     * and needs no persistent workspace. FP16 uses a smaller row tile because
     * its compiled conversion/load schedule favors four rows over eight.
     * @tparam WeightDtype Native weight encoding.
     * @tparam HalfActivation Select actual half A; default retains FP32 A.
     * @param operands Device addresses of the matrices, one set per projection.
     * @param m Activation rows.
     * @param n Output columns.
     * @param k Reduction width.
     * @param batches Number of independent projections.
     * @param stream Exact non-null stream validated by the public launch bridge.
     */
    template <int WeightDtype, bool HalfActivation = false, class Rows = llaminar2::FloatingProjectionPrefixRows>
    void launch_tiny_projection(const Fp32BatchedProjectionPointers &operands, int m, int n, int k,
                                int batches, cudaStream_t stream,
                                Rows row_range)
    {
        if (m < TINY_PROJECTION_PREFILL_MIN_ROWS)
        {
            constexpr bool kCompactRows = std::is_same_v<Rows, llaminar2::FloatingProjectionPrefixRows> ||
                                          std::is_same_v<Rows, llaminar2::FloatingProjectionRequestRows>;
            if constexpr (WeightDtype != TINY_PROJECTION_WEIGHT_FP32 && kCompactRows)
            {
                // Vocabulary heads of grouped decode rows: few rows, many columns. Four long rows are the streams of a joint projection.
                const auto held = [&]<int HeldRows>() {
                    return m == HeldRows && launch_held_rows<WeightDtype, HalfActivation, HeldRows, false, Rows>(operands, n, k, batches, stream, row_range);
                };
                if (m == 4 && launch_held_rows<WeightDtype, HalfActivation, 4, true, Rows>(operands, n, k, batches, stream, row_range)) return;
                if (held.template operator()<2>() || held.template operator()<3>() || held.template operator()<4>() ||
                    held.template operator()<5>() || held.template operator()<6>()) return;
                if (m >= 7 && launch_held_rows_tiled<WeightDtype, HalfActivation, 6, Rows>(operands, m, n, k, batches, stream, row_range))
                    return;
            }
            if (m > 1 && n >= 64)
            {
                constexpr int kCols = std::is_same_v<Rows, llaminar2::FloatingProjectionRows> ? 4 : 6;
                const int grid_cols = (n + kCols - 1) / kCols;
                if constexpr (WeightDtype == TINY_PROJECTION_WEIGHT_BF16 && !HalfActivation && kCompactRows)
                {
                    if (m == 12)
                    {
                        floating_tiny_block_multirow_projection_kernel<WeightDtype, HalfActivation, 12, Rows, kCols>
                            <<<dim3(grid_cols, 1, batches), TINY_FP32_BLOCK, 0, stream>>>(operands, m, n, k, row_range);
                        return;
                    }
                    if (m == 24)
                    {
                        floating_tiny_block_multirow_projection_kernel<WeightDtype, HalfActivation, 24, Rows, 4>
                            <<<dim3((n + 3) / 4, 1, batches), TINY_FP32_BLOCK, 0, stream>>>(operands, m, n, k, row_range);
                        return;
                    }
                    if (m == 32)
                    {
                        floating_tiny_block_multirow_projection_kernel<WeightDtype, HalfActivation, 32, Rows, 2>
                            <<<dim3((n + 1) / 2, 1, batches), TINY_FP32_BLOCK, 0, stream>>>(operands, m, n, k, row_range);
                        return;
                    }
                }
                if (m <= 8)
                    floating_tiny_block_multirow_projection_kernel<WeightDtype, HalfActivation, 8, Rows, kCols>
                        <<<dim3(grid_cols, 1, batches), TINY_FP32_BLOCK, 0, stream>>>(operands, m, n, k, row_range);
                else if (m <= 16)
                    floating_tiny_block_multirow_projection_kernel<WeightDtype, HalfActivation, 16, Rows, kCols>
                        <<<dim3(grid_cols, 1, batches), TINY_FP32_BLOCK, 0, stream>>>(operands, m, n, k, row_range);
                else
                    floating_tiny_block_multirow_projection_kernel<WeightDtype, HalfActivation, 16, Rows, kCols>
                        <<<dim3(grid_cols, (m + 15) / 16, batches), TINY_FP32_BLOCK, 0, stream>>>(operands, m, n, k, row_range);
            }
            else if (m == 1 && n >= 256)
            {
                if constexpr (WeightDtype != TINY_PROJECTION_WEIGHT_FP32)
                    if (streams_held_row(k))
                    {
                        // A failed query stays in cudaGetLastError(), which every public bridge checks after this launch.
                        int device = 0;
                        if (cudaGetDevice(&device) != cudaSuccess) return;
                        const int processors = ::llaminar2::cudaHardwareMetadata().at(device).sm_count;
                        const int live = (n + TINY_PROJECTION_STREAM_COLUMNS - 1) / TINY_PROJECTION_STREAM_COLUMNS;
                        const int resident = TINY_PROJECTION_STREAM_RESIDENTS * processors;
                        floating_tiny_block_m1_streaming_projection_kernel<WeightDtype, HalfActivation, Rows>
                            <<<dim3(live < resident ? live : resident, 1, batches), TINY_FP32_BLOCK, 0, stream>>>(
                                operands, n, k, row_range);
                        return;
                    }
                const int grid_cols = (n + 3) / 4;
                floating_tiny_block_m1_4col_projection_kernel<WeightDtype, HalfActivation, Rows>
                    <<<dim3(grid_cols, 1, batches), TINY_FP32_BLOCK, 0, stream>>>(operands, n, k, row_range);
            }
            else
            {
                floating_tiny_block_projection_kernel<WeightDtype, HalfActivation, Rows>
                    <<<dim3(n, m, batches), TINY_FP32_BLOCK, 0, stream>>>(operands, m, n, k, row_range);
            }
        }
        else if (m >= TINY_PROJECTION_PREFILL_MIN_ROWS &&
                 m < TINY_PROJECTION_SHARED_MIN_ROWS &&
                 n >= 64)
        {
            constexpr int kCols = std::is_same_v<Rows, llaminar2::FloatingProjectionRows> ? 4 : 6;
            floating_tiny_block_multirow_projection_kernel<WeightDtype, HalfActivation, 16, Rows, kCols>
                <<<dim3((n + kCols - 1) / kCols, (m + 15) / 16, batches), TINY_FP32_BLOCK, 0, stream>>>(operands, m, n, k, row_range);
        }
        else if (m >= TINY_PROJECTION_SHARED_MIN_ROWS &&
                 n >= TINY_PROJECTION_SHARED_MIN_COLUMNS &&
                 k >= TINY_PROJECTION_SHARED_MIN_K)
        {
            using Weight = std::conditional_t<WeightDtype == TINY_PROJECTION_WEIGHT_FP32,
                float, std::conditional_t<WeightDtype == TINY_PROJECTION_WEIGHT_FP16,
                                         __half, __nv_bfloat16>>;
            constexpr int rows = WeightDtype == TINY_PROJECTION_WEIGHT_FP16 ? 4 : 8;
            llaminar2::cuda::detail::sharedTinyProjectionKernel<Weight, rows, std::conditional_t<HalfActivation, __half, float>, Rows>
                <<<dim3((n-1)/TINY_PROJECTION_WARPS+1, (m-1)/rows+1, batches),
                   TINY_FP32_BLOCK, 0, stream>>>(operands, m, n, k, row_range);
        }
        else
            floating_tiny_warp_projection_kernel<WeightDtype, HalfActivation, Rows>
                <<<dim3((n + TINY_PROJECTION_WARPS - 1) / TINY_PROJECTION_WARPS, m, batches),
                   TINY_FP32_BLOCK, 0, stream>>>(operands, m, n, k, row_range);
    }

    /**
     * @brief Fuse ragged half projections while retaining each original FP32 operation.
     *
     * The compact column grid selects immutable bindings directly from kernel
     * arguments. There is no device pointer publication, padding, new workspace,
     * or changed reduction partition. Inactive rows retire before operand loads.
     * @tparam FixedK Measured width specialization; zero admits arbitrary K.
     * @tparam Single Elide ragged lookup for the measured one-projection CUDA path.
     * @param g Validated borrowed input/weight/output owners and column ends.
     * @param runtime_k Positive reduction width. @param rows Device-live row authority.
     */
    template<int FixedK = 0, bool Single = false, class Rows = llaminar2::FloatingProjectionPrefixRows>
    __global__ __launch_bounds__(256)
    void short_half_projection_group_kernel(
        const __grid_constant__ llaminar2::FixedHalfProjectionGroup g,
        int runtime_k, const __grid_constant__ Rows rows)
    {
        const int k = FixedK ? FixedK : runtime_k;
        const int row = blockIdx.y, flat = blockIdx.x, lane = threadIdx.x;
        if (!rows.rowIsActiveUniform(row)) return;
        int p = 0;
        if constexpr (!Single)
            while (flat >= g.columnEnd(p)) ++p;
        const int first = p ? g.columnEnd(p - 1) : 0;
        const int col = flat - first, n = g.columnEnd(p) - first;
        const auto *a = reinterpret_cast<const __half *>(g.input()) + size_t(row) * k;
        const auto *b = reinterpret_cast<const __half *>(g.weight(p)) + size_t(col) * k;
        float sum = 0.0f;
        for (int j = lane; j < k; j += 256)
            sum += __half2float(a[j]) * __half2float(b[j]);
        __shared__ float parts[256];
        parts[lane] = sum;
        __syncthreads();
        if (lane < 32)
        {
            // Preserve the original cross-warp 128/64/32 tree before the
            // final warp reduction. Fusion changes ownership lookup only.
            const float low = (parts[lane] + parts[lane + 128]) +
                              (parts[lane + 64] + parts[lane + 192]);
            const float high = (parts[lane + 32] + parts[lane + 160]) +
                               (parts[lane + 96] + parts[lane + 224]);
            float result = low + high;
            #pragma unroll
            for (int stride = 16; stride > 0; stride >>= 1)
                result += __shfl_down_sync(0xffffffffu, result, stride);
            if (lane == 0) g.output(p)[size_t(row) * n + col] = result;
        }
    }

    /**
     * @brief Fixed-order fused SwiGLU plus floating down projection.
     *
     * This is the floating-weight counterpart to the quantized grouped verifier
     * down path.  It intentionally does not materialize the intermediate
     * `silu(gate) * up` row: every output element walks K in the same strided
     * order for serial M=1 and grouped runtime-M, computes the SwiGLU product at
     * the same point in that loop, then reduces through the same block tree.
     * @param gate FP32 gate values [M,K].
     * @param up FP32 up values [M,K].
     * @param weights Native down-projection weights [N,K].
     * @param output FP32 destinations [M,N].
     * @param M Number of independent rows.
     * @param N Number of output columns.
     * @param K Fixed-order reduction width.
     * @param weight_dtype Validated SwiGLU bridge encoding.
     */
    template<class Rows>
    __global__ __launch_bounds__(TINY_FP32_BLOCK)
        void floating_swiglu_down_projection_kernel(
            const float *__restrict__ gate,
            const float *__restrict__ up,
            const void *__restrict__ weights,
            float *__restrict__ output,
            int M,
            int N,
            int K,
            int weight_dtype,
            const __grid_constant__ Rows row_range)
    {
        const int n = static_cast<int>(blockIdx.x);
        const int m = static_cast<int>(blockIdx.y);
        if (!row_range.rowIsActiveUniform(m) || n >= N)
            return;

        float sum = 0.0f;
        const size_t row_base = static_cast<size_t>(m) * static_cast<size_t>(K);
        const size_t weight_base = static_cast<size_t>(n) * static_cast<size_t>(K);
#pragma unroll 1
        for (int k = static_cast<int>(threadIdx.x); k < K; k += TINY_FP32_BLOCK)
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

        __shared__ float scratch[TINY_FP32_BLOCK];
        scratch[threadIdx.x] = sum;
        __syncthreads();

        for (int stride = TINY_FP32_BLOCK / 2; stride > 0; stride >>= 1)
        {
            if (threadIdx.x < stride)
                scratch[threadIdx.x] += scratch[threadIdx.x + stride];
            __syncthreads();
        }

        if (threadIdx.x == 0)
            output[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] = scratch[0];
    }
} // namespace

/**
 * @brief Copy the matrix addresses of a launch into its arguments.
 * @param a,b,c Host arrays with @p count device addresses each.
 * @return Whether the count fits and no address is missing.
 */
static bool projectionOperands(const float *const *a, const float *const *b, float *const *c, int count,
                               Fp32BatchedProjectionPointers &operands)
{
    if (!a || !b || !c || count <= 0 || count > TINY_FP32_MAX_BATCH) return false;
    for (int i = 0; i < count; ++i)
    {
        if (!a[i] || !b[i] || !c[i]) return false;
        operands.A[i] = a[i];
        operands.B[i] = b[i];
        operands.C[i] = c[i];
    }
    return true;
}

/**
 * @brief Enqueue fixed-order FP32 projections without allocation or synchronization.
 * @param h_A Host array of device addresses of FP32 activation matrices [M,K].
 * @param h_B Host array of device addresses of FP32 weight matrices [N,K].
 * @param h_C Host array of device addresses of disjoint FP32 destinations [M,N].
 * @param M Positive activation-row count.
 * @param N Positive output-column count.
 * @param K Positive reduction width.
 * @param batch_count Projection count in [1,8].
 * @param device_id Owning device.
 * @param stream Exact non-null CUDA stream ordering the inputs and the execution.
 * @return False with a diagnostic on invalid input or CUDA submission failure.
 */
extern "C" bool cudaFp32_tiny_batched_projection(
    const float *const *h_A,
    const float *const *h_B,
    float *const *h_C,
    int M,
    int N,
    int K,
    int batch_count,
    int device_id,
    void *stream,
    const llaminar2::DeviceRowRange *row_range,
    const llaminar2::DeviceRequestRowRanges *request_rows)
{
    if (M<=0 || (row_range && request_rows) ||
        (row_range && row_range->physicalRows()!=M) ||
        (request_rows && request_rows->physicalRows()!=M))return false;
    return llaminar2::FloatingProjectionRows::dispatchNative(M,row_range,request_rows, [&](auto rows) {
        using Rows = decltype(rows);
        Fp32BatchedProjectionPointers operands{};
        if (!projectionOperands(h_A, h_B, h_C, batch_count, operands) ||
            M <= 0 ||
            N <= 0 ||
            K <= 0 ||
            !stream)
        {
            std::fprintf(
                stderr,
                "[cudaFp32_tiny_batched_projection] invalid arguments: M=%d N=%d K=%d batch=%d stream=%p\n",
                M,
                N,
                K,
                batch_count,
                stream);
            return false;
        }

        cudaError_t err = cudaSetDevice(device_id);
        if (err != cudaSuccess)
        {
            std::fprintf(
                stderr,
                "[cudaFp32_tiny_batched_projection] cudaSetDevice failed: %s\n",
                cudaGetErrorString(err));
            return false;
        }

        launch_tiny_projection<TINY_PROJECTION_WEIGHT_FP32, false, Rows>(
            operands, M, N, K, batch_count, static_cast<cudaStream_t>(stream), rows);

        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            std::fprintf(
                stderr,
                "[cudaFp32_tiny_batched_projection] launch failed: %s\n",
                cudaGetErrorString(err));
            return false;
        }
        return true;
    });
}

/**
 * @brief Enqueue native FP16/BF16-weight projections with unchanged FP32 arithmetic.
 * @param h_A Host array of device addresses of FP32 activation matrices [M,K].
 * @param h_B Host array of device addresses of native 16-bit weight matrices [N,K].
 * @param h_C Host array of device addresses of disjoint FP32 destinations [M,N].
 * @param M Positive activation-row count.
 * @param N Positive output-column count.
 * @param K Positive reduction width.
 * @param batch_count Projection count in [1,8].
 * @param weight_dtype Existing bridge encoding: zero for FP16, one for BF16.
 * @param device_id Owning device.
 * @param stream Exact non-null CUDA stream ordering the inputs and the execution.
 * @return False with a diagnostic on invalid input or CUDA submission failure.
 */
extern "C" bool cudaFp32x16_tiny_batched_projection(
    const float *const *h_A,
    const float *const *h_B,
    float *const *h_C,
    int M,
    int N,
    int K,
    int batch_count,
    int weight_dtype,
    int device_id,
    void *stream,
    const llaminar2::DeviceRowRange *row_range,
    const llaminar2::DeviceRequestRowRanges *request_rows)
{
    if (M<=0 || (row_range && request_rows) ||
        (row_range && row_range->physicalRows()!=M) ||
        (request_rows && request_rows->physicalRows()!=M))return false;
    return llaminar2::FloatingProjectionRows::dispatchNative(M,row_range,request_rows, [&](auto rows) {
        using Rows = decltype(rows);
        Fp32BatchedProjectionPointers operands{};
        if (!projectionOperands(h_A, h_B, h_C, batch_count, operands) ||
            M <= 0 ||
            N <= 0 ||
            K <= 0 ||
            (weight_dtype != TINY_PROJECTION_WEIGHT_FP16 &&
             weight_dtype != TINY_PROJECTION_WEIGHT_BF16) ||
            !stream)
        {
            std::fprintf(
                stderr,
                "[cudaFp32x16_tiny_batched_projection] invalid arguments: M=%d N=%d K=%d batch=%d dtype=%d stream=%p\n",
                M,
                N,
                K,
                batch_count,
                weight_dtype,
                stream);
            return false;
        }

        cudaError_t err = cudaSetDevice(device_id);
        if (err != cudaSuccess)
        {
            std::fprintf(
                stderr,
                "[cudaFp32x16_tiny_batched_projection] cudaSetDevice failed: %s\n",
                cudaGetErrorString(err));
            return false;
        }

        if (weight_dtype == TINY_PROJECTION_WEIGHT_BF16)
            launch_tiny_projection<TINY_PROJECTION_WEIGHT_BF16, false, Rows>(
                operands, M, N, K, batch_count, static_cast<cudaStream_t>(stream), rows);
        else
            launch_tiny_projection<TINY_PROJECTION_WEIGHT_FP16, false, Rows>(
                operands, M, N, K, batch_count, static_cast<cudaStream_t>(stream), rows);

        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            std::fprintf(
                stderr,
                "[cudaFp32x16_tiny_batched_projection] launch failed: %s\n",
                cudaGetErrorString(err));
            return false;
        }
        return true;
    });
}

/**
 * @brief Project actual half A/B with the existing fixed 256-part FP32 tree.
 * @param h_A Host array of device addresses of physical half matrices [M,K].
 * @param h_B Host array of device addresses of physical half matrices [N,K].
 * @param h_C Host array of device addresses of disjoint FP32 outputs [M,N].
 * @param M Physical row capacity. @param N Output width. @param K Reduction width.
 * @param batch_count Independent projections, at most eight.
 * @param device_id Owning CUDA ordinal. @param stream Exact non-null stream.
 * @param row_range Optional device-owned live-row range, capacity M.
 * @return True when validation and submission succeeded; no allocation or transfer.
 */
extern "C" bool cudaFp16_tiny_batched_projection(
    const float *const *h_A, const float *const *h_B, float *const *h_C,
    int M, int N, int K, int batch_count, int device_id, void *stream,
    const llaminar2::DeviceRowRange *row_range)
{
    Fp32BatchedProjectionPointers operands{};
    if (!stream || !projectionOperands(h_A, h_B, h_C, batch_count, operands) || M <= 0 || N <= 0 || K <= 0 ||
        (row_range && row_range->physicalRows() != M)) return false;
    return llaminar2::FloatingProjectionRows::dispatchNative(M,row_range,nullptr, [&](auto rows) {
        using Rows = decltype(rows);
        if (cudaSetDevice(device_id) != cudaSuccess) return false;
        launch_tiny_projection<TINY_PROJECTION_WEIGHT_FP16, true, Rows>(
            operands, M, N, K, batch_count, static_cast<cudaStream_t>(stream), rows);
        return cudaGetLastError() == cudaSuccess;
    });
}

/**
 * @brief Enqueue the fixed-order floating SwiGLU/down verifier kernel.
 * @param d_gate Persistent FP32 gate matrix [M,K].
 * @param d_up Persistent FP32 up matrix [M,K].
 * @param d_weights Persistent native weight matrix [N,K].
 * @param d_output Persistent FP32 output matrix [M,N].
 * @param M Positive row count.
 * @param N Positive column count.
 * @param K Positive reduction width.
 * @param weight_dtype SwiGLU ABI encoding: FP32=0, FP16=1, BF16=2.
 * @param device_id Owning CUDA device.
 * @param stream Exact non-null stream ordering inputs and execution.
 * @return False with a diagnostic on invalid input or CUDA submission failure.
 */
extern "C" bool cudaFloating_swiglu_down_projection(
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
            (weight_dtype != TINY_SWIGLU_DOWN_WEIGHT_FP32 &&
             weight_dtype != TINY_SWIGLU_DOWN_WEIGHT_FP16 &&
             weight_dtype != TINY_SWIGLU_DOWN_WEIGHT_BF16) ||
            !stream)
        {
            std::fprintf(
                stderr,
                "[cudaFloating_swiglu_down_projection] invalid arguments: gate=%p up=%p weights=%p output=%p M=%d N=%d K=%d dtype=%d stream=%p\n",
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

        cudaError_t err = cudaSetDevice(device_id);
        if (err != cudaSuccess)
        {
            std::fprintf(
                stderr,
                "[cudaFloating_swiglu_down_projection] cudaSetDevice failed: %s\n",
                cudaGetErrorString(err));
            return false;
        }

        dim3 grid(static_cast<unsigned>(N), static_cast<unsigned>(M), 1);
        dim3 block(TINY_FP32_BLOCK);
        floating_swiglu_down_projection_kernel<Rows><<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
            d_gate,
            d_up,
            d_weights,
            d_output,
            M,
            N,
            K,
            weight_dtype,
            rows);

        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            std::fprintf(
                stderr,
                "[cudaFloating_swiglu_down_projection] launch failed: %s\n",
                cudaGetErrorString(err));
            return false;
        }
        return true;
    });
}

/** @brief Submit validated short-row bindings; see the shared launch ABI contract. */
extern "C" bool cudaFp16_short_projection_group(
    const llaminar2::FixedHalfProjectionGroup &group, int m, int k,
    int device_id, void *stream, const llaminar2::DeviceRowRange *row_range)
{
    if (!stream || m <= 0 || m > llaminar2::kShortHalfProjectionMaxRows || k <= 0 ||
        (row_range && row_range->physicalRows() != m)) return false;
    return llaminar2::FloatingProjectionRows::dispatchNative(m,row_range,nullptr, [&](auto rows) {
        using Rows = decltype(rows);
        if (cudaSetDevice(device_id) != cudaSuccess) return false;
        const auto native = static_cast<cudaStream_t>(stream);
        const auto launch = [&]<int K, bool Single>() {
            short_half_projection_group_kernel<K, Single, Rows><<<dim3(group.totalColumns(), m), 256, 0, native>>>(group, k, rows);
        };
        const auto width = [&]<bool Single>() {
            if (k == 2048) launch.template operator()<2048, Single>();
            else if (k == 4096) launch.template operator()<4096, Single>();
            else launch.template operator()<0, Single>();
        };
        if (group.size() == 1) width.template operator()<true>();
        else width.template operator()<false>();
        return cudaGetLastError() == cudaSuccess;
    });
}

/** @brief Enqueue sm_86+ TF32 Tensor-Core GEMM for wide non-verifier BF16-weight prefill (e.g., PLE). */
extern "C" bool cudaFp32xBf16_prefill_tc_gemm(
    const float *d_A,
    const void *d_B_bf16,
    float *d_C,
    int M,
    int N,
    int K,
    int device_id,
    void *stream)
{
    if (!d_A || !d_B_bf16 || !d_C || M <= 0 || N <= 0 || K <= 0 || !stream)
        return false;
    if (cudaSetDevice(device_id) != cudaSuccess)
        return false;
    const dim3 grid((static_cast<unsigned>(N) + 63u) / 64u,
                    (static_cast<unsigned>(M) + 63u) / 64u,
                    1u);
    fp32_x_bf16_prefill_tc_gemm_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        d_A, static_cast<const uint16_t *>(d_B_bf16), d_C, M, N, K);
    return cudaGetLastError() == cudaSuccess;
}

/** @brief Enqueue batch-invariant 3-limb exact BF16 Tensor-Core LM-head projection (sm_80+, 0-ULP M=1 == M=2..N). */
extern "C" bool cudaFp32xBf16_exact_3limb_tc_lmhead(
    const float *d_A,
    const void *d_B_bf16,
    float *d_C,
    int M,
    int N,
    int K,
    int device_id,
    void *stream,
    const llaminar2::DeviceRowRange *row_range,
    const llaminar2::DeviceRequestRowRanges *request_rows)
{
    if (!d_A || !d_B_bf16 || !d_C || M <= 0 || N <= 0 || K < 64 || (K & 63) != 0 || !stream ||
        (reinterpret_cast<uintptr_t>(d_A) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(d_B_bf16) & 15u) != 0u ||
        (row_range && request_rows) ||
        (row_range && row_range->physicalRows() != M) ||
        (request_rows && request_rows->physicalRows() != M))
        return false;
    if (cudaSetDevice(device_id) != cudaSuccess)
        return false;
    const auto &hw_inv = ::llaminar2::cudaHardwareMetadata();
    if (device_id < 0 || static_cast<std::size_t>(device_id) >= hw_inv.size())
        return false;
    const auto &hardware = hw_inv.at(device_id);
    if (hardware.sm_major < 8)
        return false;
    const std::size_t max_optin_smem = hardware.shared_memory_optin_per_block;
    return llaminar2::FloatingProjectionRows::dispatchNative(M, row_range, request_rows, [&](auto rows) {
        using Rows = decltype(rows);
        const auto launch = [&]<int BN>() -> bool {
            constexpr int smem = exact3LimbTCLMHeadSmemBytes<BN>();
            if (max_optin_smem < static_cast<std::size_t>(smem))
                return false;
            const auto kernel = fp32_x_bf16_exact_3limb_tc_lmhead_kernel<BN, Rows>;
            if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess)
                return false;
            (void)cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            const dim3 grid((static_cast<unsigned>(N) + static_cast<unsigned>(BN - 1)) / static_cast<unsigned>(BN),
                            (static_cast<unsigned>(M) + 31u) / 32u,
                            1u);
            kernel<<<grid, 256, smem, static_cast<cudaStream_t>(stream)>>>(
                d_A, static_cast<const uint16_t *>(d_B_bf16), d_C, M, N, K, rows);
            return cudaGetLastError() == cudaSuccess;
        };
        if (hardware.sm_major >= 9 && N >= 256 * hardware.sm_count &&
            max_optin_smem >= static_cast<std::size_t>(exact3LimbTCLMHeadSmemBytes<256>()))
            return launch.template operator()<256>();
        return launch.template operator()<128>();
    });
}
